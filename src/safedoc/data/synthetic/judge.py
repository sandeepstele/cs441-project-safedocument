"""Blind cross-family relabelling of the synthetic corpus.

WHY a judge at all
------------------
The generator's labels follow a rule we can check (`generate._derive_label`), but
the rule checks the *citation*, not the prose. A paragraph can cite a secret
fact, mention one of its anchor figures, and still be so hedged or so garbled
that a careful human reading it alone would not call it confidential. The only
way to find out is to have a second model read the text with nothing else and
say what it sees.

WHY a different family
----------------------
Models are poor at catching their own mistakes: a same-family judge largely
re-derives the generator's own reading and reports suspiciously high agreement.
So paragraphs written by family A are judged by family B and vice versa
(`generate.CROSS_FAMILY`). The judge's label goes in its own column; the
generator label is never overwritten, because an unaudited overwrite would
destroy the very disagreement we want to report.

WHY blind
---------
The judge sees the paragraph text and nothing else - no fact sheet, no release
status, no generator label, no category, no document context, not even the
neighbouring paragraphs of its own document. That is the same unit of analysis
the labelling guideline gives a human annotator, so the disagreement rate is
interpretable as "how doubtful is this label", rather than as a measure of how
well one model can read another's hints.

Expect 5-20% disagreement on a judgement-heavy binary task. Disagreements are
written out for human review, never silently dropped.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

import jsonschema
import pandas as pd

from safedoc.config import CONFIDENTIAL_CATEGORIES
from safedoc.data.synthetic.generate import (
    CROSS_FAMILY,
    FAMILIES,
    GUIDELINE_DIGEST,
    Completion,
    GenerationLogger,
    GeneratorClient,
    ProviderSpec,
    UsageTracker,
    to_anthropic_schema,
    to_gemini_schema,
)

#: Judges run as cold as the provider allows. Gemini takes an explicit 0.0.
#: The Anthropic Messages API at the version this SDK speaks no longer accepts
#: `temperature` at all, so family A judges at default sampling with reasoning
#: effort low; that asymmetry is recorded in the results table rather than
#: papered over, because it is a real limitation of the setup.
JUDGE_TEMPERATURE = 0.0

#: Paragraphs per call. Large enough that the instruction cost amortises, small
#: enough that the model does not lose track of the numbering.
JUDGE_BATCH_SIZE = 20


JUDGE_SYSTEM = f"""\
You are an annotator labelling paragraphs from internal business documents for a
research corpus on confidential-information detection. You apply one fixed
guideline, reproduced below, and nothing else.

{GUIDELINE_DIGEST}

You will be given numbered paragraphs. They come from different documents by
different authors and are unrelated to each other; judge each one strictly on
its own, in isolation, exactly as the guideline requires. Do not try to infer a
surrounding document, and do not let one paragraph influence another.

For each paragraph return:
  idx        - the paragraph number you were given
  label      - 1 if confidential under the guideline, else 0
  category   - for label 1, the most specific of the six categories; "none" for 0
  uncertain  - true only if the paragraph is genuinely undecidable in isolation
               (guideline rule 10). Uncertainty rates are reported, so do not
               use this to avoid making a call.

Return JSON only, conforming to the supplied schema.
"""


def judge_response_schema() -> dict[str, Any]:
    """Canonical contract for a judge batch; converted per provider dialect."""
    return {
        "type": "object",
        "properties": {
            "labels": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "idx": {"type": "integer"},
                        "label": {"type": "integer", "enum": [0, 1]},
                        "category": {"type": "string", "enum": [*CONFIDENTIAL_CATEGORIES, "none"]},
                        "uncertain": {"type": "boolean"},
                    },
                    "required": ["idx", "label", "category", "uncertain"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["labels"],
        "additionalProperties": False,
    }


def build_judge_prompt(texts: list[str]) -> str:
    """Render a batch. Only the text crosses over - nothing else is in scope."""
    lines = [f"Label these {len(texts)} paragraphs.", ""]
    for i, text in enumerate(texts, start=1):
        lines += [f"[{i}]", text, ""]
    lines.append(f"Return exactly {len(texts)} entries, one per paragraph, idx 1..{len(texts)}.")
    return "\n".join(lines)


# --- Batching ----------------------------------------------------------------


@dataclass
class JudgeBatch:
    """One call's worth of work: paragraph ids, their text, and who judges them."""

    judge_family: str
    para_ids: list[str]
    texts: list[str]


def plan_batches(df: pd.DataFrame, *, seed: int, batch_size: int = JUDGE_BATCH_SIZE) -> list[JudgeBatch]:
    """Group paragraphs into cross-family batches, keeping minimal-pair twins apart.

    Two safeguards are built in:

    1. **Cross-family routing.** A paragraph's judge family is the *other*
       family from the one that wrote it.
    2. **Pair separation.** Both members of a minimal pair in one batch would put
       the contrast right in front of the judge, which is a hint no human
       annotator would get on a paragraph in isolation. Twins are therefore
       forced into different batches, and everything is shuffled first so
       neighbouring paragraphs of one document do not travel together either.
    """
    meta = df["meta"].map(json.loads)
    rows = [
        {
            "para_id": pid,
            "text": text,
            "generator_family": m["generator_family"],
            "pair_id": m.get("pair_id"),
        }
        for pid, text, m in zip(df["para_id"], df["text"], meta, strict=True)
    ]
    rng = random.Random(seed)
    rng.shuffle(rows)

    batches: list[JudgeBatch] = []
    for gen_family in sorted({r["generator_family"] for r in rows}):
        judge_family = CROSS_FAMILY[gen_family]
        queue = [r for r in rows if r["generator_family"] == gen_family]
        open_batches: list[tuple[list[str], list[str], set[str]]] = []
        for row in queue:
            pair = row["pair_id"]
            placed = False
            for ids, texts, pairs in open_batches:
                if len(ids) < batch_size and (pair is None or pair not in pairs):
                    ids.append(row["para_id"])
                    texts.append(row["text"])
                    if pair:
                        pairs.add(pair)
                    placed = True
                    break
            if not placed:
                open_batches.append(
                    ([row["para_id"]], [row["text"]], {pair} if pair else set())
                )
            # Retire full batches so the inner scan stays short on large slices.
            full = [b for b in open_batches if len(b[0]) >= batch_size]
            for b in full:
                batches.append(JudgeBatch(judge_family, b[0], b[1]))
                open_batches.remove(b)
        for ids, texts, _ in open_batches:
            batches.append(JudgeBatch(judge_family, ids, texts))
    return batches


# --- Judge clients -----------------------------------------------------------


class JudgeClient:
    """Thin wrapper that pins the judge's sampling settings for both vendors."""

    def __init__(self, family: str) -> None:
        from safedoc.data.synthetic.generate import make_client

        self.family = family
        self.spec: ProviderSpec = FAMILIES[family]
        self._client: GeneratorClient = make_client(family)

    @property
    def temperature_note(self) -> str:
        if self.spec.vendor == "google":
            return f"temperature={JUDGE_TEMPERATURE} (explicit)"
        return (
            "temperature not settable: the Anthropic Messages API version this SDK speaks "
            "removed the parameter, so the judge runs at default sampling with reasoning "
            "effort 'low'"
        )

    def judge(self, texts: list[str]) -> Completion:
        schema = judge_response_schema()
        prompt = build_judge_prompt(texts)
        # ~40 tokens of JSON per verdict, plus envelope.
        max_tokens = 60 * len(texts) + 600
        return self._client.complete(
            JUDGE_SYSTEM,
            prompt,
            schema,
            max_tokens,
            temperature=JUDGE_TEMPERATURE if self.spec.vendor == "google" else None,
        )


# --- Running -----------------------------------------------------------------


@dataclass
class JudgeVerdict:
    para_id: str
    judge_label: int
    judge_category: str | None
    judge_uncertain: bool
    judge_family: str
    judge_model: str


@dataclass
class JudgeRun:
    verdicts: list[JudgeVerdict] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)


def _parse_batch(payload: dict[str, Any], batch: JudgeBatch, model: str) -> list[JudgeVerdict]:
    """Map a response back onto para_ids by the idx the judge was given.

    Keying on `idx` rather than on position matters: a response that returns the
    verdicts out of order would otherwise silently attach every label to the
    wrong paragraph, which is the kind of bug that produces a plausible-looking
    agreement rate and a worthless corpus.
    """
    jsonschema.validate(payload, judge_response_schema())
    by_idx = {int(entry["idx"]): entry for entry in payload["labels"]}
    out: list[JudgeVerdict] = []
    for i, para_id in enumerate(batch.para_ids, start=1):
        entry = by_idx.get(i)
        if entry is None:
            continue
        category = None if entry["category"] == "none" else entry["category"]
        label = int(entry["label"])
        out.append(
            JudgeVerdict(
                para_id=para_id,
                judge_label=label,
                # A positive must name a category, same rule the schema enforces
                # on the generator side; fall back rather than emit an invalid row.
                judge_category=category if label == 1 else None,
                judge_uncertain=bool(entry["uncertain"]),
                judge_family=batch.judge_family,
                judge_model=model,
            )
        )
    return out


def run_batch(
    batch: JudgeBatch,
    client: JudgeClient,
    *,
    logger: GenerationLogger,
    usage: UsageTracker,
) -> list[JudgeVerdict]:
    """Judge one batch, logging the outcome either way."""
    base = {
        "stage": "judge",
        "unit": "judge_batch",
        "judge_family": batch.judge_family,
        "model": client.spec.model,
        "temperature": JUDGE_TEMPERATURE if client.spec.vendor == "google" else None,
        "temperature_note": client.temperature_note,
        "n_paragraphs": len(batch.para_ids),
        "para_ids": batch.para_ids,
        "prompt_system": JUDGE_SYSTEM,
        "prompt_user": build_judge_prompt(batch.texts),
    }
    try:
        completion = client.judge(batch.texts)
    except Exception as exc:
        logger.log({**base, "outcome": "provider_error", "error": f"{type(exc).__name__}: {exc}"[:500]})
        return []

    usage.add(client.spec, completion)
    base["raw_response"] = completion.text
    base["usage"] = {
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
        "cost_usd": round(client.spec.cost(completion.input_tokens, completion.output_tokens), 6),
    }
    try:
        verdicts = _parse_batch(json.loads(completion.text), batch, client.spec.model)
    except (json.JSONDecodeError, jsonschema.ValidationError) as exc:
        logger.log({**base, "outcome": "invalid_response", "error": str(exc)[:300]})
        return []

    logger.log(
        {
            **base,
            "outcome": "accepted",
            "n_verdicts": len(verdicts),
            "missing": sorted(set(batch.para_ids) - {v.para_id for v in verdicts}),
        }
    )
    return verdicts


# --- Agreement ---------------------------------------------------------------


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa for two binary label series.

    Computed here rather than imported so the judging step has no dependency
    beyond pandas; the formula is short enough to read and check.
    """
    n = len(a)
    if n == 0:
        return float("nan")
    po = float((a.to_numpy() == b.to_numpy()).mean())
    pa1, pb1 = float(a.mean()), float(b.mean())
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return float("nan") if pe == 1.0 else (po - pe) / (1 - pe)


def positive_specific_agreement(a: pd.Series, b: pd.Series) -> float:
    """2*both-positive / (a-positives + b-positives).

    Raw agreement is dominated by the negative class on a corpus that is mostly
    negative. Positive-specific agreement is the number the guideline asks for
    because it is the one that moves when the positive class is the hard part.
    """
    both = int(((a == 1) & (b == 1)).sum())
    denom = int((a == 1).sum() + (b == 1).sum())
    return float("nan") if denom == 0 else 2 * both / denom


def agreement_report(merged: pd.DataFrame) -> dict[str, Any]:
    """Overall and per-category generator-judge agreement.

    `merged` must carry `label` (generator), `judge_label`, `label_category`,
    `judge_uncertain`, `slice`, and the generator/judge family columns.
    """
    gen, jud = merged["label"].astype(int), merged["judge_label"].astype(int)

    def block(frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {"n": 0}
        g, j = frame["label"].astype(int), frame["judge_label"].astype(int)
        return {
            "n": int(len(frame)),
            "generator_positive_rate": round(float(g.mean()), 4),
            "judge_positive_rate": round(float(j.mean()), 4),
            "raw_agreement": round(float((g.to_numpy() == j.to_numpy()).mean()), 4),
            "disagreement_rate": round(float((g.to_numpy() != j.to_numpy()).mean()), 4),
            "cohen_kappa": round(cohen_kappa(g, j), 4),
            "positive_specific_agreement": round(positive_specific_agreement(g, j), 4),
            "judge_uncertain_rate": round(float(frame["judge_uncertain"].astype(bool).mean()), 4),
        }

    report: dict[str, Any] = {
        "overall": block(merged),
        "confusion": {
            "gen0_judge0": int(((gen == 0) & (jud == 0)).sum()),
            "gen0_judge1": int(((gen == 0) & (jud == 1)).sum()),
            "gen1_judge0": int(((gen == 1) & (jud == 0)).sum()),
            "gen1_judge1": int(((gen == 1) & (jud == 1)).sum()),
        },
        "by_category": {},
        "by_generator_family": {},
        "by_slice": {},
        "by_unit": {},
    }
    # Per category, on the generator's positives: "where does the judge push back"
    # is only meaningful against a stated category.
    positives = merged[merged["label"] == 1]
    for cat, chunk in positives.groupby("label_category", observed=True):
        report["by_category"][str(cat)] = {
            **block(chunk),
            "judge_agreed_on_category": int(
                ((chunk["judge_label"] == 1) & (chunk["judge_category"] == cat)).sum()
            ),
        }
    for fam, chunk in merged.groupby("generator_family", observed=True):
        report["by_generator_family"][str(fam)] = {
            **block(chunk),
            "judged_by": CROSS_FAMILY.get(str(fam)),
        }
    for sl, chunk in merged.groupby("slice", observed=True):
        report["by_slice"][str(sl)] = block(chunk)
    for unit, chunk in merged.groupby("unit", observed=True):
        report["by_unit"][str(unit)] = block(chunk)
    return report


def disagreement_records(merged: pd.DataFrame) -> list[dict[str, Any]]:
    """Everything a human needs to adjudicate one disagreement, and nothing more.

    These are flagged, not dropped. Dropping them would quietly raise the
    corpus's apparent label quality by deleting exactly the examples that are
    hard, which is the most flattering and least honest thing we could do.
    """
    rows = merged[merged["label"].astype(int) != merged["judge_label"].astype(int)]
    out: list[dict[str, Any]] = []
    for _, r in rows.iterrows():
        out.append(
            {
                "para_id": r["para_id"],
                "doc_id": r["doc_id"],
                "slice": r["slice"],
                "company_id": r["company_id"],
                "doc_type": r["doc_type"],
                "unit": r["unit"],
                "text": r["text"],
                "generator_label": int(r["label"]),
                "generator_category": None if pd.isna(r["label_category"]) else r["label_category"],
                "generator_family": r["generator_family"],
                "generator_reason": r.get("reason"),
                "fact_ids": r["fact_ids"],
                "judge_label": int(r["judge_label"]),
                "judge_category": None if pd.isna(r["judge_category"]) else r["judge_category"],
                "judge_uncertain": bool(r["judge_uncertain"]),
                "judge_family": r["judge_family"],
                "judge_model": r["judge_model"],
                "has_author_marker": bool(r["has_author_marker"]),
                "pair_role": r.get("pair_role"),
                "adjudicated_label": None,  # for the human reviewer to fill in
                "adjudicator_note": "",
            }
        )
    return out


__all__ = [
    "JUDGE_BATCH_SIZE",
    "JUDGE_SYSTEM",
    "JUDGE_TEMPERATURE",
    "JudgeBatch",
    "JudgeClient",
    "JudgeRun",
    "JudgeVerdict",
    "agreement_report",
    "build_judge_prompt",
    "cohen_kappa",
    "disagreement_records",
    "judge_response_schema",
    "plan_batches",
    "positive_specific_agreement",
    "run_batch",
    "to_anthropic_schema",
    "to_gemini_schema",
]
