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

Produces / reads / who calls it
-------------------------------
Called only by `scripts/21_judge_synthetic.py`, which writes:
  - `data/processed/synthetic_judge_labels.parquet` — one judge label per
    para_id;
  - `data/processed/synthetic_{train,test}.parquet` — rewritten with the judge
    fields merged into `meta` (the `label` column is untouched);
  - `data/interim/synthetic_disagreements.jsonl` — `disagreement_records`
    output, the human adjudication queue;
  - `results/tables/synthetic_judge_agreement.{json,md}` — `agreement_report`
    output.
This module itself writes only to `results/logs/generation_log.jsonl`, through
the `GenerationLogger` it borrows from `generate`.

Reads `data/processed/synthetic_train.parquet` and `synthetic_test.parquet`.
It reads the `text` column and the `meta` blob and nothing else about the row;
the generator's label is deliberately not loaded into the prompt path.

WHAT THIS PASS MEASURED (read before using the numbers)
-------------------------------------------------------
`docs/DECISIONS.md` R-4: all 4,487 paragraphs relabelled, 4.2% disagreement,
Cohen's kappa 0.906, positive-specific agreement 0.937 — *below* the 5-20% the
paragraph above expects, which supports the fact-sheet design. The useful part
is the asymmetry: 9 generator-positives were judged public against 177 the other
way, and 102 of those 177 cite their own public release, where guideline rule 1
says the paragraph is 0 and **the generator is right and the judge is wrong**.

So the output of this module is an adjudication queue, not a correction. The
judge label is not a better label; it is a second opinion whose systematic bias
has been measured. Anything that treats `judge_label` as ground truth is
misusing it.

Group keys
----------
`plan_batches` does not split data, but it does respect the pair grouping:
minimal-pair twins never share a batch, for the reason in its docstring. The
split group key itself (`group_id`, the company) is set in `generate`.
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
#:
#: why: batching is what makes the judge pass affordable. The run plan priced an
#: unbatched pass at roughly 3.6M input tokens, falling to about 1M if ten
#: paragraphs share one rubric call (docs/research_notes/
#: synthetic_data_generation.md §6) - the ~720-token guideline digest is sent
#: once per batch instead of once per paragraph.
#: why: batching has a cost the single-paragraph form would not have. The system
#: prompt has to insist twice that the paragraphs are unrelated and must be
#: judged in isolation, because a batch invites the model to read them as one
#: document. `plan_batches` shuffles and separates twins for the same reason.
#: why: UNDOCUMENTED - 20 rather than the 10 the cost estimate assumed. Whether
#: 20 was checked for numbering drift (verdicts returned for the wrong idx, which
#: `_parse_batch` guards against but does not report as a rate) is not recorded.
JUDGE_BATCH_SIZE = 20


# why: apparatus, not configuration - the judge labels in
# data/processed/synthetic_judge_labels.parquet and every figure in
# docs/DECISIONS.md R-4 (4,487 paragraphs, 4.2% disagreement, kappa 0.906) were
# produced under this exact string. Editing it invalidates them; the full text is
# logged per batch so the report quotes what was sent.
# why: it interpolates `generate.GUIDELINE_DIGEST` rather than restating the
# rules, so the judge and the generator are held to one wording. If they drifted,
# the disagreement rate would measure the wording gap instead of label doubt.
# why: it says twice that the paragraphs are unrelated and must be judged in
# isolation. Batching (JUDGE_BATCH_SIZE) is a cost measure that invites exactly
# the opposite reading, and isolation is what makes the judge comparable to a
# human annotator under guideline rule 10.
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
    """Canonical contract for a judge batch; converted per provider dialect.

    Returns:
        A JSON Schema for `{"labels": [{idx, label, category, uncertain}, ...]}`.
        Used for provider enforcement (via `to_anthropic_schema` /
        `to_gemini_schema`) and again for re-validation in `_parse_batch`.

    # why: no `minItems` on `labels`, so a judge that answers for only some of
    # its batch produces a schema-valid response. That is deliberate - a short
    # answer is recoverable (the missing ids are logged and stay unjudged)
    # whereas rejecting the batch would discard the verdicts it did give.
    """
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
    """Render a batch. Only the text crosses over - nothing else is in scope.

    Args:
        texts: paragraph texts in batch order.

    Returns:
        The user prompt: a count, then each paragraph under a 1-based `[i]`
        marker, then a restatement of how many entries to return.

    # why: the numbering starts at 1, matching `_parse_batch`'s
    # `enumerate(..., start=1)`. The two must agree or every label attaches to
    # the wrong paragraph, which no downstream check would catch - agreement
    # would simply look low.
    # why: this is called twice per batch, once for the request and once to log
    # the prompt verbatim. It must stay pure for those two to match.
    """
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

    Args:
        df: the corpus frame; needs `para_id`, `text` and the `meta` JSON
            string (for `generator_family` and `pair_id`).
        seed: shuffle seed, so the batching is reproducible — the same
            paragraphs travel together on a rerun, which matters because a
            batch is the unit of context the judge actually sees.
        batch_size: paragraphs per call.

    Returns:
        Batches, grouped by generator family (so one batch is always judged by
        one family) and never larger than `batch_size`. The last batch of each
        family is usually short.

    Raises:
        ValueError: via `zip(..., strict=True)` if the frame's columns are
            ragged, or `KeyError` if `meta` lacks `generator_family`.

    # why: the shuffle is not cosmetic. Without it a batch would be a run of
    # consecutive paragraphs from one document, and the judge - told they are
    # unrelated - would be reading a coherent document and could infer context
    # the guideline says to withhold. Document context raises classifier
    # performance and *lowers* annotator agreement (docs/DECISIONS.md U-5), so
    # leaking it here would quietly inflate agreement.
    # why: full batches are retired from `open_batches` inside the loop purely
    # for speed; the inner scan is linear in the number of open batches, and on
    # a 4,000-paragraph slice leaving them in makes this quadratic.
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
        """Build the underlying generation client for one judge family.

        Args:
            family: `"A"` or `"B"` — the *judge's* family, which
                `plan_batches` has already set to the opposite of the
                generator's.

        Raises:
            KeyError: on an unknown family letter.
            RuntimeError: if that family's API key is missing.
        """
        # why: UNDOCUMENTED - this import is deferred although the module
        # already imports eight other names from `generate` at module scope, and
        # `make_client` pulls in no vendor SDK of its own (both clients import
        # theirs inside their own constructors). There is no cycle to break, so
        # a reader cannot tell whether this is deliberate or left over.
        from safedoc.data.synthetic.generate import make_client

        self.family = family
        self.spec: ProviderSpec = FAMILIES[family]
        self._client: GeneratorClient = make_client(family)

    @property
    def temperature_note(self) -> str:
        """A sentence stating this judge's actual sampling setting.

        Returns:
            Either `temperature=0.0 (explicit)` for family B, or a note that
            family A cannot be set at all.

        # why: this string is logged with every batch and carried into the
        # results table rather than being smoothed over. The two judges are not
        # sampled identically - B is at 0.0, A is at whatever default the
        # Messages API applies - so an agreement difference between them is
        # partly a sampling difference. Stating it is the only honest option
        # available; hiding it would overstate the comparability of the two
        # judges in R-4.
        """
        if self.spec.vendor == "google":
            return f"temperature={JUDGE_TEMPERATURE} (explicit)"
        return (
            "temperature not settable: the Anthropic Messages API version this SDK speaks "
            "removed the parameter, so the judge runs at default sampling with reasoning "
            "effort 'low'"
        )

    def judge(self, texts: list[str]) -> Completion:
        """Label one batch of paragraphs.

        Args:
            texts: the paragraph texts, in the order their `idx` values will be
                numbered (1-based) in the prompt.

        Returns:
            The raw `Completion`; `_parse_batch` maps it back onto para_ids.

        Raises:
            TransientProviderError: if the underlying client exhausts its
                retries. `run_batch` catches everything and logs it rather than
                letting one bad batch end the pass.

        # why: only `texts` crosses into the prompt. Para_ids, generator labels,
        # categories, fact sheets and document context all stay behind, which is
        # what makes the judge blind and its disagreement rate interpretable as
        # label doubtfulness rather than as hint-reading.
        """
        schema = judge_response_schema()
        prompt = build_judge_prompt(texts)
        # ~40 tokens of JSON per verdict, plus envelope.
        #
        # why: 60 per verdict against the ~40 the run plan estimated, i.e. a 50%
        # margin, and 600 for the envelope. Truncation would cost the whole
        # batch (`_parse_batch` would fail the schema check and `run_batch`
        # returns no verdicts), and unused output tokens are not billed, so the
        # margin is free insurance.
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
    """One judge label for one paragraph, in its own namespace.

    Every field is prefixed `judge_` and `scripts/21_judge_synthetic.py` writes
    them to their own columns in `synthetic_judge_labels.parquet` and into
    `meta` on the corpus files. The generator's `label` is never overwritten.

    Attributes:
        para_id: the paragraph this verdict belongs to.
        judge_label: 1 or 0 under the same guideline digest the generator saw.
        judge_category: one of the six categories, or None for a 0.
        judge_uncertain: the judge's own "undecidable in isolation" flag
            (guideline rule 10). Its rate is reported, which is why the prompt
            tells the judge not to use it to avoid making a call.
        judge_family: `"A"` or `"B"` — always the family that did *not* write
            the paragraph.
        judge_model: the exact model id, so a later model change is visible in
            the artifact rather than only in the code.
    """

    para_id: str
    judge_label: int
    judge_category: str | None
    judge_uncertain: bool
    judge_family: str
    judge_model: str


@dataclass
class JudgeRun:
    """A run's verdicts and failures.

    Exported in `__all__` but **not used** by `scripts/21_judge_synthetic.py`,
    which accumulates a plain `list[JudgeVerdict]` and logs failures through
    `GenerationLogger` instead. Kept as the shape a caller would want if the
    pass ever needs to report its failures in-process.

    Attributes:
        verdicts: accepted verdicts.
        failures: free-form failure records.
    """

    verdicts: list[JudgeVerdict] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)


def _parse_batch(payload: dict[str, Any], batch: JudgeBatch, model: str) -> list[JudgeVerdict]:
    """Map a response back onto para_ids by the idx the judge was given.

    Keying on `idx` rather than on position matters: a response that returns the
    verdicts out of order would otherwise silently attach every label to the
    wrong paragraph, which is the kind of bug that produces a plausible-looking
    agreement rate and a worthless corpus.

    Args:
        payload: the parsed judge response.
        batch: the batch it answers, whose `para_ids` order defines idx 1..n.
        model: the judge model id, stamped onto each verdict.

    Returns:
        One verdict per paragraph the judge actually answered for. A missing
        idx is skipped silently here; `run_batch` logs the gap under `missing`,
        so an under-answering judge shows up in the log rather than as a
        shifted label.

    Raises:
        jsonschema.ValidationError: on a response that does not match
            `judge_response_schema`. `run_batch` catches it and drops the batch.

    # why: `judge_category` is forced to None whenever the label is 0, even if
    # the judge named a category anyway. The schema allows a category on a 0
    # (it is one enum over both cases), and keeping one would put a confidential
    # category on a non-confidential paragraph, which the generator side does
    # not permit either.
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
    """Judge one batch, logging the outcome either way.

    Args:
        batch: the work unit from `plan_batches`.
        client: a `JudgeClient` for `batch.judge_family`.
        logger: the shared JSONL log (same file as the generation pass).
        usage: the token/cost accumulator.

    Returns:
        The batch's verdicts, or an empty list on a provider error or an
        unparseable response — the caller simply gets fewer verdicts, and the
        paragraphs it covered stay unjudged rather than mislabelled.

    # why: every exception is swallowed and logged instead of propagating. The
    # script runs batches in a thread pool over the whole corpus, and one bad
    # batch must not cost the pass; an unjudged paragraph is a visible gap in
    # the sidecar parquet, which is recoverable, whereas a half-finished pass is
    # not.
    # why: `usage.add` runs before parsing, so a response that fails validation
    # is still counted in the reported spend.
    """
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

    Args:
        a: one rater's 0/1 labels (here, the generator's).
        b: the other's, index-aligned and the same length.

    Returns:
        Kappa, or NaN when there is nothing to compute (empty input) or when
        chance agreement is 1.0 — which happens when both raters are constant,
        and where kappa is genuinely undefined rather than zero.

    # why: this measures generator-vs-judge agreement only, and that number is
    # reported as a **consistency check, not a reliability statistic**
    # (docs/DECISIONS.md P-2). Two deterministic decoders have no sampling
    # variability for kappa to measure, and their agreement largely reflects
    # shared pre-training. The project's reported inter-annotator reliability
    # comes from a human-human sample instead (O-3), and CLAUDE.md requires the
    # two be kept rigidly separate. Do not quote this kappa as reliability.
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

    Args:
        a: one rater's 0/1 labels.
        b: the other's, index-aligned.

    Returns:
        The positive-specific agreement, or NaN if neither rater called
        anything positive.

    # why: it is symmetric in the two raters, unlike precision or recall, which
    # is what makes it usable here - neither the generator nor the judge is the
    # reference (R-4 found the judge wrong on the largest systematic class of
    # disagreements), so any asymmetric measure would imply a ground truth that
    # does not exist.
    """
    both = int(((a == 1) & (b == 1)).sum())
    denom = int((a == 1).sum() + (b == 1).sum())
    return float("nan") if denom == 0 else 2 * both / denom


def agreement_report(merged: pd.DataFrame) -> dict[str, Any]:
    """Overall and per-category generator-judge agreement.

    `merged` must carry `label` (generator), `judge_label`, `label_category`,
    `judge_uncertain`, `slice`, and the generator/judge family columns.

    Args:
        merged: the corpus joined to the judge sidecar, one row per judged
            paragraph.

    Returns:
        A nested dict written to `results/tables/synthetic_judge_agreement.json`
        (and rendered to `.md`): `overall`, the 2x2 `confusion`, and `block`
        statistics broken out `by_category`, `by_generator_family`, `by_slice`
        and `by_unit`.

    Raises:
        KeyError: if a required column is absent.

    # why: the raw 2x2 confusion counts are reported alongside every rate. R-4
    # turned on exactly that asymmetry - 9 one way against 177 the other - which
    # the disagreement *rate* alone (4.2%) completely hides. A rate says how
    # much the two disagree; only the cells say in which direction, and the
    # direction is what told us the judge was the one at fault.
    # why: `by_category` is computed over the generator's positives only, since
    # a category is only stated on a positive; the figure to read there is
    # "where does the judge push back", not an agreement rate on the category.
    # why: `by_unit` separates documents from minimal-pair batches, which must
    # not be pooled - a pair batch is 50% positive by construction, so pooling
    # it with ordinary documents mixes two different prevalences (see R-6 on why
    # rates at different prevalence are not comparable).
    """
    gen, jud = merged["label"].astype(int), merged["judge_label"].astype(int)

    def block(frame: pd.DataFrame) -> dict[str, Any]:
        """The same statistics for any subset, so slices are comparable.

        Args:
            frame: any subset of `merged`.

        Returns:
            `{"n": 0}` for an empty subset, otherwise n, both positive rates,
            raw agreement, disagreement rate, Cohen's kappa, positive-specific
            agreement and the judge's uncertainty rate — all rounded to 4 dp.

        # why: both positive rates are reported beside every agreement figure.
        # Agreement rates are not comparable across subsets at different
        # prevalence, which is the same reason precision is always reported with
        # its prevalence elsewhere in this project (docs/DECISIONS.md R-6).
        """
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

    Args:
        merged: the corpus joined to the judge sidecar.

    Returns:
        One record per disagreement, written to
        `data/interim/synthetic_disagreements.jsonl`. Each carries both labels,
        both categories, both families, the generator's `reason`, the
        `fact_ids` behind its label, and two empty fields - `adjudicated_label`
        and `adjudicator_note` - for a human to fill in.

    # why: `fact_ids` and `generator_reason` are included because the
    # adjudicator's job is usually to check the citation against the text, which
    # is decidable; re-reading the paragraph cold is not. R-4 ordered the queue
    # so the 102 cases citing their own public release come first, for exactly
    # that reason - they are the cheapest and most systematic to resolve.
    # why: `adjudicated_label` starts as None rather than defaulting to either
    # side. Pre-filling it with the generator's label would make "not yet
    # reviewed" indistinguishable from "reviewed and the generator was right".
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
