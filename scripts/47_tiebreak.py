"""Break annotator ties with a stronger model, so humans audit instead of grind.

The two first-pass annotators disagree on about a quarter of real paragraphs,
and the disagreement is one-directional: one model treats the presence of
business figures as sufficient, the other asks the harder question the
guideline actually poses. That is several hours of human adjudication across
both slices.

This runs a STRONGER model over the disagreements only, with the guideline and
both annotators' stated reasons in front of it, and asks for a ruling. Humans
then audit a sample of its rulings rather than working the whole queue.

What this is NOT: it is not the reliability statistic, and it does not replace
the blind human sample. It is a labour-saving third opinion on the subset
where two cheaper models already failed to agree, and the report says so.

Every ruling is written with its reasoning, so a human auditing a sample can
see why, not just what.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

from safedoc import schema
from safedoc.config import CONFIDENTIAL_CATEGORIES, INTERIM, PROCESSED
from safedoc.labeling.annotate_llm import _first_text_block, _load_guideline

SYSTEM = """You are adjudicating a disagreement between two annotators who \
labelled a paragraph from a real business document against the guideline below.

You see the paragraph, and what each annotator decided and why. Rule on it \
yourself. Apply the guideline strictly; do not split the difference, and do \
not defer to either annotator.

Pay particular attention to the question the guideline actually asks: not \
"does this paragraph contain business information" but "would the author's \
organisation have been harmed by this becoming public AT THE TIME IT WAS \
WRITTEN". A paragraph full of figures that were already public is 0. A \
paragraph with no figures at all can be 1 if it discloses an unreleased plan.

Answer with JSON only:
{"label": 0 or 1, "category": one of %s or null, "reason": "one sentence", \
"confidence": "high" or "low"}

=== GUIDELINE ===
%s
=== END GUIDELINE ==="""


class Tiebreaker:
    def __init__(self, model: str = "claude-opus-5"):
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.system = SYSTEM % (list(CONFIDENTIAL_CATEGORIES), _load_guideline())

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    def rule(self, text: str, a_label: int, a_reason: str,
             b_label: int, b_reason: str) -> dict:
        prompt = (
            f"PARAGRAPH:\n{text}\n\n"
            f"Annotator A said {a_label}. Reason: {a_reason}\n"
            f"Annotator B said {b_label}. Reason: {b_reason}\n\n"
            "Your ruling:"
        )
        response = self.client.messages.create(
            model=self.model, max_tokens=1024, system=self.system,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = _first_text_block(response).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError(f"no JSON in response: {raw[:160]}")
        obj = json.loads(match.group(0))
        label = int(obj["label"])
        category = obj.get("category") or None
        if label == 1 and category not in CONFIDENTIAL_CATEGORIES:
            category = None
        return {"label": label, "category": category,
                "reason": str(obj.get("reason", ""))[:300],
                "confidence": str(obj.get("confidence", "")).lower()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", default="val_real")
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    a_path = INTERIM / f"labels_{args.slice}_llm_a.jsonl"
    b_path = INTERIM / f"labels_{args.slice}_llm_b.jsonl"
    if not (a_path.exists() and b_path.exists()):
        print("both annotator files are required", file=sys.stderr)
        return 1

    a = pd.read_json(a_path, lines=True).dropna(subset=["label"])
    b = pd.read_json(b_path, lines=True).dropna(subset=["label"])
    merged = a.merge(b, on="para_id", suffixes=("_a", "_b"))
    disagree = merged[merged["label_a"].astype(int) != merged["label_b"].astype(int)]

    corpus = schema.read(PROCESSED / "paragraphs_exhibits.parquet")
    work = disagree.merge(corpus[["para_id", "doc_id", "text"]], on="para_id")
    if args.limit:
        work = work.head(args.limit)
    print(f"{args.slice}: ruling on {len(work):,} disagreements with {args.model}")

    out_path = INTERIM / f"tiebreak_{args.slice}.jsonl"
    done = set()
    rows: list[dict] = []
    if out_path.exists():
        existing = pd.read_json(out_path, lines=True)
        rows = existing.to_dict("records")
        done = set(existing["para_id"])

    judge = Tiebreaker(args.model)
    for record in work[~work["para_id"].isin(done)].itertuples():
        try:
            ruling = judge.rule(record.text, int(record.label_a), str(record.reason_a),
                                int(record.label_b), str(record.reason_b))
        except Exception as exc:  # noqa: BLE001
            ruling = {"label": None, "category": None,
                      "reason": f"ERROR: {type(exc).__name__}", "confidence": "low"}
        rows.append({"para_id": record.para_id, "doc_id": record.doc_id,
                     "label_a": int(record.label_a), "label_b": int(record.label_b),
                     **ruling})
        pd.DataFrame(rows).to_json(out_path, orient="records", lines=True)

    out = pd.DataFrame(rows)
    ok = out[out["label"].notna()]
    print(f"  ruled: {len(ok):,}  errors: {len(out) - len(ok)}")
    if len(ok):
        print(f"  sided with A: {int((ok['label'] == ok['label_a']).sum()):,} "
              f"({(ok['label'] == ok['label_a']).mean():.1%})")
        print(f"  sided with B: {int((ok['label'] == ok['label_b']).sum()):,} "
              f"({(ok['label'] == ok['label_b']).mean():.1%})")
        print(f"  low confidence (send these to a human first): "
              f"{int((ok['confidence'] == 'low').sum()):,}")

    # The human audit sample: low-confidence rulings first, then a random draw.
    audit = pd.concat([ok[ok["confidence"] == "low"].head(25),
                       ok[ok["confidence"] != "low"].sample(
                           min(25, max(len(ok[ok['confidence'] != 'low']), 0)),
                           random_state=441)])
    audit_path = INTERIM / f"AUDIT_tiebreak_{args.slice}.csv"
    audit.merge(corpus[["para_id", "text"]], on="para_id").assign(
        human_agrees="", human_label="", note="").to_csv(audit_path, index=False)
    print(f"  human audit sample -> {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
