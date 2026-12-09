"""Agreement between the two LLM annotators, and the human adjudication queue.

Produces three things:

1.  The model-model agreement report, labelled as a consistency check and
    never as an inter-annotator reliability coefficient.
2.  A CSV a human can work through without reading any code, holding every
    paragraph the two annotators split on.
3.  A blind reliability sample: paragraphs drawn at random with NO model
    label attached, for two team members to label independently from
    scratch. That sample is the only honest source of the kappa the report
    quotes, and it cannot be reconstructed after anyone has seen the model
    labels.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from safedoc import schema
from safedoc.config import INTERIM, PROCESSED, SEED
from safedoc.eval.report import save_table
from safedoc.labeling.agreement import agreement_report, human_as_classifier

RELIABILITY_SAMPLE_SIZE = 60
"""Slightly above the 50-paragraph minimum, to absorb any that turn out
unreadable without dropping below it."""


def load_labels(slice_name: str) -> pd.DataFrame | None:
    a_path = INTERIM / f"labels_{slice_name}_llm_a.jsonl"
    b_path = INTERIM / f"labels_{slice_name}_llm_b.jsonl"
    if not (a_path.exists() and b_path.exists()):
        return None
    a = pd.read_json(a_path, lines=True)
    b = pd.read_json(b_path, lines=True)
    merged = a.merge(b, on="para_id", suffixes=("_a", "_b"))
    return merged.dropna(subset=["label_a", "label_b"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", default="val_real")
    args = parser.parse_args()

    shards = sorted(PROCESSED.glob("paragraphs_*.parquet"))
    corpus = pd.concat([schema.read(p) for p in shards], ignore_index=True)

    merged = load_labels(args.slice)
    if merged is None or merged.empty:
        print(f"both annotator files not yet complete for {args.slice!r}",
              file=sys.stderr)
        return 1

    df = merged.merge(
        corpus[["para_id", "doc_id", "text", "source"]], on="para_id", how="left"
    )
    print(f"{args.slice}: {len(df):,} paragraphs double-labelled")

    # --- model-model consistency (NOT a reliability coefficient) ----------
    report = agreement_report(
        df, col_a="label_a", col_b="label_b",
        label_a="LLM annotator A (Anthropic)", label_b="LLM annotator B (Google)",
        is_reliability=False,
    )
    print("\nMODEL-MODEL CONSISTENCY CHECK")
    for key, value in report.items():
        print(f"  {key}: {round(value, 4) if isinstance(value, float) else value}")

    save_table(pd.DataFrame([report]), f"agreement_models_{args.slice}",
               caption=f"Model-model consistency on {args.slice}. "
                       "NOT an inter-annotator reliability coefficient.")

    print("\n  one annotator scored against the other:",
          {k: (round(v, 3) if isinstance(v, float) else v)
           for k, v in human_as_classifier(df["label_a"], df["label_b"]).items()
           if k != "note"})

    # --- the human adjudication queue -------------------------------------
    disagree = df[df["label_a"].astype(int) != df["label_b"].astype(int)].copy()
    queue = disagree[["para_id", "doc_id", "text", "label_a", "label_b",
                      "category_a", "category_b", "reason_a", "reason_b"]].copy()
    queue["adjudicated_label"] = ""
    queue["adjudicated_category"] = ""
    queue["adjudicator_note"] = ""
    out = INTERIM / f"ADJUDICATE_{args.slice}.csv"
    queue.to_csv(out, index=False)
    print(f"\nADJUDICATION QUEUE: {len(queue):,} disagreements -> {out}")

    # --- the blind reliability sample -------------------------------------
    # Deliberately excludes every model label. Showing them would destroy the
    # independence that makes this the reportable kappa.
    sample = df.sample(n=min(RELIABILITY_SAMPLE_SIZE, len(df)), random_state=SEED)
    blind = sample[["para_id", "doc_id", "text"]].copy()
    blind["label_person_1"] = ""
    blind["category_person_1"] = ""
    blind["label_person_2"] = ""
    blind["category_person_2"] = ""
    blind_path = INTERIM / f"RELIABILITY_SAMPLE_{args.slice}.csv"
    blind.to_csv(blind_path, index=False)
    print(f"BLIND RELIABILITY SAMPLE: {len(blind)} paragraphs -> {blind_path}")
    print("  Two people label this independently, from scratch, WITHOUT")
    print("  looking at any model label. It is the only source of the kappa")
    print("  the report quotes, and it cannot be rebuilt afterwards.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
