"""Restrict the test slice to the paragraphs that were actually labelled.

The labelling budget covered 1,100 of 2,670 test paragraphs, chosen
round-robin so that all 242 documents are represented. The remaining 1,570
were never going to be scored, and leaving them in the test slice would both
block the freeze gate and misstate what the headline number describes.

The test set is therefore the sampled 1,100, difficulty-unbiased: paragraphs
the two annotators disagreed on are resolved by the tie-breaker rather than
dropped. Dropping them would define the test set as "the paragraphs two
models found easy", which inflates every score on it.

The unsampled remainder moves to the `unsampled` slice. It cannot be reused
as training data, because it comes from test documents and would leak.
"""

from __future__ import annotations

import argparse

import pandas as pd

from safedoc import schema
from safedoc.config import INTERIM, PROCESSED
from safedoc.eval.report import save_table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    shard = PROCESSED / "paragraphs_exhibits.parquet"
    df = schema.read(shard)

    # Which paragraphs were put in front of an annotator at all?
    sampled: set[str] = set()
    for slice_name in ("val_real", "test_real_internal"):
        path = INTERIM / f"labels_{slice_name}_llm_a.jsonl"
        if path.exists():
            sampled |= set(pd.read_json(path, lines=True)["para_id"])

    before = df["slice"].value_counts().to_dict()
    move = (df["slice"] == "test_real_internal") & (~df["para_id"].isin(sampled))
    df.loc[move, "slice"] = "unsampled"
    after = df["slice"].value_counts().to_dict()

    print(f"moved {int(move.sum()):,} unsampled paragraphs out of the test slice")
    for name in sorted(set(before) | set(after)):
        print(f"  {name:22s} {before.get(name, 0):>6,} -> {after.get(name, 0):>6,}")

    labelled = df[(df["slice"] == "test_real_internal") & df["label"].notna()]
    unlabelled = df[(df["slice"] == "test_real_internal") & df["label"].isna()]
    print(f"\ntest_real_internal: {len(labelled):,} labelled, "
          f"{len(unlabelled):,} awaiting tie-break or adjudication")
    if len(labelled):
        print(f"  positives {int((labelled['label'] == 1).sum()):,} "
              f"({(labelled['label'] == 1).mean():.1%}), "
              f"{labelled['doc_id'].nunique()} documents")

    schema.validate(df)
    if args.dry_run:
        print("\ndry run; nothing written")
        return 0
    schema.write(df, shard)

    summary = pd.DataFrame([
        {"slice": k, "paragraphs": v,
         "documents": int(df.loc[df["slice"] == k, "doc_id"].nunique()),
         "labelled": int(df.loc[df["slice"] == k, "label"].notna().sum()),
         "n_positive": int((df.loc[df["slice"] == k, "label"] == 1).sum()),
         "prevalence": (
             float((df.loc[(df["slice"] == k) & df["label"].notna(), "label"] == 1).mean())
             if df.loc[df["slice"] == k, "label"].notna().any() else None
         )}
        for k, v in sorted(after.items())
    ])
    save_table(summary, "final_slices",
               caption="Slices after restricting the test set to sampled paragraphs")
    print(f"\nwrote {shard.name}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
