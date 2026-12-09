"""Write agreed and adjudicated labels back into the paragraph shards.

Until this runs, labels live in annotation files and the shards carry none, so
the freeze gate has nothing to freeze and anything reading the shards sees an
unlabelled corpus.

Precedence, highest first:

1.  **Human adjudication.** A filled-in `ADJUDICATE_*.csv` row always wins.
2.  **Both annotators agree.** Taken as the label, recorded as `adjudicated`.
3.  **Annotators disagree and no human has ruled.** Left UNLABELLED, on
    purpose. Resolving a disagreement by coin-flip, or by preferring one
    model, would bury exactly the paragraphs the human queue exists for.

Nothing here invents a label, and nothing overwrites a human.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from safedoc import schema
from safedoc.config import INTERIM, PROCESSED

SLICES = ("val_real", "test_real_internal")


def _read_annotations(slice_name: str) -> pd.DataFrame | None:
    a_path = INTERIM / f"labels_{slice_name}_llm_a.jsonl"
    b_path = INTERIM / f"labels_{slice_name}_llm_b.jsonl"
    if not a_path.exists():
        return None
    a = pd.read_json(a_path, lines=True).dropna(subset=["label"])
    if not b_path.exists():
        print(f"  {slice_name}: only annotator A has finished; nothing applied "
              f"(a single annotator cannot produce an agreed label)")
        return None
    b = pd.read_json(b_path, lines=True).dropna(subset=["label"])
    merged = a.merge(b, on="para_id", suffixes=("_a", "_b"))
    merged["agreed"] = merged["label_a"].astype(int) == merged["label_b"].astype(int)
    return merged


def _read_adjudications(slice_name: str) -> pd.DataFrame:
    path = INTERIM / f"ADJUDICATE_{slice_name}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["para_id", "adjudicated_label", "adjudicated_category"])
    sheet = pd.read_csv(path)
    filled = sheet[sheet["adjudicated_label"].notna()
                   & (sheet["adjudicated_label"].astype(str).str.strip() != "")]
    return filled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    shard = PROCESSED / "paragraphs_exhibits.parquet"
    if not shard.exists():
        print("no exhibit shard; run scripts/30_build_paragraphs.py", file=sys.stderr)
        return 1
    df = schema.read(shard)

    applied_total = 0
    for slice_name in SLICES:
        merged = _read_annotations(slice_name)
        if merged is None:
            continue

        agreed = merged[merged["agreed"]]
        mask = df["para_id"].isin(agreed["para_id"])
        label_map = dict(zip(agreed["para_id"], agreed["label_a"].astype(int), strict=True))
        cat_map = dict(zip(agreed["para_id"], agreed["category_a"], strict=True))

        df.loc[mask, "label"] = df.loc[mask, "para_id"].map(label_map).astype("Int8")
        df.loc[mask, "label_category"] = df.loc[mask, "para_id"].map(cat_map)
        df.loc[mask, "label_source"] = "adjudicated"

        # A positive with no category violates the schema, so fall back to the
        # other annotator's category before giving up on the row.
        fix = mask & (df["label"] == 1) & df["label_category"].isna()
        if fix.any():
            fallback = dict(zip(agreed["para_id"], agreed["category_b"], strict=True))
            df.loc[fix, "label_category"] = df.loc[fix, "para_id"].map(fallback)
        still_bad = mask & (df["label"] == 1) & df["label_category"].isna()
        if still_bad.any():
            print(f"  {slice_name}: {int(still_bad.sum())} agreed positives have no "
                  f"category from either annotator; left unlabelled")
            df.loc[still_bad, ["label", "label_category", "label_source"]] = pd.NA

        human = _read_adjudications(slice_name)
        if not human.empty:
            hmask = df["para_id"].isin(human["para_id"])
            hlab = dict(zip(human["para_id"], human["adjudicated_label"].astype(int), strict=True))
            hcat = dict(zip(human["para_id"], human.get("adjudicated_category"), strict=True))
            df.loc[hmask, "label"] = df.loc[hmask, "para_id"].map(hlab).astype("Int8")
            df.loc[hmask, "label_category"] = df.loc[hmask, "para_id"].map(hcat)
            df.loc[hmask, "label_source"] = "adjudicated"
            print(f"  {slice_name}: {int(hmask.sum())} human adjudications applied")

        n_disagree = int((~merged["agreed"]).sum())
        n_applied = int((df["para_id"].isin(agreed["para_id"]) & df["label"].notna()).sum())
        applied_total += n_applied
        print(f"  {slice_name}: {len(merged):,} double-labelled, "
              f"{n_applied:,} applied, {n_disagree:,} left unlabelled for human review "
              f"({n_disagree / max(len(merged), 1):.1%} disagreement)")

    schema.validate(df)
    if args.dry_run:
        print(f"\ndry run: {applied_total:,} labels would be written to {shard.name}")
        return 0

    schema.write(df, shard)
    labelled = df[df["label"].notna()]
    print(f"\nwrote {shard.name}: {len(labelled):,} labelled of {len(df):,}")
    for slice_name, block in labelled.groupby("slice"):
        print(f"  {slice_name}: {len(block):,} labelled, "
              f"{int((block['label'] == 1).sum()):,} positive "
              f"({(block['label'] == 1).mean():.1%}), {block['doc_id'].nunique()} documents")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
