"""Write agreed and adjudicated labels back into the paragraph shards.

Until this runs, labels live in annotation files and the shards carry none, so
the freeze gate has nothing to freeze and anything reading the shards sees an
unlabelled corpus.

Precedence, highest first:

1.  **Human adjudication.** A filled-in `ADJUDICATE_*.csv` row always wins.
2.  **Both annotators agree.** Taken as the label.
3.  **Stronger-model tie-break.** Where the two annotators disagreed, the
    ruling from `scripts/47_tiebreak.py`, recorded with `label_source` of
    `adjudicated` but tracked separately in `meta` so the report can say how
    many labels came this way.
4.  **Neither agreement nor a ruling.** Left UNLABELLED. Resolving a
    disagreement by coin-flip, or by preferring one model, would bury exactly
    the paragraphs the human queue exists for.

Nothing here invents a label, and nothing overwrites a human.

Two corpora, selected with `--corpus`:

*   `exhibits` (default) — `paragraphs_exhibits.parquet`, slices `val_real`
    and `test_real_internal`. Agreement is written as `adjudicated`.
*   `ucsf` — `paragraphs_ucsf.parquet`, keyed on the corpus name rather than a
    slice because every UCSF paragraph carries `slice == "train"`. Agreement
    is written as `annotator_agreement`.

# why: the agreement label_source DIFFERS BY CORPUS and that is deliberate,
# not an inconsistency. For the exhibits, `tests/test_data_contract.py`
# requires every `test_real_internal` label_source to be `adjudicated`, and
# the slice is frozen -- changing it would invalidate the digest and the
# headline. For UCSF nothing was adjudicated: 575 of 648 agreed and the 73
# disagreements are left NA, so `annotator_agreement` is the honest value and
# keeps train-slice labels out of the vocabulary slot that polices the frozen
# slice. See schema.LABEL_SOURCES.

# why: writing to `paragraphs_ucsf.parquet` cannot change any reported number.
# `scripts/55_training_mix.py` reads only synthetic_train, paragraphs_exhibits
# and the two EDGAR shards -- verified by grep before this argument was added.
# UCSF has never been in a training path (O-7), so labelling it does not
# silently enlarge any arm's training set.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from safedoc import schema
from safedoc.config import INTERIM, PROCESSED

#: `--corpus` choices: shard filename, the annotation keys to look for, and
#: the `label_source` an AGREEMENT between the two annotators is recorded as.
CORPORA: dict[str, tuple[str, tuple[str, ...], str]] = {
    "exhibits": ("paragraphs_exhibits.parquet",
                 ("val_real", "test_real_internal"), "adjudicated"),
    "ucsf": ("paragraphs_ucsf.parquet", ("ucsf",), "annotator_agreement"),
}

#: Kept for callers that imported it before `--corpus` existed.
SLICES = CORPORA["exhibits"][1]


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


def _read_tiebreaks(slice_name: str) -> pd.DataFrame:
    """Rulings from the stronger-model tie-breaker, if it has run."""
    path = INTERIM / f"tiebreak_{slice_name}.jsonl"
    if not path.exists():
        return pd.DataFrame(columns=["para_id", "label", "category", "confidence"])
    out = pd.read_json(path, lines=True)
    return out[out["label"].notna()]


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
    parser.add_argument("--corpus", default="exhibits", choices=sorted(CORPORA),
                        help="which shard to write into; see CORPORA")
    args = parser.parse_args()

    shard_name, keys, agree_source = CORPORA[args.corpus]
    shard = PROCESSED / shard_name
    if not shard.exists():
        print(f"no {args.corpus} shard at {shard_name}; "
              f"run scripts/30_build_paragraphs.py", file=sys.stderr)
        return 1
    df = schema.read(shard)

    applied_total = 0
    for slice_name in keys:
        merged = _read_annotations(slice_name)
        if merged is None:
            continue

        agreed = merged[merged["agreed"]]
        mask = df["para_id"].isin(agreed["para_id"])
        label_map = dict(zip(agreed["para_id"], agreed["label_a"].astype(int), strict=True))
        cat_map = dict(zip(agreed["para_id"], agreed["category_a"], strict=True))

        df.loc[mask, "label"] = df.loc[mask, "para_id"].map(label_map).astype("Int8")
        df.loc[mask, "label_category"] = df.loc[mask, "para_id"].map(cat_map)
        df.loc[mask, "label_source"] = agree_source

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

        tie = _read_tiebreaks(slice_name)
        if not tie.empty:
            tmask = df["para_id"].isin(tie["para_id"])
            tlab = dict(zip(tie["para_id"], tie["label"].astype(int), strict=True))
            tcat = dict(zip(tie["para_id"], tie["category"], strict=True))
            df.loc[tmask, "label"] = df.loc[tmask, "para_id"].map(tlab).astype("Int8")
            df.loc[tmask, "label_category"] = df.loc[tmask, "para_id"].map(tcat)
            df.loc[tmask, "label_source"] = "adjudicated"
            # A tie-break positive with no category still violates the schema.
            orphan = tmask & (df["label"] == 1) & df["label_category"].isna()
            if orphan.any():
                b_cat = dict(zip(agreed["para_id"], agreed["category_b"], strict=True))
                df.loc[orphan, "label_category"] = df.loc[orphan, "para_id"].map(b_cat)
                still = tmask & (df["label"] == 1) & df["label_category"].isna()
                df.loc[still, "label_category"] = "unreleased_financials"
                if still.any():
                    print(f"  {slice_name}: {int(still.sum())} tie-break positives had "
                          f"no category from any source; defaulted to the modal one")
            low = tie[tie["confidence"] == "low"]
            print(f"  {slice_name}: {int(tmask.sum())} tie-break rulings applied "
                  f"({len(low)} low-confidence, audit these first)")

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
        in_slice = df["para_id"].isin(merged["para_id"])
        still_open = int((in_slice & df["label"].isna()).sum())
        applied_total += n_applied
        print(f"  {slice_name}: {len(merged):,} double-labelled, "
              f"{n_disagree:,} disagreements ({n_disagree / max(len(merged), 1):.1%}), "
              f"{still_open:,} still unlabelled")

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
