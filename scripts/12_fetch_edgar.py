"""Fetch SEC EDGAR text: training negatives and the real-public test slice.

Requires SEC_IDENTITY in .env — the SEC asks for a real name and contact
email on every request. The script refuses to run without one rather than
sending a placeholder.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from safedoc import schema
from safedoc.config import PROCESSED
from safedoc.data.edgar import TEST_TICKERS, TRAIN_TICKERS, fetch_filings, to_paragraphs
from safedoc.eval.report import save_table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-companies", type=int, default=12)
    parser.add_argument("--test-companies", type=int, default=12)
    parser.add_argument("--test-year-from", type=int, default=2025)
    args = parser.parse_args()

    try:
        from safedoc.config import sec_identity
        sec_identity()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    rows = []
    for name, tickers, slice_name, year_from, n in (
        ("train", TRAIN_TICKERS, "train", None, args.train_companies),
        ("test", TEST_TICKERS, "test_real_public", args.test_year_from, args.test_companies),
    ):
        print(f"fetching EDGAR {name} ({n} companies)")
        docs = fetch_filings(tickers[:n], year_from=year_from)
        paragraphs = to_paragraphs(docs, slice_name=slice_name)
        df = schema.to_frame(paragraphs)

        # Risk-factor prose repeats across issuers; deduplicate hard.
        before = len(df)
        df = df.drop_duplicates(subset="text").reset_index(drop=True)

        # why: de-duplicating WITHIN a set is not enough, and the project's own
        # contract test caught the gap. Filing boilerplate -- forward-looking
        # statements, accounting-policy prose -- recurs across issuers, so a
        # paragraph can survive in both the training and the test pull and the
        # test slice then contains text the model trained on. Three paragraphs
        # did exactly that on the first run.
        #
        # why: the drop falls on TEST, never on train. A training paragraph that
        # also appears in test is harmless to remove from test and corrupting to
        # leave there; removing it from train instead would leave the
        # contamination in the slice whose entire purpose is to be a clean
        # negative control.
        #
        # why: compared on exact text, matching tests/test_data_contract.py
        # rather than a normalised form of our own -- a dedup that is stricter
        # or looser than the contract it satisfies will drift from it.
        if slice_name.startswith("test"):
            train_text: set[str] = set()
            for shard in sorted(PROCESSED.glob("*.parquet")):
                other = schema.read(shard)
                train_text |= set(
                    other.loc[other["slice"] == "train", "text"].dropna().astype(str)
                )
            collides = df["text"].astype(str).isin(train_text)
            if collides.any():
                print(f"  dropping {int(collides.sum())} paragraph(s) that also "
                      f"appear in a training slice")
                df = df.loc[~collides].reset_index(drop=True)
        df["para_id"] = [f"{d}:p{i:04d}" for i, d in
                         zip(range(len(df)), df["doc_id"].astype(str), strict=True)]
        schema.write(df, PROCESSED / f"edgar_{name}.parquet")

        # why: the slice-level results-integrity test requires a prevalence or
        # positive count beside every per-slice row, and it is right to. This
        # slice is 100% negative BY CONSTRUCTION -- EDGAR filings are published
        # documents, so every paragraph is a known negative and no labelling
        # decision was made. Recording 0 explicitly is the point: it is what
        # makes the false-alarm rate readable, since precision is undefined at
        # zero prevalence and only a flag rate can be reported on this slice.
        rows.append({"set": name, "slice": slice_name, "companies": n,
                     "n_positive": int((df["label"] == 1).sum()),
                     "prevalence": 0.0,
                     "documents": int(df["doc_id"].nunique()),
                     "paragraphs_before_dedup": before,
                     "paragraphs": len(df),
                     "cross_set_duplicates_dropped": int(collides.sum())
                     if slice_name.startswith("test") else 0,
                     "duplicates_removed": before - len(df)})
        print(f"  {len(df):,} paragraphs from {df['doc_id'].nunique()} sections "
              f"({before - len(df):,} duplicates removed)")

    summary = pd.DataFrame(rows)
    save_table(summary, "edgar_corpus", caption="SEC EDGAR text pulled directly")
    print()
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
