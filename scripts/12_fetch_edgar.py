"""Fetch SEC EDGAR text: training negatives and the real-public test slice.

Requires SEC_IDENTITY in .env — the SEC asks for a real name and contact
email on every request. The script refuses to run without one rather than
sending a placeholder.
"""

from __future__ import annotations

import argparse
import sys

from safedoc import schema
from safedoc.config import PROCESSED
from safedoc.data.edgar import TEST_TICKERS, TRAIN_TICKERS, fetch_filings, to_paragraphs
from safedoc.eval.report import save_table

import pandas as pd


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
        df["para_id"] = [f"{d}:p{i:04d}" for i, d in
                         zip(range(len(df)), df["doc_id"].astype(str), strict=True)]
        schema.write(df, PROCESSED / f"edgar_{name}.parquet")

        rows.append({"set": name, "slice": slice_name, "companies": n,
                     "documents": int(df["doc_id"].nunique()),
                     "paragraphs_before_dedup": before,
                     "paragraphs": len(df),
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
