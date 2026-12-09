"""Label real paragraphs with two independent LLM annotators.

Two annotators from different model families label every paragraph blind to
each other, at temperature 0, under the frozen guideline. Humans then
adjudicate every disagreement and audit a sample of the agreements.

What this does NOT produce is the reported reliability statistic. Agreement
between two deterministic decoders has no sampling variability to measure and
largely reflects shared pre-training; the kappa the report quotes comes from
a human-human double-labelled sample. See docs/labelling_guideline.md section 5.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from safedoc import schema
from safedoc.config import INTERIM, PROCESSED
from safedoc.labeling.annotate_llm import (
    AnthropicAnnotator,
    GeminiAnnotator,
    annotate_frame,
)


def select(df: pd.DataFrame, *, slice_name: str, max_paragraphs: int | None,
           seed: int = 441) -> pd.DataFrame:
    """Take paragraphs for labelling, spreading the budget across documents.

    Yield is extremely concentrated -- a handful of documents carry most of
    the paragraphs -- so taking the first N would label a few long documents
    exhaustively and leave the rest untouched. That would inflate the
    intra-document correlation and shrink the effective sample size, which is
    the quantity every interval in the report depends on. Round-robin across
    documents instead.
    """
    block = df[df["slice"] == slice_name].copy()
    if max_paragraphs is None or len(block) <= max_paragraphs:
        return block

    block = block.sample(frac=1.0, random_state=seed)
    block["_rank"] = block.groupby("doc_id").cumcount()
    block = block.sort_values(["_rank", "doc_id"])
    return block.head(max_paragraphs).drop(columns="_rank")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", default="val_real",
                        choices=["val_real", "test_real_internal"])
    parser.add_argument("--max", type=int, default=None,
                        help="cap the number of paragraphs labelled")
    parser.add_argument("--annotator", default="both",
                        choices=["both", "llm_a", "llm_b"])
    args = parser.parse_args()

    shards = sorted(PROCESSED.glob("paragraphs_*.parquet"))
    if not shards:
        print("no paragraph shards; run scripts/30_build_paragraphs.py first",
              file=sys.stderr)
        return 1
    df = pd.concat([schema.read(p) for p in shards], ignore_index=True)

    todo = select(df, slice_name=args.slice, max_paragraphs=args.max)
    if todo.empty:
        print(f"no paragraphs in slice {args.slice!r}", file=sys.stderr)
        return 1

    print(f"labelling {len(todo):,} paragraphs from {todo['doc_id'].nunique()} "
          f"documents in slice {args.slice!r}")

    annotators = []
    if args.annotator in ("both", "llm_a"):
        annotators.append(AnthropicAnnotator())
    if args.annotator in ("both", "llm_b"):
        annotators.append(GeminiAnnotator())

    for annotator in annotators:
        out_path = INTERIM / f"labels_{args.slice}_{annotator.name}.jsonl"
        print(f"  {annotator.name} -> {out_path.name}")
        result = annotate_frame(todo, annotator, out_path=out_path)
        ok = result["label"].notna()
        print(f"    done: {int(ok.sum()):,} labelled, {int((~ok).sum())} errors, "
              f"positives {int(result.loc[ok, 'label'].sum()):,} "
              f"({result.loc[ok, 'label'].mean():.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
