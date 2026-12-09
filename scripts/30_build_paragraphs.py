"""Turn raw documents into the project's paragraph corpus.

Reads the source manifests, cleans each document (stripping litigation
production artifacts), segments it into paragraphs, deduplicates, assigns
group identifiers that later splits must not break, and writes
schema-conformant shards.

This is where the number that governs the whole evaluation is produced: how
many real internal paragraphs exist to label. Every interval in the report is
a function of it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from safedoc import schema
from safedoc.config import INTERIM, MANIFESTS, PROCESSED, RAW, TABLES
from safedoc.eval.report import save_table
from safedoc.text import clean as C
from safedoc.text import segment as S

# Exhibit prefixes to exclude: expert demonstratives and expert-report figures
# are lawyers' and economists' exhibits, not the companies' own internal
# writing, so they are the wrong register for this task.
EXCLUDED_PREFIX = re.compile(r"^(UPXD|PTX\d+A$)", re.IGNORECASE)

# Slide decks yield very little usable prose: one sampled deck produced two
# paragraphs from eight pages, against fifty from a nine-page email thread.
PREFERRED_TYPES = ("email", "other")


def _norm_for_dedup(text: str) -> str:
    """Normalise hard enough that forwards and drafts collide."""
    t = text.lower()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[^\w\s]", "", t)
    return t.strip()


def build_exhibits(*, min_words: int, include_decks: bool) -> pd.DataFrame:
    manifest_path = MANIFESTS / "exhibit_documents.jsonl"
    if not manifest_path.exists():
        print(f"no exhibit manifest at {manifest_path}", file=sys.stderr)
        return pd.DataFrame()

    rows = [json.loads(line) for line in manifest_path.open()]
    usable = [r for r in rows if r.get("usable")]

    kept, skipped = [], defaultdict(int)
    for record in usable:
        exhibit_id = record["exhibit_id"]
        if EXCLUDED_PREFIX.match(exhibit_id):
            skipped["excluded_prefix"] += 1
            continue
        if not include_decks and record.get("doc_type_guess") not in PREFERRED_TYPES:
            skipped["deck_or_other_type"] += 1
            continue
        txt_path = Path(record["local_txt"])
        if not txt_path.is_absolute():
            txt_path = Path.cwd() / txt_path
        if not txt_path.exists():
            skipped["text_missing"] += 1
            continue
        kept.append((record, txt_path))

    print(f"  exhibits usable={len(usable)} kept={len(kept)} " + 
          " ".join(f"{k}={v}" for k, v in skipped.items()))

    paragraphs = []
    for record, txt_path in kept:
        raw = txt_path.read_text(errors="replace")
        # Every exhibit is a single document; the case is the company proxy
        # since each case concerns one defendant's internal documents.
        company = {"doj_google_2020": "google", "doj_google_2023": "google",
                   "ftc_microsoft": "microsoft"}.get(record["case"], record["case"])
        paragraphs.extend(
            S.to_paragraphs(
                raw,
                doc_id=record["exhibit_id"],
                source=f"exhibit_{record['case']}" if record["case"] != "ftc_microsoft"
                       else "exhibit_ftc_microsoft",
                slice="test_real_internal",
                company_id=company,
                doc_type=record.get("doc_type_guess") or "other",
                min_words=min_words,
            )
        )
    return schema.to_frame(paragraphs)


def build_ucsf(*, min_words: int) -> pd.DataFrame:
    manifest_path = MANIFESTS / "ucsf_documents.jsonl"
    if not manifest_path.exists():
        print(f"no UCSF manifest at {manifest_path}", file=sys.stderr)
        return pd.DataFrame()

    rows = [json.loads(line) for line in manifest_path.open()]
    by_id = {r["doc_id"]: r for r in rows}

    # The fetcher writes its manifest at the end of a run, so a run killed
    # part-way leaves documents on disk that the manifest does not list.
    # Walk the directory instead and fall back to minimal metadata, rather
    # than silently dropping the documents we already paid to download.
    on_disk = sorted(p.stem for p in (RAW / "ucsf").glob("*.ocr"))
    missing = [d for d in on_disk if d not in by_id]
    if missing:
        print(f"  note: {len(missing)} documents on disk are absent from the "
              f"manifest; including them with minimal metadata")
    records = [by_id.get(d, {"doc_id": d}) for d in on_disk]

    paragraphs = []
    for record in records:
        doc_id = record["doc_id"]
        path = RAW / "ucsf" / f"{doc_id}.ocr"
        if not path.exists():
            continue
        raw = path.read_text(errors="replace")
        paragraphs.extend(
            S.to_paragraphs(
                raw,
                doc_id=doc_id,
                source=record.get("source") or "ucsf_mckinsey",
                slice="train",
                company_id=record.get("collection", "ucsf").split()[0].lower(),
                doc_type=record.get("type") or "document",
                min_words=min_words,
            )
        )
    return schema.to_frame(paragraphs)


def split_val_test(df: pd.DataFrame, *, val_fraction: float = 0.25,
                   seed: int = 441) -> pd.DataFrame:
    """Carve a real validation slice out of the exhibits, before any labelling.

    The threshold must be chosen on REAL validation paragraphs, and it must be
    chosen on paragraphs that resemble the test paragraphs. Using UCSF for
    this instead would mean calibrating on consulting and pharma memos and
    applying the result to tech-company email -- a shift in industry, era and
    text quality at once.

    Two things this deliberately does NOT do.

    It does not split by company. Company here is confounded with era and with
    text quality (the Microsoft exhibits are older and far more often
    rasterised), so a Microsoft-versus-Google split would hard-code the exact
    confound the evaluation is trying to break, and with two companies it
    offers one degree of freedom for estimating transfer error.

    It does not split by paragraph. The unit is `group_id`, which already
    links documents sharing text, so a thread cannot straddle the boundary.

    Instead it stratifies across the source cases, so both appear on both
    sides, and leaves a case-to-case transfer check available as a separate
    diagnostic.
    """
    from sklearn.model_selection import GroupShuffleSplit

    groups = df[["group_id", "source"]].drop_duplicates("group_id")
    val_groups: set[str] = set()
    for source, block in groups.groupby("source"):
        if len(block) < 2:
            continue
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        _, val_idx = next(splitter.split(block, groups=block["group_id"]))
        val_groups.update(block.iloc[val_idx]["group_id"])

    out = df.copy()
    out.loc[out["group_id"].isin(val_groups), "slice"] = "val_real"
    return out


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop repeated paragraphs, keeping the first occurrence.

    Litigation productions contain drafts, forwards and attachment copies of
    the same text under different document IDs. Each duplicate positive cuts
    the effective sample size further, on top of the clustering penalty, so
    this must happen before the test slice is frozen and counted.
    """
    norm = df["text"].map(_norm_for_dedup)
    is_dup = norm.duplicated(keep="first")
    report = (
        df.loc[is_dup, ["para_id", "doc_id", "source"]]
        .assign(normalised=norm[is_dup].str.slice(0, 80))
        .head(100)
    )
    return df.loc[~is_dup].copy(), report


def assign_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Set group_id so related paragraphs never straddle a split.

    Documents that share substantial text are one family: in a litigation
    production the same email thread reappears inside every forward of it.
    Grouping by document alone would let a thread's two halves land on
    opposite sides of a split.
    """
    df = df.copy()
    # Link documents that share any normalised paragraph.
    norm = df["text"].map(_norm_for_dedup)
    doc_of = df["doc_id"].to_numpy()
    families: dict[str, str] = {}
    by_text: dict[str, str] = {}
    for text_key, doc in zip(norm, doc_of, strict=True):
        root = by_text.get(text_key)
        if root is None:
            by_text[text_key] = families.get(doc, doc)
        else:
            families[doc] = root
    df["group_id"] = [
        f"{company}||{families.get(doc, doc)}"
        for company, doc in zip(df["company_id"].astype(str), df["doc_id"].astype(str), strict=True)
    ]
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-words", type=int, default=8,
                        help="drop paragraphs shorter than this")
    parser.add_argument("--include-decks", action="store_true",
                        help="include slide decks, which yield little prose")
    args = parser.parse_args()

    print("building paragraph corpus")
    frames = {}
    print("exhibits (real internal, the headline test slice):")
    frames["exhibits"] = build_exhibits(min_words=args.min_words,
                                        include_decks=args.include_decks)
    print("UCSF (real internal, training and validation):")
    frames["ucsf"] = build_ucsf(min_words=args.min_words)

    summary_rows = []
    for name, frame in frames.items():
        if frame.empty:
            continue
        deduped, dup_report = deduplicate(frame)
        deduped = assign_groups(deduped)
        if name == "exhibits":
            deduped = split_val_test(deduped)
        schema.validate(deduped)

        out = PROCESSED / f"paragraphs_{name}.parquet"
        schema.write(deduped, out)

        for slice_name, block in deduped.groupby("slice"):
            summary_rows.append({
                "source_set": f"{name} [{slice_name}]",
                "documents": int(block["doc_id"].nunique()),
                "groups": int(block["group_id"].nunique()),
                "paragraphs_before_dedup": pd.NA,
                "paragraphs": int(len(block)),
                "duplicates_removed": pd.NA,
                "median_words": int(block["n_words"].median()),
                "paragraphs_per_doc": round(len(block) / max(block["doc_id"].nunique(), 1), 1),
            })
        summary_rows.append({
            "source_set": name,
            "documents": int(deduped["doc_id"].nunique()),
            "groups": int(deduped["group_id"].nunique()),
            "paragraphs_before_dedup": int(len(frame)),
            "paragraphs": int(len(deduped)),
            "duplicates_removed": int(len(frame) - len(deduped)),
            "median_words": int(deduped["n_words"].median()),
            "paragraphs_per_doc": round(len(deduped) / max(deduped["doc_id"].nunique(), 1), 1),
        })
        if not dup_report.empty:
            dup_report.to_csv(INTERIM / f"duplicates_{name}.csv", index=False)
        print(f"  {name}: {len(deduped):,} paragraphs from "
              f"{deduped['doc_id'].nunique()} documents "
              f"({len(frame) - len(deduped):,} duplicates removed)")

    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        save_table(summary, "paragraph_corpus",
                   caption="Paragraph corpus after cleaning, segmentation and deduplication")
        print()
        print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
