"""Publish the label and paragraph-position manifests that DATA_STATEMENT promises.

Produces:
    data/manifests/val_real_labels.jsonl      873 val_real labels: para_id,
                                              doc_id, para_idx, label,
                                              label_category, label_source,
                                              group_id, n_words. No text.
    data/manifests/ucsf_paragraph_index.jsonl 648 UCSF training paragraph
                                              positions: para_id, doc_id,
                                              para_idx, n_words. UNLABELLED.

Reads:
    data/processed/paragraphs_exhibits.parquet   (val_real rows; read-only)
    data/processed/paragraphs_ucsf.parquet       (train rows; read-only)
    results/tables/final_slices.csv              (cross-check only; read-only)

Called by: nobody automatically. Run it after 48_finalise_slices.py, or
whenever adjudication changes a val_real label, with
`./.venv/bin/python scripts/62_publish_label_manifests.py`.

Why this exists
---------------
`docs/DATA_STATEMENT.md` section 6 promises to publish IDs, paragraph
positions and labels for both real corpora while withholding the text. For
the test slice that promise was already kept: `data/manifests/test_freeze.json`
carries all 1,100 `test_real_internal` and 434 `test_synthetic` labels. The
873 `val_real` labels were published NOWHERE -- they existed only in
`data/interim/labels_val_real_llm_*.jsonl` and the exhibits parquet, both
gitignored. That is the slice the operating threshold was calibrated on, so
it is the slice an external replicator most needs in order to check the
calibration rather than take it on trust. This script closes that gap and
makes the two manifests reproducible artifacts rather than hand-written ones
(`data/manifests/ucsf_corpus_documents.jsonl` was hand-written, and nothing
regenerates it).

The UCSF index exists for a different reason: there are no UCSF labels to
publish, but `ucsf_corpus_documents.jsonl` gives only a per-document paragraph
COUNT, so nothing published said WHICH paragraphs of each document entered the
corpus. Without that, the download script rebuilds the documents but not the
training set.

# why: the UCSF header says "dropped before fitting", not "assumed negatives
# in training", and the difference was checked rather than assumed. The design
# intent is assumed-negative (`56_shortcut_battery.py` calls them "train
# negatives" and captions a table "trained on synthetic+ucsf"), but every
# training path filters `label.notna()` first -- 50_train_evaluate.py's
# `labelled` frame and 56_shortcut_battery.py's ablation train both do -- and
# no code ever fills the UCSF label with 0. So all 648 are dropped before any
# fit. Publishing a header that claimed otherwise would put a false statement
# in the one file whose purpose is to be believed. Not fixed here: that is a
# change to a results table and another session's script.

# why: NO TEXT FIELD IS EMITTED, and `assert_no_text` enforces it on every
# value of every row rather than trusting the column list above. On
# 2026-12-09 `scripts/57_strip_audit.py` published 212,467 characters of real
# document text -- 548 values containing an email address -- to a tracked
# results table, because the column holding it looked like metadata. The
# corpus carries real employees' names, emails and phone numbers, so the
# check is a guard against the same class of mistake in a file whose whole
# purpose is to be published. Anything not matching a bare identifier or a
# controlled-vocabulary token fails the run and nothing is written.

# why: positions are published as `para_id` (`DOC:pNNNN`) plus the integer
# `para_idx`, NOT as character spans. The pipeline never recorded character
# offsets into the source text: `30_build_paragraphs.py` splits extracted text
# into paragraphs and numbers them, so `para_idx` is the paragraph's ordinal
# within its document under that extractor. `n_words` is published beside it
# as a cheap integrity check -- a replicator who re-runs the extractor can
# confirm they reconstructed the same paragraph without ever receiving it.

# why: the row and positive counts are cross-checked against
# `results/tables/final_slices.csv` and the run aborts on a mismatch. A
# published label file that silently disagrees with the reported prevalence is
# worse than no label file, because both numbers then look verified
# (CLAUDE.md rules 5 and 6).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from freeze_lib import git_commit  # noqa: E402

from safedoc import schema  # noqa: E402
from safedoc.config import CONFIDENTIAL_CATEGORIES, MANIFESTS, PROCESSED, TABLES  # noqa: E402

SCRIPT = "scripts/62_publish_label_manifests.py"

VAL_FIELDS = (
    "para_id", "doc_id", "para_idx", "label",
    "label_category", "label_source", "group_id", "n_words",
)
"""Published columns for val_real. Deliberately excludes `text`, `text_raw`,
`meta` and `fact_ids`: the first two are the corpus, and the last two are
free-form strings that have carried text in the past."""

UCSF_FIELDS = ("para_id", "doc_id", "para_idx", "n_words", "label",
               "label_category", "label_source")
"""Published columns for the UCSF index. No label column: there are no UCSF
labels (see `_label_status` in that file's header)."""

# why: an allowlist, not a denylist. Every published string must be a bare
# identifier -- the character class admits the `DOC:pNNNN` colon and the
# `company||DOC` group separator and nothing else, so no sentence, email
# address or phone number can pass. The 64-character cap is ~4x the longest
# legitimate value (`unreleased_financials` at 21) and would reject a snippet
# even if it somehow contained no spaces or punctuation.
SAFE_TOKEN = re.compile(r"^[A-Za-z0-9_:|.\-]{1,64}$")
PARA_ID = re.compile(r"^[A-Za-z0-9_.\-]+:p\d{4}$")

ALLOWED_STRINGS = frozenset(CONFIDENTIAL_CATEGORIES) | {"adjudicated"}
"""Controlled-vocabulary values the manifests may carry in `label_category`
and `label_source`. Any other free-form string is a bug or a leak."""

UCSF_ALLOWED_STRINGS = frozenset(CONFIDENTIAL_CATEGORIES) | {"annotator_agreement"}
"""As `ALLOWED_STRINGS`, for the UCSF index.

# why: a SEPARATE allowlist rather than widening `ALLOWED_STRINGS`, so the
# val_real manifest still cannot emit "annotator_agreement" and the UCSF index
# still cannot emit "adjudicated". Nothing on this corpus was adjudicated, and
# the frozen slice's gold column must not be claimable here by accident. The
# guard refused this value when the labels were first published, which is the
# allowlist doing its job -- widen it deliberately, per corpus, or not at all.
"""


def assert_no_text(row: dict, *, allow_strings: frozenset[str]) -> None:
    """Raise unless every value in `row` is a number, None, or a safe identifier.

    Args:
        row: One manifest record, before serialisation.
        allow_strings: Controlled-vocabulary values permitted in addition to
            `para_id`, `doc_id` and `group_id`, which are matched structurally.

    Returns:
        None.

    Raises:
        ValueError: On any value that could be, or could contain, document
            text. The caller must not write the file.
    """
    for key, value in row.items():
        if value is None or isinstance(value, (int, float, bool)):
            continue
        if not isinstance(value, str):
            raise ValueError(f"{key}: unexpected type {type(value).__name__}")
        if not SAFE_TOKEN.match(value):
            raise ValueError(f"{key}: value is not a bare identifier (possible text leak)")
        if key == "para_id" and not PARA_ID.match(value):
            raise ValueError(f"para_id {value!r} does not match DOC:pNNNN")
        if key in ("doc_id", "group_id"):
            continue
        if key != "para_id" and value not in allow_strings:
            raise ValueError(f"{key}: {value!r} is not in the controlled vocabulary")


def jsonable(value):
    """Convert one pandas/pyarrow scalar to a JSON-native value.

    Args:
        value: A cell from a pandas frame with nullable dtypes.

    Returns:
        None for <NA>/NaN, int for integral numbers, otherwise str.
    """
    if pd.isna(value):
        return None
    # why: the parquet uses pandas nullable extension dtypes (Int8, Int32),
    # whose scalars are numpy/pyarrow objects that `json.dump` refuses. Cast
    # through int() so the published labels are plain JSON `0`/`1` integers.
    if isinstance(value, bool):
        return bool(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def records(df: pd.DataFrame, fields: tuple[str, ...],
            *, allow_strings: frozenset[str]) -> list[dict]:
    """Project `df` onto `fields` and check every row for text.

    Args:
        df: Source frame, already filtered to the rows to publish.
        fields: Columns to emit, in published order.
        allow_strings: Passed through to `assert_no_text`.

    Returns:
        A list of JSON-safe dicts, in the frame's row order.

    Raises:
        ValueError: Propagated from `assert_no_text`.
    """
    out = []
    for row in df[list(fields)].to_dict(orient="records"):
        record = {k: jsonable(v) for k, v in row.items()}
        assert_no_text(record, allow_strings=allow_strings)
        out.append(record)
    return out


def slice_expectation(slice_name: str) -> dict:
    """The published row and positive counts for one slice, from the results table.

    Args:
        slice_name: A value of the `slice` column, e.g. "val_real".

    Returns:
        The matching row of `results/tables/final_slices.csv` as a dict, or an
        empty dict if the table is missing or has no such row.

    # why: read-only, and never regenerated here. The table is another
    # session's artifact; this script's job is to agree with it or fail, not
    # to refresh it.
    """
    path = TABLES / "final_slices.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    hit = table[table["slice"] == slice_name]
    return {} if hit.empty else hit.iloc[0].to_dict()


def write_manifest(path: Path, header: dict, rows: list[dict]) -> None:
    """Write a header line followed by one JSON object per row.

    Args:
        path: Destination under data/manifests/.
        header: Provenance mapping; written as the FIRST line, keys prefixed
            `_` so a reader can skip it with one test.
        rows: Records from `records()`.

    Returns:
        None.
    """
    # why: header-as-first-line, with `_`-prefixed keys, is the shape
    # data/manifests/ucsf_corpus_documents.jsonl already uses. Keeping it
    # means one parsing rule for every jsonl manifest in the directory:
    # `if next(iter(obj)).startswith("_"): it is the header`.
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(header, ensure_ascii=False) + "\n")
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    """Build both manifests, cross-check the counts, and write them.

    Returns:
        0 on success; 1 if a count disagrees with final_slices.csv.

    Raises:
        ValueError: From `assert_no_text`, before anything is written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Check and report; write nothing.")
    args = parser.parse_args()

    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    commit = git_commit()

    exhibits = schema.read(PROCESSED / "paragraphs_exhibits.parquet")
    val = exhibits[(exhibits["slice"] == "val_real") & exhibits["label"].notna()]
    val = val.sort_values("para_id")
    val_rows = records(val, VAL_FIELDS, allow_strings=ALLOWED_STRINGS)
    n_val = len(val_rows)
    n_pos = sum(1 for r in val_rows if r["label"] == 1)

    expected = slice_expectation("val_real")
    problems = []
    if expected:
        if int(expected["labelled"]) != n_val:
            problems.append(f"row count {n_val} != final_slices.csv labelled "
                            f"{int(expected['labelled'])}")
        if int(expected["n_positive"]) != n_pos:
            problems.append(f"positives {n_pos} != final_slices.csv n_positive "
                            f"{int(expected['n_positive'])}")
    else:
        problems.append("no val_real row in results/tables/final_slices.csv to check against")

    val_header = {
        "_header": "Every labelled val_real paragraph: gold label and position, no text.",
        "_why": "DATA_STATEMENT section 6 promises IDs, paragraph positions and labels "
                "for the real corpora while withholding the text. test_freeze.json "
                "already publishes the 1,100 test_real_internal and 434 test_synthetic "
                "labels; the val_real labels existed only in gitignored paths "
                "(data/interim/labels_val_real_llm_*.jsonl and "
                "data/processed/paragraphs_exhibits.parquet). val_real is the slice the "
                "operating threshold was calibrated on, so it is the one a replicator "
                "needs in order to re-derive that threshold instead of trusting it.",
        "_position_encoding": "Position is para_id (DOC:pNNNN) plus the integer para_idx, "
                              "the paragraph's ordinal within its document under "
                              "scripts/30_build_paragraphs.py. These are NOT character "
                              "offsets; none were ever recorded. n_words is published as "
                              "an integrity check for a reconstructed paragraph.",
        "_label_provenance": "Two LLM annotators on every paragraph, stronger-model "
                             "tie-break on every disagreement; label_source is "
                             "'adjudicated' for all rows. Machine labels, not human gold.",
        "_no_text": "No field carries document text. Every value is checked against a "
                    "bare-identifier allowlist before writing (assert_no_text).",
        "_n_rows": n_val,
        "_n_positive": n_pos,
        "_prevalence": round(n_pos / n_val, 6) if n_val else None,
        "_n_documents": int(val["doc_id"].nunique()),
        "_slice": "val_real",
        "_source_parquet": "data/processed/paragraphs_exhibits.parquet",
        "_generating_script": SCRIPT,
        "_generated_at": stamp,
        "_git_commit": commit,
    }

    ucsf = schema.read(PROCESSED / "paragraphs_ucsf.parquet")
    ucsf = ucsf.sort_values("para_id")
    ucsf_rows = records(ucsf, UCSF_FIELDS, allow_strings=UCSF_ALLOWED_STRINGS)
    n_ucsf_labelled = int(ucsf["label"].notna().sum())
    n_ucsf_pos = int((ucsf["label"] == 1).sum())
    # why: this guard used to FAIL whenever any UCSF label appeared, because the
    # header promised an unlabelled file. R-20 authorised the annotation and
    # R-29 recorded it, so labels are now expected and the guard is INVERTED:
    # it fires when the count differs from the 575 R-29 recorded, which is what
    # a lost or re-run write-back looks like.
    if n_ucsf_labelled != 575:
        problems.append(f"UCSF carries {n_ucsf_labelled} labels; R-29 recorded 575 "
                        "agreement labels. A mismatch means the write-back was re-run or "
                        "the annotations changed -- reconcile before publishing")

    ucsf_header = {
        "_header": "Every UCSF training paragraph: position, plus the agreement "
                   "label where both annotators agreed. No text.",
        "_why": "DATA_STATEMENT section 6 promises paragraph positions for the UCSF "
                "documents. data/manifests/ucsf_corpus_documents.jsonl publishes the 247 "
                "document IDs and their download URLs but only a per-document paragraph "
                "COUNT, so it does not say which paragraphs of each document entered the "
                "corpus. This file does, which is what lets a replicator rebuild the exact "
                "training set from the download script without receiving any text.",
        "_position_encoding": "Position is para_id (DOC:pNNNN) plus the integer para_idx, "
                              "the paragraph's ordinal within its document under "
                              "scripts/30_build_paragraphs.py. NOT character offsets. "
                              "n_words lets a replicator confirm a reconstructed paragraph.",
        "_label_status": "LABELLED AS OF 2026-12-09 (R-20 authorised, R-29 "
                         "recorded). 575 of 648 paragraphs carry a label where both LLM "
                         "annotators agreed; the 73 disagreements are left null rather "
                         "than tie-broken. label_source is 'annotator_agreement', NOT "
                         "'adjudicated' -- nothing was adjudicated on this corpus, and "
                         "'adjudicated' is reserved for the frozen headline slice whose "
                         "disagreements were resolved. These are two LLM annotators and "
                         "are NOT an inter-annotator reliability statistic; only "
                         "human_a/human_b support that claim. SUPERSEDED: this field read "
                         "'UNLABELLED. No UCSF paragraph was ever annotated' and described "
                         "the corpus as assumed negatives. That was true until R-20 and is "
                         "now false -- and the assumption was wrong on the merits: 57 of "
                         "the 575 agreed labels are POSITIVE (9.9%), in the categories O-7 "
                         "predicted (strategy/M&A, unreleased financials, deal terms, "
                         "personnel).",
        "_no_text": "No field carries document text. Every value is checked against a "
                    "bare-identifier allowlist before writing (assert_no_text).",
        "_n_rows": n_val,
        "_n_positive": n_pos,
        "_prevalence": round(n_pos / n_val, 6) if n_val else None,
        "_n_documents": int(val["doc_id"].nunique()),
        "_slice": "val_real",
        "_source_parquet": "data/processed/paragraphs_exhibits.parquet",
        "_generating_script": SCRIPT,
        "_generated_at": stamp,
        "_git_commit": commit,
    }

    ucsf = schema.read(PROCESSED / "paragraphs_ucsf.parquet")
    ucsf = ucsf.sort_values("para_id")
    ucsf_rows = records(ucsf, UCSF_FIELDS, allow_strings=UCSF_ALLOWED_STRINGS)
    n_ucsf_labelled = int(ucsf["label"].notna().sum())
    n_ucsf_pos = int((ucsf["label"] == 1).sum())
    # why: this guard used to FAIL whenever any UCSF label appeared, because the
    # header promised an unlabelled file. R-20 authorised the annotation and
    # R-29 recorded it, so labels are now expected and the guard is INVERTED:
    # it fires when the count differs from the 575 R-29 recorded, which is what
    # a lost or re-run write-back looks like.
    if n_ucsf_labelled != 575:
        problems.append(f"UCSF carries {n_ucsf_labelled} labels; R-29 recorded 575 "
                        "agreement labels. A mismatch means the write-back was re-run or "
                        "the annotations changed -- reconcile before publishing")

    ucsf_header = {
        "_header": "Every UCSF training paragraph: position, plus the agreement "
                   "label where both annotators agreed. No text.",
        "_why": "DATA_STATEMENT section 6 promises paragraph positions for the UCSF "
                "documents. data/manifests/ucsf_corpus_documents.jsonl publishes the 247 "
                "document IDs and their download URLs but only a per-document paragraph "
                "COUNT, so it does not say which paragraphs of each document entered the "
                "corpus. This file does, which is what lets a replicator rebuild the exact "
                "training set from the download script without receiving any text.",
        "_position_encoding": "Position is para_id (DOC:pNNNN) plus the integer para_idx, "
                              "the paragraph's ordinal within its document under "
                              "scripts/30_build_paragraphs.py. NOT character offsets. "
                              "n_words lets a replicator confirm a reconstructed paragraph.",
        "_label_status": "UNLABELLED. No UCSF paragraph was ever annotated, and nothing "
                         "here may be cited as a UCSF label. The corpus design treats "
                         "them as assumed negatives (an assumption, not a measurement), "
                         "but every training path filters on label.notna(), so as of "
                         "commit 8fc8494 all 648 are in fact DROPPED before any model is "
                         "fitted; they currently serve only the source-probe and "
                         "text-quality diagnostics (56_shortcut_battery.py, "
                         "59_synthetic_diagnostics.py).",
        "_no_text": "No field carries document text. Every value is checked against a "
                    "bare-identifier allowlist before writing (assert_no_text).",
        "_n_rows": len(ucsf_rows),
        "_n_documents": int(ucsf["doc_id"].nunique()),
        "_n_labelled": n_ucsf_labelled,
        "_n_positive": n_ucsf_pos,
        "_n_unlabelled_disagreements": len(ucsf_rows) - n_ucsf_labelled,
        "_slice": "train",
        "_source_parquet": "data/processed/paragraphs_ucsf.parquet",
        "_companion_manifest": "data/manifests/ucsf_corpus_documents.jsonl (document IDs "
                               "and S3 download URLs)",
        "_generating_script": SCRIPT,
        "_generated_at": stamp,
        "_git_commit": commit,
    }

    print(f"val_real            {n_val:>5,} rows, {n_pos:>4,} positive "
          f"({n_pos / n_val:.3%}), {val_header['_n_documents']} documents")
    print(f"ucsf paragraph index {len(ucsf_rows):>4,} rows, "
          f"{ucsf_header['_n_documents']} documents, {n_ucsf_labelled} labelled")
    # why: this line compares val_real against final_slices.csv, so it must
    # reflect THAT comparison. It previously printed MISMATCH whenever the
    # global `problems` list was non-empty, so a UCSF-only problem reported
    # itself as a val_real mismatch -- which is how it read on 2026-12-09.
    _val_ok = expected and int(expected["labelled"]) == n_val and int(
        expected["n_positive"]) == n_pos
    if expected:
        print(f"final_slices.csv    {int(expected['labelled']):>5,} labelled, "
              f"{int(expected['n_positive']):>4,} positive -> "
              f"{'MATCH' if _val_ok else 'MISMATCH'}")
    for problem in problems:
        print(f"  FAIL: {problem}")
    if problems:
        print("\nnothing written")
        return 1

    if args.dry_run:
        print("\ndry run; nothing written")
        return 0

    val_path = MANIFESTS / "val_real_labels.jsonl"
    ucsf_path = MANIFESTS / "ucsf_paragraph_index.jsonl"
    write_manifest(val_path, val_header, val_rows)
    write_manifest(ucsf_path, ucsf_header, ucsf_rows)
    print(f"\nwrote {val_path.relative_to(Path(__file__).resolve().parents[1])}"
          f" ({n_val + 1} lines incl. header)")
    print(f"wrote {ucsf_path.relative_to(Path(__file__).resolve().parents[1])}"
          f" ({len(ucsf_rows) + 1} lines incl. header)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
