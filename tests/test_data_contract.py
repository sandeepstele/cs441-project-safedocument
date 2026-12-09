"""Invariants over whatever data is on disk right now.

These skip cleanly while `data/` is empty and acquire teeth the moment the
first shard lands. The point is that a leak or a contract break is caught by
`pytest` within minutes of being created, not on Dec 12 while the report is
being written.

The one that matters most is `test_no_group_straddles_two_slices`. If a
`group_id` appears in both train and a test slice, the headline number is
invalid and no amount of later analysis repairs it.
"""

from __future__ import annotations

import pandas as pd
import re

import pytest

from safedoc import config
from safedoc.schema import read, validate

SHARD_GLOBS = ("*.parquet", "*.jsonl")


def _candidate_files() -> list:
    paths = []
    for directory in (config.PROCESSED, config.INTERIM, config.MANIFESTS):
        for pattern in SHARD_GLOBS:
            paths.extend(sorted(directory.glob(pattern)))
    return paths


def _peek_columns(path) -> set[str]:
    """Column names without paying to coerce the whole file."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return set(pq.read_schema(path).names)
    import json

    with path.open() as fh:
        first = fh.readline()
    return set(json.loads(first)) if first.strip() else set()


def _paragraph_shards() -> list:
    """Files that carry paragraph records.

    Two other artifacts live alongside these and must not be swept in.

    A document-level manifest (doc_id, s3_url, sha256 — the download list) has
    no `para_id` at all, so the column discriminates it.

    An annotation file (`data/interim/labels_*.jsonl`) is harder: it DOES
    carry `para_id`, because that is what it joins on, but it holds only
    para_id, label, category and reason. Judged as a paragraph shard it fails
    twice over — null `doc_id`, and every one of its para_ids looks like a
    duplicate of the shard it annotates. Both failures are artifacts of the
    classification, not of the data, and a harness that cries wolf stops being
    read.

    A third class appeared with the judge pass: a REVIEW QUEUE such as
    `synthetic_disagreements.jsonl` carries para_id AND text, because a human
    has to read the paragraph to adjudicate it, but it is a derived extract.
    Its para_ids duplicate the shard it came from and it has no `group_id`.

    So the discriminator is `group_id`: `schema.validate` requires it on every
    paragraph record and forbids it being null, while no derived artifact
    carries it. That is a property of the contract rather than a list of
    filenames, so it keeps holding as new artifacts appear.
    """
    shards = []
    for p in _candidate_files():
        columns = _peek_columns(p)
        if {"para_id", "text", "group_id"} <= set(columns):
            shards.append(p)
    return shards


def _document_manifests() -> list:
    return [
        p
        for p in _candidate_files()
        if "para_id" not in (cols := _peek_columns(p)) and "doc_id" in cols
    ]


def _load_all() -> pd.DataFrame:
    paths = _paragraph_shards()
    if not paths:
        pytest.skip("no paragraph shards on disk yet — this suite arms itself when data lands")
    frames = []
    for p in paths:
        frames.append(read(p).assign(_shard=p.name))
    return pd.concat(frames, ignore_index=True)


# --- every shard independently honours the contract ----------------------------


def test_every_shard_validates():
    paths = _paragraph_shards()
    if not paths:
        pytest.skip("no paragraph shards on disk yet")
    failures = []
    for p in paths:
        try:
            validate(read(p))
        except Exception as exc:
            failures.append(f"{p.name}: {type(exc).__name__}: {exc}")
    assert not failures, "shards violate the paragraph contract:\n" + "\n".join(failures)


def test_para_ids_are_unique_across_all_shards():
    df = _load_all()
    dupes = df.loc[df["para_id"].notna() & df["para_id"].duplicated(keep=False)]
    assert dupes.empty, (
        f"{len(dupes)} row(s) share a para_id across shards, e.g.\n"
        f"{dupes[['para_id', '_shard']].head(10).to_string(index=False)}"
    )


# --- leakage: the invariant the headline result depends on ---------------------


def test_no_group_straddles_two_slices():
    """A company or document family may not appear in train and in a test slice.

    schema.py calls group_id "the single key that must never straddle a
    train/test boundary". This is that check, mechanised.
    """
    df = _load_all()
    labelled = df.dropna(subset=["group_id", "slice"])

    # `unsampled` is a parking slice, not a modelling slice: it holds
    # paragraphs from test documents that the labelling budget never reached.
    # Nothing is ever fitted on it and nothing is ever scored on it, so a
    # document appearing in both it and the test slice is not leakage -- it is
    # the same document, part labelled and part not. Including it here would
    # fail the check for a condition that cannot cause leakage, and a harness
    # that cries wolf stops being read.
    labelled = labelled[labelled["slice"] != "unsampled"]

    per_group = labelled.groupby("group_id")["slice"].nunique()
    straddling = per_group[per_group > 1]
    if straddling.empty:
        return
    detail = (
        labelled[labelled["group_id"].isin(straddling.index)]
        .groupby(["group_id", "slice"])
        .size()
        .to_string()
    )
    raise AssertionError(
        f"{len(straddling)} group_id(s) span more than one slice — this is leakage "
        f"and it invalidates the headline result:\n{detail}"
    )


def _dup_key(text: str) -> str:
    """Casefold and collapse non-word runs, so punctuation cannot hide a copy.

    Args:
        text: Raw paragraph text.

    Returns:
        A comparison key.
    """
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def test_no_duplicate_text_across_train_and_test():
    """Near-duplicate boilerplate across the split inflates every metric.

    # why: NORMALISED comparison, strengthened 2026-12-09 from exact equality.
    # Exact matching passed a slice that still held 7 copies of the
    # "Item 7. Management's Discussion and Analysis..." filing heading, each
    # differing from its training twin only in case, a hyphen or a curly
    # apostrophe. The contamination those cause is identical; only the bytes
    # differ. The EDGAR fetcher's dedup was raised to the same rule in the
    # same change, so producer and contract still agree -- at the stricter
    # level, which is the one worth agreeing on.
    #
    # why: this matters most for the false-alarm slice. Its entire purpose is
    # to be a clean negative control, so a flag rate measured partly on text
    # the model trained on is the one number here that cannot afford even a
    # small leak.
    """
    df = _load_all()
    df = df.dropna(subset=["text", "slice"])
    if df.empty:
        pytest.skip("no text on disk yet")
    train_text = {_dup_key(t) for t in df.loc[df["slice"] == "train", "text"]}
    if not train_text:
        pytest.skip("no training text yet")
    test = df[df["slice"].str.startswith("test")]
    overlap = test[test["text"].map(lambda t: _dup_key(t) in train_text)]
    assert overlap.empty, (
        f"{len(overlap)} test paragraph(s) duplicate training text, e.g.\n"
        f"{overlap[['para_id', 'slice']].head(5).to_string(index=False)}"
    )


# --- test slices must be fully, legally labelled -------------------------------


def _freeze_declared() -> bool:
    """The freeze is the declaration that labelling is finished.

    Before it, a part-labelled test slice is work in progress and reporting it
    as a failure every run would train everyone to ignore this suite. After it,
    the same state is a real defect.
    """
    return (config.MANIFESTS / "test_freeze.json").exists()


def test_test_slices_are_fully_labelled():
    df = _load_all()
    test = df[df["slice"].fillna("").str.startswith("test")]
    if test.empty:
        pytest.skip("no test slice on disk yet")
    unlabelled = test[test["label"].isna()]
    if not _freeze_declared():
        pytest.skip(
            f"labelling in progress: {len(test) - len(unlabelled)}/{len(test)} "
            "test paragraphs labelled (arms at freeze)"
        )
    assert unlabelled.empty, (
        f"{len(unlabelled)} test paragraph(s) carry no label; a test slice is scored "
        "once and must be complete before that run"
    )


def test_real_internal_test_labels_are_adjudicated():
    """The guideline makes the adjudicated column gold for the headline slice."""
    df = _load_all()
    slice_ = df[df["slice"] == "test_real_internal"]
    if slice_.empty:
        pytest.skip("real-internal test slice not built yet")
    sources = set(slice_["label_source"].dropna())
    assert sources <= {"adjudicated"}, (
        "the headline slice carries non-adjudicated label sources "
        f"{sorted(sources - {'adjudicated'})}; §4 of the guideline makes the "
        "adjudicated column gold"
    )


def test_no_test_paragraph_is_labelled_by_rule():
    """A keyword rule is a diagnostic baseline, never a label source."""
    df = _load_all()
    test = df[df["slice"].fillna("").str.startswith("test")]
    if test.empty:
        pytest.skip("no test slice yet")
    assert "rule" not in set(test["label_source"].dropna()), (
        "a test paragraph is labelled by the keyword rule — that is circular"
    )


# --- sanity on sizes, so an undersized test slice is loud ----------------------


def test_real_internal_slice_has_enough_positives_for_the_claimed_interval():
    """~140 positives buy recall to +/-5 points; fewer must be a conscious choice."""
    df = _load_all()
    slice_ = df[df["slice"] == "test_real_internal"]
    if slice_.empty:
        pytest.skip("real-internal test slice not built yet")
    if not _freeze_declared():
        pytest.skip("labelling in progress; positive count arms at freeze")
    positives = int((slice_["label"] == 1).sum())
    assert positives >= 100, (
        f"only {positives} confidential paragraphs in the headline slice. "
        "Below ~100 the recall interval is wider than +/-6 points and the "
        "headline claim gets very soft. Raise it, or state the interval plainly."
    )


def test_slices_and_sources_are_from_the_declared_vocabularies():
    df = _load_all()
    assert set(df["slice"].dropna()) <= set(config.SLICES)
    assert set(df["source"].dropna()) <= set(config.SOURCES)


# --- document manifests are a different artifact with their own rules ----------


def test_document_manifests_have_unique_document_ids():
    """The download list must not fetch the same document twice."""
    paths = _document_manifests()
    if not paths:
        pytest.skip("no document manifests on disk yet")

    rows = []
    for p in paths:
        if p.suffix == ".parquet":
            rows.append(pd.read_parquet(p).assign(_manifest=p.name))
        else:
            rows.append(pd.read_json(p, lines=True).assign(_manifest=p.name))
    df = pd.concat(rows, ignore_index=True)
    dupes = df[df.duplicated("doc_id", keep=False)]
    assert dupes.empty, (
        f"{dupes['doc_id'].nunique()} doc_id(s) listed more than once:\n"
        f"{dupes[['doc_id', '_manifest']].head(10).to_string(index=False)}"
    )


def test_document_manifests_record_a_checksum_and_a_retrievable_url():
    """IDs + a download script is the publication plan; both halves must work."""
    paths = _document_manifests()
    if not paths:
        pytest.skip("no document manifests on disk yet")
    problems = []
    for p in paths:
        df = pd.read_json(p, lines=True) if p.suffix != ".parquet" else pd.read_parquet(p)
        for col in ("sha256",):
            if col not in df.columns:
                problems.append(f"{p.name}: no {col} column — downloads are unverifiable")
            elif df[col].isna().any():
                problems.append(f"{p.name}: {int(df[col].isna().sum())} row(s) missing {col}")
        url_cols = [c for c in df.columns if c.endswith("url")]
        if not url_cols:
            problems.append(f"{p.name}: no *_url column — the document cannot be re-fetched")
    assert not problems, "document manifests are not reproducible:\n" + "\n".join(problems)


# --- the threshold needs a real validation slice, and it must exist pre-labelling

def test_a_real_validation_slice_exists_once_real_test_paragraphs_do():
    """The plan fixes the threshold on *real* validation paragraphs.

    If every real internal document is assigned to `test_real_internal`, there
    is nothing real left to calibrate on and the threshold has to come from
    synthetic or training text — which the plan says explicitly does not
    transfer. The split must happen *before* labelling: carving a validation
    set out of documents already labelled as test is not a repair.
    """
    df = _load_all()
    real_test = df[df["slice"] == "test_real_internal"]
    if real_test.empty:
        pytest.skip("no real internal test slice yet")
    val = df[df["slice"] == "val_real"]
    assert not val.empty, (
        f"{len(real_test)} paragraphs across {real_test['doc_id'].nunique()} documents "
        "are assigned to test_real_internal and `val_real` is empty. The threshold "
        "must be frozen on real validation paragraphs; split documents into "
        "val_real and test_real_internal BEFORE labelling, not after."
    )


def test_validation_and_test_documents_do_not_overlap():
    df = _load_all()
    val = set(df.loc[df["slice"] == "val_real", "doc_id"].dropna())
    test = set(df.loc[df["slice"].fillna("").str.startswith("test"), "doc_id"].dropna())
    overlap = val & test
    assert not overlap, (
        f"{len(overlap)} document(s) appear in both val_real and a test slice, "
        f"e.g. {sorted(overlap)[:3]} — the threshold would be fitted on test data"
    )
