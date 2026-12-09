"""Canonical hashing of the frozen test slices.

Imported by `tests/test_freeze.py` and by `scripts/freeze_test_set.py`, so the
check and the writer can never disagree about what a slice's digest means.

The digest covers exactly what must not move: which paragraphs are in the
slice, and what their gold labels are. It deliberately does NOT cover the text
column, so that a later cleaning fix shows up as a text change in review rather
than as an unexplained freeze break -- and deliberately DOES cover labels, so
that relabelling a test paragraph after seeing a prediction is caught.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

from safedoc import config
from safedoc.schema import read

FREEZE_PATH = config.MANIFESTS / "test_freeze.json"


def _shard_paths() -> list[Path]:
    paths: list[Path] = []
    for directory in (config.PROCESSED, config.INTERIM, config.MANIFESTS):
        for pattern in ("*.parquet", "*.jsonl"):
            paths.extend(sorted(directory.glob(pattern)))
    return [p for p in paths if p != FREEZE_PATH]


def load_test_paragraphs() -> pd.DataFrame:
    """Every paragraph on disk whose slice starts with `test`."""
    frames = []
    for path in _shard_paths():
        try:
            df = read(path)
        except Exception:
            continue
        if "slice" not in df.columns:
            continue
        # Only true paragraph shards count. A derived extract such as a
        # review queue (data/interim/synthetic_disagreements.jsonl) carries
        # para_id, slice and text -- a human has to read the paragraph to
        # adjudicate it -- but no group_id, and schema.read backfills its
        # label column as all-null. Counted as a shard it reported 28
        # permanently unlabelled test paragraphs that do not exist, and the
        # freeze could never be taken.
        #
        # group_id is the right discriminator because schema.validate
        # requires it on every paragraph record and forbids it being null,
        # while no derived artifact carries it.
        if "group_id" not in df.columns or df["group_id"].isna().all():
            continue
        hit = df[df["slice"].fillna("").str.startswith("test")]
        if not hit.empty:
            frames.append(hit)
    if not frames:
        return pd.DataFrame(columns=["para_id", "slice", "label"])
    return pd.concat(frames, ignore_index=True)


def digest_slice(df: pd.DataFrame) -> str:
    """A stable digest of (para_id, gold label) pairs, order-independent."""
    rows = (
        df[["para_id", "label"]]
        .assign(label=lambda d: d["label"].astype("string").fillna("NA"))
        .sort_values("para_id")
        .itertuples(index=False, name=None)
    )
    payload = "\n".join(f"{pid}\t{lab}" for pid, lab in rows)
    return hashlib.sha256(payload.encode()).hexdigest()


def label_map(df: pd.DataFrame) -> dict[str, str]:
    """{para_id: label} for one slice, as strings so JSON round-trips exactly."""
    return {
        str(pid): ("NA" if pd.isna(lab) else str(int(lab)))
        for pid, lab in zip(df["para_id"], df["label"], strict=True)
    }


def current_digests() -> dict[str, dict]:
    """Digest every test slice present on disk, keyed by slice name."""
    df = load_test_paragraphs()
    if df.empty:
        return {}
    out: dict[str, dict] = {}
    for name, group in df.groupby("slice"):
        out[str(name)] = {
            "n": int(len(group)),
            "n_positive": int((group["label"] == 1).sum()),
            "n_unlabelled": int(group["label"].isna().sum()),
            "digest": digest_slice(group),
            "labels": label_map(group),
        }
    return out


def classify_drift(before: dict, after: dict) -> str:
    """Say *what kind* of change this is, not merely that one happened.

    A freeze guard that reports every change as possible tampering gets
    switched off. The common innocent case is re-segmentation: `para_id` is
    f"{doc_id}:p{para_idx:04d}", so re-splitting a document after an OCR
    cleaning pass renumbers every paragraph in it and shifts every id. That is
    a real change to the unit of analysis -- the labels now attach to different
    spans, so it SHOULD break the freeze -- but it is not the same event as
    someone editing a gold label after seeing a prediction, and the message
    must not imply that it is.
    """
    old, new = before.get("labels", {}), after.get("labels", {})
    if not old or not new:
        return (
            f"paragraphs {before['n']} -> {after['n']}, "
            f"positives {before['n_positive']} -> {after['n_positive']} "
            "(freeze predates per-paragraph recording; re-freeze to enable diagnosis)"
        )

    old_ids, new_ids = set(old), set(new)
    kept = old_ids & new_ids
    added, removed = new_ids - old_ids, old_ids - new_ids
    relabelled = sorted(i for i in kept if old[i] != new[i])

    overlap = len(kept) / len(old_ids) if old_ids else 0.0
    lines = []

    if overlap < 0.5 and abs(len(new_ids) - len(old_ids)) <= max(2, 0.1 * len(old_ids)):
        lines.append(
            f"LOOKS LIKE RE-SEGMENTATION: only {overlap:.0%} of para_ids survive but the "
            f"count barely moved ({len(old_ids)} -> {len(new_ids)}). para_id encodes "
            "paragraph position, so re-splitting a document renumbers all of it. "
            "If you re-segmented deliberately, re-verify that the labels still describe "
            "the new spans, then re-freeze with --reason."
        )
    if relabelled:
        shown = ", ".join(f"{i} {old[i]}->{new[i]}" for i in relabelled[:5])
        lines.append(
            f"RELABELLED: {len(relabelled)} gold label(s) changed on paragraphs that "
            f"kept their id — e.g. {shown}. This is the one the guideline forbids "
            "after a prediction has been seen. Explain it in the report or revert it."
        )
    if added and not relabelled and overlap >= 0.5:
        lines.append(f"ADDED: {len(added)} new test paragraph(s), e.g. {sorted(added)[:3]}")
    if removed and not relabelled and overlap >= 0.5:
        lines.append(f"REMOVED: {len(removed)} test paragraph(s), e.g. {sorted(removed)[:3]}")
    if not lines:
        lines.append(
            f"content changed: {len(added)} added, {len(removed)} removed, "
            f"{len(relabelled)} relabelled"
        )
    return "\n      ".join(lines)


def load_freeze() -> dict | None:
    if not FREEZE_PATH.exists():
        return None
    return json.loads(FREEZE_PATH.read_text())


def git_commit() -> str:
    """The current commit, with `-dirty` appended when the tree is modified.

    Returns:
        The 40-character SHA, suffixed `-dirty` if `git status --porcelain`
        is non-empty, or ``"unknown"`` if git cannot be reached.

    # why: the suffix is the point, and it is there because of a near-miss.
    # A provenance manifest recorded a commit that did not yet contain the
    # 259-line version of the script which produced the numbers in it -- the
    # SHA was accurate and the claim it implied was false, which is worse than
    # no provenance at all because it reads as verified. A bare `rev-parse
    # HEAD` cannot distinguish "these numbers came from this commit" from
    # "these numbers came from uncommitted edits on top of it". Two lines of
    # git fix that permanently.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config.ROOT, capture_output=True, text=True, check=True,
        )
        sha = out.stdout.strip()
    except Exception:
        return "unknown"
    return f"{sha}-dirty" if _is_dirty() else sha


def _is_dirty(paths: list[str] | None = None) -> bool:
    """Whether the tree, or just `paths`, has uncommitted changes.

    Args:
        paths: Repo-relative paths to limit the check to. None checks
            everything.

    Returns:
        True if `git status --porcelain` reports anything for that scope.
    """
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--"] + (paths or ["."]),
            cwd=config.ROOT, capture_output=True, text=True, check=True,
        )
        return bool(status.stdout.strip())
    except Exception:
        return False


def code_provenance(paths: list[str]) -> dict:
    """Commit plus whether the CODE THAT RAN was committed at the time.

    Args:
        paths: Repo-relative paths of the code whose state matters -- the
            script itself and the package it imports.

    Returns:
        ``{"git_commit", "code_paths", "code_dirty", "tree_dirty"}``.

    # why: `git_commit`'s whole-tree dirty flag is correct but, in this
    # project, almost always on: several sessions work in one checkout, so
    # somebody else's in-flight file makes every run look unreproducible even
    # when the code that produced the numbers is fully committed. A flag that
    # is always set carries no information.
    #
    # why: `code_dirty` is the flag that actually answers the question a
    # replicator asks -- "does the named commit contain the code that made
    # these numbers?" -- because it is scoped to that code. `tree_dirty` is
    # kept beside it so the broader caveat is not lost: other uncommitted
    # files could still have changed an input.
    """
    return {
        "git_commit": git_commit().removesuffix("-dirty"),
        "code_paths": list(paths),
        "code_dirty": _is_dirty(paths),
        "tree_dirty": _is_dirty(),
    }
