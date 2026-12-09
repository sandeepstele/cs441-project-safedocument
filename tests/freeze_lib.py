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
        }
    return out


def load_freeze() -> dict | None:
    if not FREEZE_PATH.exists():
        return None
    return json.loads(FREEZE_PATH.read_text())


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config.ROOT, capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"
