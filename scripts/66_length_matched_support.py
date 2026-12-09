#!/usr/bin/env python
"""Can the synthetic-only arm's collapse be explained by paragraph LENGTH?

Produces `results/tables/length_matched_support.{csv,md}` and
`data/manifests/length_matched_support.json` (provenance). Answers one
question: is the synthetic-only arm's average-precision collapse on real
paragraphs caused by the generator's narrow length range, or by register and
vocabulary?

Reads `data/processed/synthetic_train.parquet` and
`data/processed/paragraphs_exhibits.parquet`. Run directly; nothing imports it.

THE ANSWER IS THAT THE TEST CANNOT BE COMPUTED, AND THAT IS THE RESULT. This
script exists so that stays on the record. `synthetic_train` spans [12, 91]
words; inside that window the real calibration half holds 170 of 283
paragraphs and 4 positives, while 27 of 32 positives sit above 91 words. There
are not enough real positives inside the synthetic corpus's own length support
to measure a length-matched comparison at all. A future session that reaches
for this experiment should read the table rather than rerun the reasoning.

Decisions baked in, which a reader would otherwise have to reconstruct:

* `val_real` ONLY. The frozen test slice is never read (CLAUDE.md), and the
  published test figures are quoted in the report rather than recomputed here.
* Both arms are scored on the CALIBRATION HALF of `val_real`, not on all of
  it. The real-only arm trains on the other half, so scoring it on the full
  slice would report its training data back as a result.
* The reported quantity is the GAP between arms within a length window, not
  either arm's absolute average precision. AP's chance level is the positive
  rate, and restricting by length changes the positive rate by a factor of
  28 here, so absolute APs across windows are not comparable and their
  difference would be meaningless. `lift` (AP / prevalence) is reported for
  the same reason.
* tfidf+lr only. The embedding arms carry a separate, larger length effect
  through the encoder's context window, which is measured by the truncation
  ablation in `55_training_mix.py` and not here.

Traceable to DECISIONS.md R-21.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safedoc import schema  # noqa: E402
from safedoc.config import MANIFESTS, PROCESSED, SEED  # noqa: E402
from safedoc.eval.report import save_table  # noqa: E402
from safedoc.models.splits import group_holdout  # noqa: E402
from safedoc.models.tfidf_lr import build_model  # noqa: E402

#: Minimum of each class before a window's comparison is reported at all.
# why: 5 is not a power calculation -- it is the point below which
# `average_precision_score` stops describing a ranking and starts describing
# which of three paragraphs happened to sort first. The length-matched window
# has 4 positives, so it falls below this deliberately chosen floor and is
# reported as UNDEFINED rather than as a number with a wide interval. A number
# here would be quoted; "undefined" cannot be.
MIN_PER_CLASS = 5

#: Share of labelled validation DOCUMENTS used to train the real-only arm.
# why: 0.5 mirrors `--real-train-fraction` in `scripts/55_training_mix.py`.
# Any other value scores a differently-composed calibration half and is not
# comparable with the training-mix tables.
REAL_TRAIN_FRACTION = 0.5

#: Document-level bootstrap resamples for the gap interval.
# why: documents, not paragraphs, because 85-89% of documents carry a single
# label throughout (R-21) -- a paragraph bootstrap would treat 283 correlated
# rows as 283 independent ones and report an interval several times too narrow.
# 600 draws is what the project uses elsewhere for a minutes-not-hours run.
N_BOOTSTRAP = 600


def _provenance() -> dict:
    """Commit, dirty flag and timestamp for the manifest.

    Returns:
        ``{"git_commit": str, "git_dirty": bool | None, "written_at": str}``.
        Commit is ``"unknown"`` and the flag ``None`` when git is unavailable,
        so provenance never fails the run.

    # why: duplicated from `scripts/65_label_homogeneity.py` rather than
    # imported, for the reason given there -- the equivalent helpers are
    # private to their modules and resolve paths relative to their own depth.
    # why: `git_dirty` is recorded because a commit hash alone is misleading
    # when the tree had uncommitted changes; the named commit would not
    # reproduce the table.
    """
    import subprocess

    root = Path(__file__).resolve().parents[1]
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                    capture_output=True, text=True,
                                    check=True).stdout.strip())
    except Exception:
        rev, dirty = "unknown", None
    return {"git_commit": rev, "git_dirty": dirty,
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def word_counts(texts: pd.Series) -> pd.Series:
    """Whitespace word count per row.

    Args:
        texts: Column of paragraph text.

    Returns:
        Integer word counts, index preserved.

    # why: whitespace splitting, not the model tokeniser. This script compares
    # against the GENERATOR's unit, which is words in a prompt instruction, so
    # a wordpiece count would not line up with the band it is testing. 13's
    # truncation work measures the same effect in wordpieces, which is the
    # right unit for that question and the wrong one for this.
    """
    return texts.astype(str).str.split().str.len()


def gap_interval(y: np.ndarray, docs: np.ndarray, better: np.ndarray,
                 worse: np.ndarray, *, seed: int = SEED) -> tuple[float, float, int]:
    """Document-level bootstrap interval for the AP gap between two arms.

    Args:
        y: Binary labels.
        docs: Document id per row, the resampling unit.
        better: Scores of the arm expected to lead (real-only).
        worse: Scores of the other arm (synthetic-only).
        seed: Resampling seed.

    Returns:
        ``(low, high, n_usable_draws)`` at 95%, percentile method.

    # why: draws that land a single-class resample are SKIPPED rather than
    # scored as 0 or 1. At 11% prevalence over 41 documents this happens, and
    # either substitute would drag the interval toward a value no resample
    # actually produced. The count of usable draws is returned so the table
    # can show how many were discarded instead of hiding it.
    """
    uniq = np.unique(docs)
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(N_BOOTSTRAP):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.flatnonzero(docs == d) for d in pick])
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        boots.append(average_precision_score(yy, better[idx])
                     - average_precision_score(yy, worse[idx]))
    if not boots:
        return float("nan"), float("nan"), 0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi), len(boots)


def evaluate_window(calib: pd.DataFrame, mask: pd.Series, window: str,
                    scores: dict[str, np.ndarray]) -> dict:
    """Score both arms inside one length window.

    Args:
        calib: The calibration half, carrying ``label``, ``doc_id`` and ``w``.
        mask: Boolean row selector for the window.
        window: Human-readable window label for the table.
        scores: Arm name -> scores aligned to ``calib``'s row order.

    Returns:
        One table row. ``status`` is ``"undefined"`` when either class falls
        below `MIN_PER_CLASS`, in which case every metric is NaN.
    """
    sub = calib[mask]
    sel = mask.to_numpy()
    y = sub["label"].astype(int).to_numpy()
    row = {"window": window, "n_paragraphs": len(sub), "n_positive": int(y.sum()),
           "n_documents": int(sub["doc_id"].nunique()),
           "prevalence": float(y.mean()) if len(y) else float("nan")}
    if y.sum() < MIN_PER_CLASS or (len(y) - y.sum()) < MIN_PER_CLASS:
        # why: the central result of this script lands here, not in the
        # numbers. Returning NaN with an explicit status is what keeps
        # "we could not measure this" from being read as "this was zero".
        return {**row, "status": "undefined (too few of one class)",
                "ap_synthetic_only": float("nan"), "ap_real_only": float("nan"),
                "lift_synthetic_only": float("nan"), "lift_real_only": float("nan"),
                "ap_gap": float("nan"), "gap_ci_low": float("nan"),
                "gap_ci_high": float("nan"), "bootstrap_draws": 0}
    ap = {k: float(average_precision_score(y, v[sel])) for k, v in scores.items()}
    lo, hi, draws = gap_interval(y, sub["doc_id"].to_numpy(),
                                 scores["real-only"][sel], scores["synthetic-only"][sel])
    return {**row, "status": "measured",
            "ap_synthetic_only": ap["synthetic-only"], "ap_real_only": ap["real-only"],
            "lift_synthetic_only": ap["synthetic-only"] / row["prevalence"],
            "lift_real_only": ap["real-only"] / row["prevalence"],
            "ap_gap": ap["real-only"] - ap["synthetic-only"],
            "gap_ci_low": lo, "gap_ci_high": hi, "bootstrap_draws": draws}


def main() -> int:
    """Fit both arms, score the length windows, write the table. Returns exit code."""
    synth = schema.read(PROCESSED / "synthetic_train.parquet")
    exhibits = schema.read(PROCESSED / "paragraphs_exhibits.parquet")
    val = exhibits[(exhibits["slice"] == "val_real") & exhibits["label"].notna()].copy()
    if val.empty:
        print("no labelled val_real paragraphs", file=sys.stderr)
        return 1

    sw = word_counts(synth["text"])
    lo_w, hi_w = int(sw.min()), int(sw.max())

    real_train, calib = group_holdout(val, test_size=1 - REAL_TRAIN_FRACTION, seed=SEED)
    assert not set(real_train["group_id"]) & set(calib["group_id"]), \
        "group_holdout returned overlapping groups"
    calib = calib.copy()
    calib["w"] = word_counts(calib["text"])

    print(f"synthetic_train   {len(synth):,} paragraphs, length support "
          f"[{lo_w}, {hi_w}] words")
    print(f"real_train        {len(real_train):,} paragraphs, "
          f"prevalence {real_train['label'].mean():.3f}")
    print(f"calibration half  {len(calib):,} paragraphs, "
          f"prevalence {calib['label'].mean():.3f}, "
          f"{calib['group_id'].nunique()} groups   <- both arms scored here")

    scores: dict[str, np.ndarray] = {}
    for arm, frame in (("synthetic-only", synth), ("real-only", real_train)):
        model = build_model()
        model.fit(frame["text"].astype(str).tolist(),
                  frame["label"].astype(int).to_numpy())
        scores[arm] = model.predict_proba(calib["text"].astype(str).tolist())[:, 1]

    windows = [
        (pd.Series(True, index=calib.index), "all calibration paragraphs"),
        ((calib["w"] >= lo_w) & (calib["w"] <= hi_w),
         f"inside synthetic support [{lo_w}, {hi_w}] words"),
        (calib["w"] > hi_w, f"above synthetic support (>{hi_w} words)"),
    ]
    table = pd.DataFrame([evaluate_window(calib, m, name, scores) for m, name in windows])

    save_table(
        table, "length_matched_support",
        caption=(
            f"Can length explain the synthetic-only collapse? Both tfidf+lr arms "
            f"scored on the held-out calibration half of val_real "
            f"({len(calib)} paragraphs, {calib['group_id'].nunique()} documents). "
            f"The length-matched row is UNDEFINED: inside the synthetic corpus's "
            f"own support there are too few real positives to compare against. "
            f"Gap is real-only minus synthetic-only; intervals are 95% "
            f"document-level bootstrap. Absolute APs are not comparable across "
            f"rows because prevalence differs, so read the gap and the lift."
        ),
    )
    print()
    print(table.to_string(index=False))

    manifest = {
        **_provenance(),
        "inputs": ["data/processed/synthetic_train.parquet",
                   "data/processed/paragraphs_exhibits.parquet"],
        "parameters": {"seed": SEED, "real_train_fraction": REAL_TRAIN_FRACTION,
                       "n_bootstrap": N_BOOTSTRAP, "min_per_class": MIN_PER_CLASS,
                       "synthetic_length_support": [lo_w, hi_w],
                       "model": "tfidf+lr"},
        "slices": ["val_real"],
        "read_frozen_test_slice": False,
        "rows": len(table),
        "calibration_paragraphs": int(len(calib)),
        "calibration_documents": int(calib["group_id"].nunique()),
        "script": "scripts/66_length_matched_support.py",
        "decision": "DECISIONS.md R-21",
    }
    out = MANIFESTS / "length_matched_support.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nprovenance -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
