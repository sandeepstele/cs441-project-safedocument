#!/usr/bin/env python
"""How much of the SERVED model's ranking is paragraph length, and how much
does that depend on which half of val_real the threshold was calibrated on?

Produces `results/tables/served_score_length.{csv,md}`,
`results/tables/calibration_length_sensitivity.{csv,md}` and
`data/manifests/calibration_length_sensitivity.json` (provenance).

Reads `models/tfidf_lr_real-only.joblib` (the served arm and its threshold)
and `data/processed/paragraphs_exhibits.parquet`. Run directly.

WHY THIS EXISTS. R-21 found that the within-document length-label relationship
is strong on the frozen test slice and absent on `val_real`, and noted that
RCPS thresholds are calibrated on `val_real` and applied to the test slice. On
its own that is only a threat to the certification claim IF the served model's
score is itself length-mediated. It is: removing length costs the score 0.17
AUC. Worse, the split the project actually calibrates on sits in the upper
tail of length-predictability across re-splits, while the test slice is lower.
The threshold is therefore fixed on an atypically length-predictable half and
applied where length predicts less well.

WHAT THIS SCRIPT IS NOT FOR. It must never be used to choose a seed or a
split. Picking a calibration half whose numbers look better, against a frozen
test slice, is threshold shopping and would be far more damaging than the
sensitivity it would hide. SEED stays where it is; what this script changes is
that the report states how far the number moves.

Decisions baked in:

* `val_real` ONLY; the frozen test slice is never read (CLAUDE.md). Test-side
  figures belong in the report as the already-published ones.
* The served model is scored on the CALIBRATION HALF it did not train on.
* Length is residualised out of the score with a LINEAR fit on log1p(words) --
  a deliberately crude control, reported as a floor on how much non-length
  ranking survives rather than as an estimate of it.

Traceable to DECISIONS.md R-21.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safedoc import schema  # noqa: E402
from safedoc.config import MANIFESTS, PROCESSED, ROOT, SEED  # noqa: E402
from safedoc.eval.report import save_table  # noqa: E402
from safedoc.models.splits import group_holdout  # noqa: E402

#: Path of the persisted served arm, written by `scripts/50_train_evaluate.py`.
SERVED_MODEL = ROOT / "models" / "tfidf_lr_real-only.joblib"

#: Share of labelled validation DOCUMENTS used to train the real-only arm.
# why: mirrors `--real-train-fraction` in `scripts/55_training_mix.py`; any
# other value scores a differently-composed half and is not comparable.
REAL_TRAIN_FRACTION = 0.5

#: Seeds swept to characterise how much the calibration half varies.
# why: 200 rather than the 80 this was first measured with. The exact
# PERCENTILE of SEED within the sweep is sensitive to the range -- two
# independent sweeps put it at the 84th and 91st -- so a wider sweep is used
# and the reported finding is that SEED sits in the UPPER TAIL against a test
# slice at 0.730, never the digit. Do not quote the percentile alone.
SEED_SWEEP = range(300, 500)

#: Minimum of each class before a RE-SPLIT enters the sweep.
# why: 8 rather than 5, because a split is only in the sweep to describe the
# DISTRIBUTION of length-predictability; a split resting on six positives adds
# a noisy tail that would widen the reported range without informing it.
MIN_PER_CLASS_SPLIT = 8

#: Minimum of each class before a WORD-COUNT BAND is reported.
# why: 5, looser than the split floor and matching
# `66_length_matched_support.py`, deliberately. The long bands hold 7 and 6
# negatives, and they carry the load-bearing CAVEAT to this whole script --
# within long paragraphs the score beats word count by a wide margin, so the
# served model is not MERELY a length detector. Suppressing those rows at a
# stricter floor would make the table read as more damning than the evidence
# supports, which is the opposite of the failure this script guards against.
# Their AUCs are noisy and the n is printed beside every one of them.
MIN_PER_CLASS_BAND = 5

#: Word-count bands for the within-band breakdown.
# why: boundaries at 40 and 91 are not arbitrary -- 91 is the synthetic
# corpus's maximum paragraph length (R-21) and 40 is near the length-only
# baseline's fitted threshold of 39 words, so the bands line up with the two
# figures the report already quotes.
BANDS: tuple[tuple[int, int], ...] = ((0, 40), (40, 91), (91, 250), (250, 10**9))


def _provenance() -> dict:
    """Commit, dirty flag and timestamp for the manifest.

    Returns:
        ``{"git_commit": str, "git_dirty": bool | None, "written_at": str}``.

    # why: duplicated from `scripts/65_label_homogeneity.py` for the reason
    # given there; `git_dirty` is recorded because a commit hash alone does
    # not reproduce a table written from a dirty tree.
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


def load_validation() -> pd.DataFrame:
    """Labelled `val_real` paragraphs with a word-count column.

    Returns:
        The frame, with ``w`` added.

    Raises:
        SystemExit: if no labelled validation paragraphs exist.
    """
    exhibits = schema.read(PROCESSED / "paragraphs_exhibits.parquet")
    val = exhibits[(exhibits["slice"] == "val_real") & exhibits["label"].notna()].copy()
    if val.empty:
        raise SystemExit("no labelled val_real paragraphs")
    val["w"] = val["text"].astype(str).str.split().str.len()
    return val


def residualise(score: np.ndarray, words: np.ndarray) -> np.ndarray:
    """Remove a linear trend in log length from a score.

    Args:
        score: Model scores.
        words: Word counts, same order.

    Returns:
        Residuals of ``score`` regressed on ``log1p(words)``.

    # why: log1p, not raw words. Word count here spans 12 to 59,399; a linear
    # fit in the raw variable is dominated by a handful of enormous paragraphs
    # and removes almost nothing. This is the same mis-specification found in
    # `eval/shortcuts.py`'s length probe, which under-measured the length
    # signal at AUC 0.610 where direct ranking gives 0.730.
    # why: a LINEAR fit in log length is crude on purpose. It cannot remove a
    # non-monotone length effect, so the surviving AUC is a FLOOR on the
    # non-length ranking, not an estimate of it. Reported as such.
    """
    lw = np.log1p(words)
    fit = np.poly1d(np.polyfit(lw, score, 1))
    return score - fit(lw)


def score_decomposition(calib: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    """How much of the served score's ranking is length, overall and per band.

    Args:
        calib: Calibration half carrying ``label`` and ``w``.
        score: Served-model scores aligned to ``calib``.

    Returns:
        One row per scope (``overall`` plus each band) with the score's AUC,
        word count's AUC, and the length-residualised score's AUC.
    """
    y = calib["label"].astype(int).to_numpy()
    w = calib["w"].to_numpy()
    rho, p = stats.spearmanr(score, w)
    rows = [{
        "scope": "overall", "n_paragraphs": len(calib), "n_positive": int(y.sum()),
        "prevalence": float(y.mean()),
        "spearman_score_vs_words": float(rho), "spearman_p": float(p),
        "auc_score": float(roc_auc_score(y, score)),
        "auc_word_count": float(roc_auc_score(y, w)),
        "auc_score_length_residualised": float(roc_auc_score(y, residualise(score, w))),
    }]
    for lo, hi in BANDS:
        m = (calib["w"] >= lo) & (calib["w"] < hi)
        yy = y[m.to_numpy()]
        label = f"{lo}-{hi if hi < 10**9 else 'inf'} words"
        row = {"scope": label, "n_paragraphs": int(m.sum()),
               "n_positive": int(yy.sum()),
               "prevalence": float(yy.mean()) if len(yy) else float("nan")}
        if yy.sum() < MIN_PER_CLASS_BAND or (len(yy) - yy.sum()) < MIN_PER_CLASS_BAND:
            # why: bands are reported even when unusable, because WHERE the
            # positives are absent is itself the finding -- almost none sit
            # below 40 words.
            rows.append({**row, "spearman_score_vs_words": float("nan"),
                         "spearman_p": float("nan"), "auc_score": float("nan"),
                         "auc_word_count": float("nan"),
                         "auc_score_length_residualised": float("nan")})
            continue
        rows.append({**row, "spearman_score_vs_words": float("nan"),
                     "spearman_p": float("nan"),
                     "auc_score": float(roc_auc_score(yy, score[m.to_numpy()])),
                     "auc_word_count": float(roc_auc_score(yy, calib.loc[m, "w"])),
                     "auc_score_length_residualised": float("nan")})
    return pd.DataFrame(rows)


def sweep_splits(val: pd.DataFrame) -> pd.DataFrame:
    """How length-predictable is the calibration half, across re-splits?

    Args:
        val: Labelled validation paragraphs with ``w``.

    Returns:
        One row per usable seed: realised size, prevalence and AUC(length).
    """
    rows = []
    for seed in SEED_SWEEP:
        _, calib = group_holdout(val, test_size=1 - REAL_TRAIN_FRACTION, seed=seed)
        y = calib["label"].astype(int).to_numpy()
        if y.sum() < MIN_PER_CLASS_SPLIT or (len(y) - y.sum()) < MIN_PER_CLASS_SPLIT:
            continue
        rows.append({"seed": seed, "n_paragraphs": len(calib),
                     "n_positive": int(y.sum()), "prevalence": float(y.mean()),
                     "auc_word_count": float(roc_auc_score(y, calib["w"].to_numpy()))})
    return pd.DataFrame(rows)


def main() -> int:
    """Write both tables and the provenance manifest. Returns exit code."""
    if not SERVED_MODEL.exists():
        print(f"served model not found at {SERVED_MODEL}; run "
              f"scripts/50_train_evaluate.py first", file=sys.stderr)
        return 1
    payload = joblib.load(SERVED_MODEL)
    model, threshold = payload["model"], payload["threshold"]
    print(f"served arm {payload['arm']}  threshold {threshold:.3f}  "
          f"commit {payload['git_commit'][:7]}")

    val = load_validation()
    _, calib = group_holdout(val, test_size=1 - REAL_TRAIN_FRACTION, seed=SEED)
    calib = calib.copy()
    score = model.predict_proba(calib["text"].astype(str).tolist())[:, 1]
    print(f"calibration half  {len(calib)} paragraphs, {int(calib['label'].sum())} "
          f"positive, {calib['group_id'].nunique()} groups")

    decomposition = score_decomposition(calib, score)
    save_table(
        decomposition, "served_score_length",
        caption=(
            f"How much of the served model's ranking is paragraph length? "
            f"{payload['arm']} at threshold {threshold:.3f}, scored on the "
            f"held-out calibration half of val_real. Residualising length out "
            f"of the score is a LINEAR fit on log word count, so the surviving "
            f"AUC is a floor on non-length ranking, not an estimate. Bands with "
            f"too few of a class are listed anyway, because where the positives "
            f"are absent is part of the finding."
        ),
    )
    print()
    print(decomposition.to_string(index=False))

    sweep = sweep_splits(val)
    a = sweep["auc_word_count"].to_numpy()
    here = sweep.loc[sweep["seed"] == SEED, "auc_word_count"]
    seed_auc = float(here.iloc[0]) if len(here) else float("nan")
    percentile = float((a < seed_auc).mean() * 100) if len(here) else float("nan")
    summary = pd.DataFrame([{
        "n_usable_splits": len(sweep),
        "auc_length_min": float(a.min()), "auc_length_p25": float(np.percentile(a, 25)),
        "auc_length_median": float(np.median(a)),
        "auc_length_p75": float(np.percentile(a, 75)), "auc_length_max": float(a.max()),
        "prevalence_min": float(sweep["prevalence"].min()),
        "prevalence_median": float(sweep["prevalence"].median()),
        "prevalence_max": float(sweep["prevalence"].max()),
        "project_seed": SEED, "project_seed_auc_length": seed_auc,
        "project_seed_percentile": percentile,
        "full_val_real_auc_length": float(
            roc_auc_score(val["label"].astype(int), val["w"])),
    }])
    save_table(
        summary, "calibration_length_sensitivity",
        caption=(
            f"How length-predictable is the half that fixes the threshold? "
            f"AUC(word count -> label) on the calibration half across "
            f"{len(sweep)} re-splits of val_real. The project calibrates at "
            f"SEED={SEED}, which lands in the UPPER TAIL; the published figure "
            f"for the frozen test slice is 0.730 (quoted, not recomputed here). "
            f"The percentile moves with the sweep range and must not be quoted "
            f"alone. This table must never be used to choose a seed."
        ),
    )
    print()
    print(summary.to_string(index=False))

    manifest = {
        **_provenance(),
        "inputs": ["models/tfidf_lr_real-only.joblib",
                   "data/processed/paragraphs_exhibits.parquet"],
        "parameters": {"seed": SEED, "real_train_fraction": REAL_TRAIN_FRACTION,
                       "seed_sweep": [SEED_SWEEP.start, SEED_SWEEP.stop],
                       "min_per_class_split": MIN_PER_CLASS_SPLIT,
                       "min_per_class_band": MIN_PER_CLASS_BAND,
                       "served_arm": payload["arm"], "threshold": float(threshold),
                       "served_model_commit": payload["git_commit"]},
        "slices": ["val_real"],
        "read_frozen_test_slice": False,
        "rows": int(len(decomposition) + len(summary)),
        "tables": ["served_score_length", "calibration_length_sensitivity"],
        "script": "scripts/67_calibration_length_sensitivity.py",
        "decision": "DECISIONS.md R-21",
    }
    out = MANIFESTS / "calibration_length_sensitivity.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nprovenance -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
