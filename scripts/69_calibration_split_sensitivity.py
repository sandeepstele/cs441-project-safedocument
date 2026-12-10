#!/usr/bin/env python
"""How far do the threshold and the certification numbers move if the
val_real split had fallen differently?

Produces `results/tables/calibration_split_sensitivity.{csv,md}` and
`data/manifests/calibration_split_sensitivity.json` (provenance).

Reads `data/processed/paragraphs_exhibits.parquet` (labelled `val_real` and
the frozen `test_real_internal` slice), `data/processed/synthetic_train.parquet`
and, when present, `data/processed/edgar_train.parquet`. Run directly.

WHY THIS EXISTS. R-22 established that the RCPS threshold is fixed on a
calibration half that is atypically length-predictable: across re-splits of
`val_real` the calibration half's AUC(length -> label) runs from 0.577 to
0.989 with a median of 0.807, our SEED=441 half sits at 0.945 in the upper
tail, and calibration prevalence swings from 0.077 to 0.691 on nothing but the
split seed. E-6 then gave a second, independent route to the same failure. Both
findings say the operating point is partly a function of split luck. Neither
says HOW MUCH the reported numbers move as a result, and that is the question
a reader actually needs answered.

`scripts/67_calibration_length_sensitivity.py` (session cf) measures the
DIAGNOSTIC: how length-predictable each candidate calibration half is, with
the served model held fixed, never touching the test slice. This script
measures the REMEDIATION: it re-splits, re-fits, re-calibrates and re-scores
the frozen slice, and publishes the resulting spread of the threshold and of
the certification figures. The two are complementary and 67 should be read
first.

WHAT THIS SCRIPT MUST NEVER BE USED FOR, stated first because the temptation
is real and acting on it would be worse than the uncertainty it would hide.
It must not be used to choose a seed, a split, or a threshold. Picking the
calibration half whose numbers look best, against a frozen test slice, is
threshold shopping and is far more damaging than any sensitivity it would
conceal. SEED stays 441. The reported threshold stays as published. The only
thing this script changes is that the report states how far the number moves.
No output of this script is a candidate replacement for a published figure.

WHAT IS AND IS NOT SEPARABLE HERE, because the obvious reading of this table
is wrong. Two sources of variation are entangled for most arms:

* `synthetic-only` trains on a frame that does NOT depend on the split, so its
  variation is purely CALIBRATION-SET sampling. It is the clean row.
* `real-only`, `mixed` and `real+edgar` draw their training rows from the
  other half of the same `val_real` partition, so changing the split changes
  the training data AND the calibration data together. Their variation is both
  effects at once and cannot be decomposed with this design.

The tempting fix -- hold the model fitted at SEED=441 and only re-draw the
calibration half -- is INVALID and is deliberately not offered. Any other
split's calibration half overlaps SEED=441's training half, so the threshold
would be fitted on rows the model had already seen. That would understate the
spread while looking like a cleaner experiment.

Traceable to DECISIONS.md R-22 and E-6.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from freeze_lib import code_provenance, git_commit  # noqa: E402

import numpy as np
import pandas as pd

from safedoc import schema
from safedoc.config import MANIFESTS, PROCESSED, SEED
from safedoc.eval.metrics import fbeta, rcps_threshold
from safedoc.eval.report import save_table
from safedoc.models.splits import freeze_hash, group_holdout
from safedoc.models.tfidf_lr import build_model

# why: 600, matching `scripts/55_training_mix.py`'s RCPS_RESAMPLES exactly. The
# quantity being compared is the threshold this project actually publishes, so
# the estimator must be the same one; a cheaper setting here would measure the
# spread of a different estimator and the comparison to 0.338 would be void.
RCPS_RESAMPLES = 600

# why: seeds from 300, so the sweep overlaps the range session cf used in
# script 67 (300-500) and the two percentiles for SEED=441 are comparable.
# why: 60 rather than cf's 200, because this script RE-FITS and RE-CALIBRATES
# per seed where 67 only re-scores. Each seed costs one RCPS sweep per arm
# (up to 201 candidate thresholds, each with a 600-draw document bootstrap),
# so the cost is roughly two orders of magnitude above 67's per seed. 60 is
# enough to report quartiles and a range honestly; it is NOT enough to quote a
# precise tail percentile, and the output says so rather than implying
# otherwise.
SEED_SWEEP_START = 300
N_SPLITS = 60

# why: the project's declared target, from the proposal: recall >= 0.90 at
# precision >= 0.75. Both appear because the central claim is that no
# configuration reaches BOTH, and a split-sensitivity table that reported only
# recall could make the claim look fragile when precision is the binding
# constraint.
TARGET_RECALL = 0.90
TARGET_PRECISION = 0.75


def labelled_slice(df: pd.DataFrame, slice_name: str) -> pd.DataFrame:
    """Labelled paragraphs of one slice, straight from the shard.

    Args:
        df: The paragraph shard.
        slice_name: Value of the ``slice`` column to select.

    Returns:
        A copy with ``label`` cast to Int8. Labels are read rather than
        re-derived, for the reason given in `55_training_mix.py`: script 46 is
        the single place that decides a paragraph's gold label.
    """
    block = df[(df["slice"] == slice_name) & df["label"].notna()].copy()
    block["label"] = block["label"].astype("Int8")
    return block


def point_metrics(y: np.ndarray, score: np.ndarray, tau: float) -> dict:
    """Precision, recall and F2 at one threshold.

    Args:
        y: Binary labels.
        score: Model scores, same order.
        tau: Threshold; ``score >= tau`` is a positive prediction.

    Returns:
        ``{"precision", "recall", "f2"}``. Precision is 0.0 when nothing is
        flagged, which is the convention the rest of the project uses.
    """
    pred = (score >= tau).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {"precision": prec, "recall": rec, "f2": fbeta(prec, rec, beta=2.0)}


def spread(values: list[float]) -> dict:
    """Five-number summary of a sweep, plus its mean and sd.

    Args:
        values: One value per split seed.

    Returns:
        A dict of ``min``, ``p25``, ``median``, ``p75``, ``max``, ``mean``,
        ``sd``. Quartiles rather than a confidence interval: these are a
        sampling distribution over an analyst's arbitrary choice, not over the
        data, so an interval would invite reading them as uncertainty about the
        population.
    """
    a = np.asarray(values, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return {k: float("nan") for k in
                ("min", "p25", "median", "p75", "max", "mean", "sd")}
    return {"min": float(a.min()),
            "p25": float(np.percentile(a, 25)),
            "median": float(np.median(a)),
            "p75": float(np.percentile(a, 75)),
            "max": float(a.max()),
            "mean": float(a.mean()),
            "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0}


def build_arms(synth: pd.DataFrame, real_train: pd.DataFrame,
               edgar: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    """The training frames for one split, in the same order as script 55.

    Args:
        synth: Synthetic training rows.
        real_train: This split's real training half.
        edgar: Public EDGAR negatives, or None when the shard is absent.

    Returns:
        Arm name to training frame. `synthetic-only` is independent of the
        split; the others are not, which is why only it isolates the
        calibration effect.
    """
    arms = {
        "synthetic-only": synth,
        "real-only": real_train,
        "mixed": pd.concat([synth, real_train], ignore_index=True),
    }
    if edgar is not None:
        arms["real+edgar [exploratory]"] = pd.concat(
            [real_train, edgar], ignore_index=True)
    return arms


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--target-recall", type=float, default=TARGET_RECALL)
    parser.add_argument("--real-train-fraction", type=float, default=0.5)
    args = parser.parse_args()

    exhibits = schema.read(PROCESSED / "paragraphs_exhibits.parquet")
    synth = schema.read(PROCESSED / "synthetic_train.parquet")
    val = labelled_slice(exhibits, "val_real")
    test = labelled_slice(exhibits, "test_real_internal")
    if val.empty or test.empty:
        print("need labelled val_real and test_real_internal first", file=sys.stderr)
        return 1

    edgar_path = PROCESSED / "edgar_train.parquet"
    edgar = None
    if edgar_path.exists():
        edgar = schema.read(edgar_path)
        edgar = edgar[edgar["label"].notna()]

    y_test = test["label"].astype(int).to_numpy()
    test_texts = test["text"].astype(str).tolist()

    seeds = [SEED] + [SEED_SWEEP_START + i for i in range(args.n_splits)]
    print(f"sweeping {len(seeds)} splits (SEED={SEED} first, then "
          f"{SEED_SWEEP_START}..{SEED_SWEEP_START + args.n_splits - 1})")
    print(f"frozen test slice: {len(test):,} paragraphs, "
          f"digest {freeze_hash(test)[:12]}")

    # per arm -> list of one record per seed
    runs: dict[str, list[dict]] = {}
    for k, seed in enumerate(seeds):
        real_train, calib = group_holdout(
            val, test_size=1 - args.real_train_fraction, seed=seed)
        for arm, train_df in build_arms(synth, real_train, edgar).items():
            y = train_df["label"].astype(int).to_numpy()
            if len(np.unique(y)) < 2:
                continue
            model = build_model(seed=SEED).fit(
                train_df["text"].astype(str).tolist(), y)
            # why: the MODEL seed stays at SEED for every split. Only the
            # DATA split varies, because the quantity under study is split
            # luck in the calibration half, not estimator seed variance --
            # mixing both would make the spread uninterpretable.
            cal_scores = model.predict_proba(
                calib["text"].astype(str).tolist())[:, 1]
            tau = float(rcps_threshold(calib.assign(score=cal_scores),
                                       target_recall=args.target_recall,
                                       n_resamples=RCPS_RESAMPLES)["threshold"])
            s = model.predict_proba(test_texts)[:, 1]
            rec = point_metrics(y_test, s, tau)
            runs.setdefault(arm, []).append({
                "seed": seed, "threshold": tau,
                "calib_rows": int(len(calib)),
                "calib_prevalence": float(calib["label"].astype(int).mean()),
                **rec,
                "meets_recall": bool(rec["recall"] >= args.target_recall),
                "meets_both": bool(rec["recall"] >= args.target_recall
                                   and rec["precision"] >= TARGET_PRECISION),
            })
        print(f"  split {k + 1}/{len(seeds)} (seed {seed}) done", flush=True)

    rows = []
    for arm, recs in runs.items():
        published = next((r for r in recs if r["seed"] == SEED), None)
        sweep = [r for r in recs if r["seed"] != SEED]
        row = {"arm": arm, "n_splits": len(sweep),
               "training_depends_on_split": arm != "synthetic-only"}
        for field in ("threshold", "recall", "precision", "f2"):
            vals = [r[field] for r in sweep]
            st = spread(vals)
            row[f"{field}_published"] = (float(published[field])
                                         if published else float("nan"))
            for key in ("min", "median", "max", "sd"):
                row[f"{field}_{key}"] = st[key]
            # why: where the PUBLISHED split falls in the sweep. This is the
            # number that says whether SEED=441 was lucky, and it is reported
            # for every arm because R-22 established the luck on one arm only.
            row[f"{field}_published_percentile"] = (
                float((np.asarray(vals) <= published[field]).mean() * 100)
                if published and vals else float("nan"))
        row["splits_meeting_recall_target"] = float(
            np.mean([r["meets_recall"] for r in sweep])) if sweep else float("nan")
        row["splits_meeting_both_targets"] = float(
            np.mean([r["meets_both"] for r in sweep])) if sweep else float("nan")
        rows.append(row)

    table = pd.DataFrame(rows)
    save_table(table, "calibration_split_sensitivity",
               caption=f"Threshold and certification figures re-derived over "
                       f"{args.n_splits} re-splits of val_real, scored on the "
                       f"frozen test slice. The published SEED={SEED} value and "
                       f"its percentile in the sweep sit beside each spread. "
                       f"NOT a menu: no split here may replace the published "
                       f"one. `synthetic-only` is the only arm whose training "
                       f"frame is split-independent, so it alone isolates the "
                       f"calibration effect.")
    pd.set_option("display.width", 220)
    print()
    print(table[["arm", "threshold_published", "threshold_median",
                 "threshold_min", "threshold_max",
                 "threshold_published_percentile"]].round(3).to_string(index=False))
    print()
    print(table[["arm", "recall_published", "recall_median", "recall_sd",
                 "precision_published", "precision_median", "precision_sd",
                 "splits_meeting_recall_target",
                 "splits_meeting_both_targets"]].round(3).to_string(index=False))

    save_table(pd.DataFrame([r for recs in runs.values() for r in recs]),
               "calibration_split_sensitivity_runs",
               caption="Every split's threshold and test-slice metrics, one "
                       "row per arm per seed. Published rows carry "
                       f"seed={SEED}.")

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / "calibration_split_sensitivity.json").write_text(json.dumps({
        "run_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        **code_provenance(["scripts/69_calibration_split_sensitivity.py",
                           "src/safedoc"]),
        "script": "scripts/69_calibration_split_sensitivity.py",
        "git_commit": git_commit(),
        # why: CLAUDE.md requires any script touching the frozen rows to record
        # it, with no size threshold. This one scores them once per split per
        # arm, which is the whole point: a threshold's sensitivity is only
        # meaningful in terms of the metrics it produces where it is applied.
        "read_frozen_test_slice": True,
        "read_frozen_test_slice_reason": (
            "the certification figures whose spread this script reports are "
            "by definition computed on test_real_internal; a threshold spread "
            "without them would not answer R-22's question"),
        "test_slice": {"paragraphs": int(len(test)),
                       "documents": int(test["doc_id"].nunique()),
                       "freeze_hash": freeze_hash(test)},
        "published_seed": SEED,
        "sweep_seeds": [s for s in seeds if s != SEED],
        "n_splits": int(args.n_splits),
        "rcps_resamples": RCPS_RESAMPLES,
        "target_recall": float(args.target_recall),
        "target_precision": TARGET_PRECISION,
        "never_use_for": ("selecting a seed, split or threshold; SEED stays "
                          "441 and the published threshold stands"),
        "entanglement_note": ("only synthetic-only has a split-independent "
                              "training frame; for every other arm the "
                              "training and calibration effects cannot be "
                              "separated under this design"),
    }, indent=2, default=str) + "\n")
    print(f"\nprovenance -> {MANIFESTS / 'calibration_split_sensitivity.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
