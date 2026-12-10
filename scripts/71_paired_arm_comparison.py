#!/usr/bin/env python
"""Is the arm we selected actually better than the one we did not?

Produces `results/tables/paired_arm_comparison.{csv,md}` and
`data/manifests/paired_arm_comparison.json` (provenance).

Reads `data/processed/paragraphs_exhibits.parquet` (labelled `val_real` and
the frozen `test_real_internal` slice), `data/processed/edgar_test.parquet`
and `data/processed/paragraphs_ucsf.parquet`. Run directly, after
`scripts/55_training_mix.py`.

WHY THIS EXISTS (DECISIONS.md R-44). `scripts/55_training_mix.py` reports
that at matched recall 0.90 the arm we did NOT select, `embed+mlp
[real-only]`, beats the selected `tfidf+lr [real-only]` on all three
deployment-relevant columns, and that on the register-controlled UCSF slice
their marginal intervals do not overlap. Marginal intervals are the wrong
instrument for a difference -- that is the error `ap_difference_paired`
exists to prevent -- so this script runs the paired test instead.

The reason it matters more than a post-hoc curiosity: the two arms are
statistically INDISTINGUISHABLE on the threshold-free criterion that chose
between them (AP 0.720 [0.636, 0.804] against 0.698 [0.600, 0.802], paired
difference -0.024 [-0.104, 0.052], not excluding zero). So if the unselected
arm is cleanly better where it would be deployed, this project's own thesis --
that within-corpus ranking does not track deployability -- has landed on its
own selection decision. That is the most self-implicating result available
here, which is exactly why it is tested properly rather than read off
marginals.

WHAT THIS SCRIPT DOES NOT DO, and must not. It does not re-select the arm.
The selection was pre-declared, threshold-free, and made before the UCSF
slice existed as a measurement; re-choosing now on a slice discovered
afterwards is the test-adjacent selection the protocol exists to prevent.
Whatever comes back is reported in the LIMITATIONS as a statement about the
CRITERION, never as a new headline, labelled exploratory, with an interval and
never an adjusted p-value -- the Holm family was fixed at five before
unblinding and nothing here may join it.

Decisions baked in:

* Every comparison is PAIRED: one frame carries both arms, the same resampled
  clusters are scored for both, and the statistic returns the difference
  directly. Two marginal bootstraps differenced would be a different and much
  weaker thing.
* Each slice keeps the cluster unit that slice requires -- the frozen test
  slice on its 242 real documents, UCSF on `doc_id`, and EDGAR on the
  two-stage company-then-section draw, for the reasons in
  `bootstrap.nested_cluster_bootstrap`.
* Both arms are scored at their own thresholds chosen to reach recall 0.90
  ON THE CALIBRATION HALF, never on the frozen test labels. Fitting the
  threshold on test labels -- which an earlier version of this script and of
  `55_training_mix.py` both did -- pins `recall_test` by construction and
  biases any test-side precision comparison optimistically. The cost is that
  test recall is only approximately matched; the achieved recall per arm is
  printed so the reader can see how close.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import numpy as np
import pandas as pd
from freeze_lib import code_provenance, git_commit  # noqa: E402

from safedoc import schema
from safedoc.config import MANIFESTS, PROCESSED, SEED
from safedoc.eval import bootstrap as bs
from safedoc.eval.report import save_table
from safedoc.eval.significance import paired_document_bootstrap_difference
from safedoc.models.embed_mlp import SeedAveragedMLP, class_weights, encode
from safedoc.models.splits import freeze_hash, group_holdout
from safedoc.models.tfidf_lr import build_model

TARGET_RECALL = 0.90
N_RESAMPLES = 10_000

ARM_A = "embed+mlp [real-only]"
ARM_B = "tfidf+lr [real-only]"


def matched_recall_threshold(scores, labels, target: float) -> float | None:
    """The highest threshold that still reaches `target` recall.

    Args:
        scores: Model scores for a labelled slice.
        labels: Binary labels, same order.
        target: Recall to hit.

    Returns:
        The threshold, or None when the slice has no positives.

    # why: DUPLICATED from `scripts/55_training_mix.py`, deliberately and
    # with a cost. `scripts/` is not an importable package, and the obvious
    # alternatives were both worse at the moment this was written: importing
    # by file path via importlib is fragile, and lifting the function into
    # `safedoc.eval.metrics` would have modified `src/safedoc` while a
    # two-hour run was live on it, breaking that run's provenance pin
    # (`code_provenance` is path-scoped and would have reported code_dirty).
    # why: so the two copies MUST agree. If either changes, the thresholds in
    # `false_alarm_matched_recall` and in this table stop describing the same
    # operating point and the comparison silently becomes meaningless.
    # Consolidate into `safedoc.eval.metrics` once no run is in flight.
    """
    pos = np.sort(np.asarray(scores)[np.asarray(labels) == 1])[::-1]
    if pos.size == 0:
        return None
    k = int(math.ceil(target * pos.size))
    return float(pos[min(k, pos.size) - 1])


def labelled_slice(df: pd.DataFrame, slice_name: str) -> pd.DataFrame:
    """Labelled paragraphs of one slice, straight from the shard.

    Args:
        df: The paragraph shard.
        slice_name: Value of the ``slice`` column to select.

    Returns:
        A copy with ``label`` cast to Int8.
    """
    block = df[(df["slice"] == slice_name) & df["label"].notna()].copy()
    block["label"] = block["label"].astype("Int8")
    return block


def fit_arms(real_train: pd.DataFrame, encoder: str = "minilm") -> dict:
    """Refit the two arms under comparison, deterministically.

    Args:
        real_train: The real-only training half.
        encoder: Key into `embed_mlp.ENCODERS`.

    Returns:
        ``{ARM_A: scorer, ARM_B: scorer}``, each a callable taking a frame and
        returning positive-class scores.

    # why: refitted here rather than loaded. Only the best arm is persisted by
    # `55_training_mix.py`, and both arms are cheap and deterministic at a
    # fixed seed -- logistic regression is convex, and the MLP heads run on
    # cached embeddings. Refitting reproduces exactly what 55 scored.
    """
    X = real_train["text"].astype(str).tolist()
    y = real_train["label"].astype(int).to_numpy()
    is_real = (real_train["source"] != "synthetic").to_numpy()
    weights = class_weights(y, real_mask=is_real)

    lex = build_model(seed=SEED).fit(X, y)
    mlp = SeedAveragedMLP(seed=SEED).fit(encode(X, encoder=encoder), y,
                                         sample_weight=weights)

    def score_lex(frame):
        """Positive-class score from the lexical arm."""
        return lex.predict_proba(frame["text"].astype(str).tolist())[:, 1]

    def score_mlp(frame):
        """Positive-class score from the frozen-embedding arm."""
        texts = frame["text"].astype(str).tolist()
        return mlp.predict_proba(encode(texts, encoder=encoder))[:, 1]

    return {ARM_A: score_mlp, ARM_B: score_lex}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default="minilm", choices=["minilm", "bge-small"])
    parser.add_argument("--target-recall", type=float, default=TARGET_RECALL)
    parser.add_argument("--real-train-fraction", type=float, default=0.5)
    args = parser.parse_args()

    exhibits = schema.read(PROCESSED / "paragraphs_exhibits.parquet")
    val = labelled_slice(exhibits, "val_real")
    test = labelled_slice(exhibits, "test_real_internal")
    if val.empty or test.empty:
        print("need labelled val_real and test_real_internal first", file=sys.stderr)
        return 1

    real_train, calib = group_holdout(
        val, test_size=1 - args.real_train_fraction, seed=SEED)
    scorers = fit_arms(real_train, encoder=args.encoder)

    y_test = test["label"].astype(int).to_numpy()
    y_calib = calib["label"].astype(int).to_numpy()
    print(f"frozen test slice: {len(test):,} paragraphs, "
          f"{test['doc_id'].nunique()} documents, digest {freeze_hash(test)[:12]}")

    # Each arm at its OWN matched-recall threshold, FITTED ON CALIBRATION.
    #
    # why: never on the frozen test labels. Fitting there would make
    # `recall_test` identical across arms by construction rather than
    # measured, and would bias the precision comparison optimistically,
    # because the rows whose labels chose the threshold are the rows then
    # scored at it. That is an oracle threshold and this project forbids the
    # protocol everywhere else -- RCPS exists so test labels never select an
    # operating point. An earlier version of this script did exactly that.
    # why: the cost is that test recall is only approximately matched between
    # the arms; the printed recall per arm shows how close, and any gap is
    # itself a measurement of how well each arm's calibration transfers.
    taus, test_scores = {}, {}
    for arm, scorer in scorers.items():
        s = scorer(test)
        test_scores[arm] = s
        taus[arm] = matched_recall_threshold(
            scorer(calib), y_calib, args.target_recall)
        pred = (s >= taus[arm]).astype(int)
        tp = int(((pred == 1) & (y_test == 1)).sum())
        fp = int(((pred == 1) & (y_test == 0)).sum())
        fn = int(((pred == 0) & (y_test == 1)).sum())
        print(f"  {arm:28s} tau={taus[arm]:.4f}  recall={tp/(tp+fn):.3f}  "
              f"precision={tp/(tp+fp):.3f}")

    rows = []

    # 1. Precision on the frozen test slice, paired on its real documents.
    tframe = test[["doc_id"]].copy()
    tframe["label"] = y_test
    for arm in (ARM_A, ARM_B):
        tframe[f"pred_{arm}"] = (test_scores[arm] >= taus[arm]).astype(int)

    def _precision_gap(d):
        """Precision(ARM_A) minus precision(ARM_B) on one document resample."""
        out = []
        for arm in (ARM_A, ARM_B):
            pred = d[f"pred_{arm}"].to_numpy()
            y = d["label"].to_numpy()
            tp = int(((pred == 1) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            if tp + fp == 0:
                return float("nan")
            out.append(tp / (tp + fp))
        return out[0] - out[1]

    res = paired_document_bootstrap_difference(
        tframe, _precision_gap, n_resamples=N_RESAMPLES)
    rows.append({"slice": "test_real_internal (precision)",
                 "n_rows": len(test), "cluster_unit": "doc_id",
                 "n_clusters": int(test["doc_id"].nunique()), **res})

    # 2 and 3. Flag rate on each all-negative slice, same pairing.
    def _flag_gap(d):
        """Flag rate(ARM_A) minus flag rate(ARM_B) on one resample."""
        return float(d[f"pred_{ARM_A}"].mean() - d[f"pred_{ARM_B}"].mean())

    ucsf_path = PROCESSED / "paragraphs_ucsf.parquet"
    if ucsf_path.exists():
        ucsf = schema.read(ucsf_path)
        mask = (ucsf["label"].eq(0).fillna(False).to_numpy(dtype=bool)
                & ucsf["label_source"].eq("annotator_agreement")
                .fillna(False).to_numpy(dtype=bool))
        neg = ucsf[mask].copy()
        if len(neg):
            nframe = neg[["doc_id"]].copy()
            for arm in (ARM_A, ARM_B):
                nframe[f"pred_{arm}"] = (
                    scorers[arm](neg) >= taus[arm]).astype(int)
            res = paired_document_bootstrap_difference(
                nframe, _flag_gap, n_resamples=N_RESAMPLES)
            rows.append({"slice": "UCSF agreement-negatives (flag rate)",
                         "n_rows": len(neg), "cluster_unit": "doc_id",
                         "n_clusters": int(neg["doc_id"].nunique()), **res})

    edgar_path = PROCESSED / "edgar_test.parquet"
    if edgar_path.exists():
        pub = schema.read(edgar_path)
        pframe = pub[["doc_id", "company_id"]].copy()
        for arm in (ARM_A, ARM_B):
            pframe[f"pred_{arm}"] = (scorers[arm](pub) >= taus[arm]).astype(int)
        # why: the two-stage draw, not `paired_document_bootstrap_difference`.
        # The pairing is already carried by both arms living in one frame, so
        # a nested resample of that frame IS the paired test -- and this slice
        # needs the company-then-section unit for the reasons recorded in
        # `nested_cluster_bootstrap`.
        nres = bs.nested_cluster_bootstrap(
            pframe, _flag_gap, outer_col="company_id", inner_col="doc_id",
            n_resamples=N_RESAMPLES)
        rows.append({"slice": "EDGAR public (flag rate)",
                     "n_rows": len(pub),
                     "cluster_unit": "company > section (two-stage)",
                     "n_clusters": int(pub["company_id"].nunique()),
                     "observed_difference": nres["point"],
                     "low": nres["low"], "high": nres["high"],
                     "excludes_zero": bool(nres["low"] > 0 or nres["high"] < 0),
                     "n_resamples": nres["n_valid"]})

    table = pd.DataFrame(rows)
    table.insert(1, "arm_a", ARM_A)
    table.insert(2, "arm_b", ARM_B)
    save_table(table, "paired_arm_comparison",
               caption=f"PAIRED difference between the unselected arm "
                       f"({ARM_A}) and the selected one ({ARM_B}), both at "
                       f"their own thresholds for recall "
                       f"{args.target_recall:.2f} ON THE CALIBRATION HALF -- "
                       f"never fitted on frozen test labels. Same resampled "
                       f"clusters score both arms; "
                       f"the statistic returns the difference directly, so "
                       f"these are NOT two marginal intervals differenced. "
                       f"A negative difference on a flag-rate row means the "
                       f"unselected arm raises FEWER false alarms. "
                       f"EXPLORATORY: this slice postdates the selection, the "
                       f"Holm family was fixed at five before unblinding, and "
                       f"no adjusted p-value is reported. The selection does "
                       f"NOT change on this evidence -- it was pre-declared "
                       f"and threshold-free, and re-choosing on a criterion "
                       f"discovered afterwards is the test-adjacent selection "
                       f"the protocol prevents.")
    pd.set_option("display.width", 200)
    print()
    print(table[["slice", "n_clusters", "observed_difference", "low", "high",
                 "excludes_zero"]].round(4).to_string(index=False))

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / "paired_arm_comparison.json").write_text(json.dumps({
        "run_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        **code_provenance(["scripts/71_paired_arm_comparison.py", "src/safedoc"]),
        "script": "scripts/71_paired_arm_comparison.py",
        "git_commit": git_commit(),
        "read_frozen_test_slice": True,
        "read_frozen_test_slice_reason": (
            "both arms' matched-recall thresholds are defined by recall on "
            "test_real_internal, and the precision comparison is computed on "
            "it; the question cannot be posed without those rows"),
        "test_slice": {"paragraphs": int(len(test)),
                       "documents": int(test["doc_id"].nunique()),
                       "freeze_hash": freeze_hash(test)},
        "arm_a": ARM_A, "arm_b": ARM_B,
        "target_recall_on_calibration": float(args.target_recall),
        "threshold_fitted_on": "calibration half; never frozen test labels",
        "thresholds": {k: float(v) for k, v in taus.items()},
        "n_resamples": N_RESAMPLES,
        "status": "EXPLORATORY; outside the pre-declared Holm family",
        "selection_unchanged": (
            "the published arm selection is NOT revised on this evidence; see "
            "the script docstring and DECISIONS.md R-44"),
    }, indent=2, default=str) + "\n")
    print(f"\nprovenance -> {MANIFESTS / 'paired_arm_comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
