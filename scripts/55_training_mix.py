"""The central experiment: what does the training mix buy on real documents?

Three training arms, one real test slice:

    synthetic-only   the corpus we generated
    real-only        hand-labelled real paragraphs
    mixed            both, with the real paragraphs up-weighted

The question is not which arm wins on synthetic data -- we already know the
synthetic slice is separable by the generator's writing style alone, so every
model scores near-perfectly there and the number means little. The question is
how much of that survives contact with real documents.

A provisional run put average precision at 1.000 on synthetic and 0.224 on
real for the lexical model, with a keyword rule beating both trained models on
real text. If that holds, the synthetic-to-real gap is the result of this
project, and this script is what measures it.

Every arm is scored at a threshold fixed on real validation paragraphs by
RCPS, and every headline number carries a document-level bootstrap interval.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from safedoc import schema
from safedoc.config import PROCESSED, SEED
from safedoc.eval import bootstrap as bs
from safedoc.eval.bootstrap import N_RESAMPLES
from safedoc.eval.metrics import (
    by_category,
    fbeta,
    category_intervals,
    evaluate_slice,
    rcps_threshold,
    results_table,
)
from safedoc.eval.report import save_table
from safedoc.eval.significance import (
    document_randomization_test,
    holm_correction,
    intraclass_correlation,
    mcnemar,
    minimum_detectable_difference,
)
from safedoc.models.embed_mlp import SeedAveragedMLP, class_weights, encode
from safedoc.models.keyword import (
    FIXED_THRESHOLD,
    FIXED_THRESHOLD_MODELS,
    AllNegative,
    AllPositive,
    KeywordRule,
)
from safedoc.models.splits import assert_disjoint, freeze_hash
from safedoc.models.tfidf_lr import build_model


def labelled_slice(df: pd.DataFrame, slice_name: str) -> pd.DataFrame:
    """Return the labelled paragraphs of a slice, straight from the shard.

    Labels are read from the paragraph shard rather than re-derived from the
    raw annotation files. `scripts/46_apply_labels.py` is the single place
    that decides what a paragraph's gold label is, applying human
    adjudication over agreement over tie-break; re-deriving here would
    silently ignore the tie-break rulings and quietly evaluate on the subset
    two models happened to agree on, which is the biased-easy subset this
    design went out of its way to avoid.
    """
    block = df[(df["slice"] == slice_name) & df["label"].notna()].copy()
    block["label"] = block["label"].astype("Int8")
    return block


# why: RCPS runs ONE document bootstrap per candidate threshold it scans, up to
# 201 of them, so its cost is multiplicative where the headline intervals'
# is not. 600 draws keeps a six-arm calibration sweep to minutes. The
# consequence is stated in the report rather than hidden: the lower bound that
# selects the threshold carries Monte Carlo noise of roughly +/-0.01, which is
# small against the reported recall interval of +/-0.05 but is not nothing,
# and it is why the threshold is described as approximate.
RCPS_RESAMPLES = 600


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default="minilm", choices=["minilm", "bge-small"])
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--real-train-fraction", type=float, default=0.5,
                        help="share of labelled validation documents used for "
                             "training in the real-only and mixed arms")
    args = parser.parse_args()

    synth = schema.read(PROCESSED / "synthetic_train.parquet")
    exhibits = schema.read(PROCESSED / "paragraphs_exhibits.parquet")

    val = labelled_slice(exhibits, "val_real")
    test = labelled_slice(exhibits, "test_real_internal")

    if val.empty or test.empty:
        print("need labelled val_real and test_real_internal paragraphs first",
              file=sys.stderr)
        return 1

    # Split the labelled real validation paragraphs by GROUP: half become
    # training material for the real-only and mixed arms, half stay as the
    # calibration set that fixes every arm's threshold.
    from safedoc.models.splits import group_holdout

    real_train, calib = group_holdout(val, test_size=1 - args.real_train_fraction,
                                      seed=SEED)
    assert_disjoint(synth, real_train, calib, test,
                    names=("synthetic", "real_train", "calibration", "test"))

    print(f"synthetic train   {len(synth):,}")
    print(f"real train        {len(real_train):,} ({(real_train.label == 1).sum()} positive)")
    print(f"calibration       {len(calib):,} ({(calib.label == 1).sum()} positive)")
    print(f"TEST (real)       {len(test):,} ({(test.label == 1).sum()} positive, "
          f"{test.doc_id.nunique()} documents, prevalence {(test.label == 1).mean():.1%})")
    print(f"test freeze hash  {freeze_hash(test)[:16]}")
    n_tiebreak = int((test["label_source"] == "adjudicated").sum())
    print(f"  labels: {n_tiebreak:,} adjudicated (agreement or tie-break); "
          f"human audit of the tie-break sample still pending")

    arms = {
        "synthetic-only": synth,
        "real-only": real_train,
        "mixed": pd.concat([synth, real_train], ignore_index=True),
    }

    metrics, scored_frames, thresholds = [], {}, {}

    # Baselines, trained on nothing in particular, reported once.
    for name, model in (("all-positive", AllPositive()), ("all-negative", AllNegative()),
                        ("keyword-rule", KeywordRule())):
        model.fit(test["text"].astype(str).tolist())
        s = model.predict_proba(test["text"].astype(str).tolist())[:, 1]
        tau = FIXED_THRESHOLD if name in FIXED_THRESHOLD_MODELS else 0.0001
        metrics.append(evaluate_slice(test["label"].astype(int).to_numpy(), s,
                       threshold=tau, slice_name="test_real_internal",
                       model=name, doc_ids=test["doc_id"].to_numpy()))
        scored_frames[name] = test.assign(score=s, pred=(s >= tau).astype(int))
        thresholds[name] = tau

    for arm, train_df in arms.items():
        X = train_df["text"].astype(str).tolist()
        y = train_df["label"].astype(int).to_numpy()
        if len(np.unique(y)) < 2:
            print(f"  skipping {arm}: only one class present")
            continue

        is_real = (train_df["source"] != "synthetic").to_numpy()
        weights = class_weights(y, real_mask=is_real)

        for family, fitted, scorer in (
            ("tfidf+lr", build_model(seed=SEED).fit(X, y), None),
            ("embed+mlp",
             SeedAveragedMLP(seed=SEED).fit(encode(X, encoder=args.encoder), y,
                                            sample_weight=weights),
             args.encoder),
        ):
            name = f"{family} [{arm}]"

            def score(frame, fitted=fitted, scorer=scorer):
                texts = frame["text"].astype(str).tolist()
                if scorer:
                    return fitted.predict_proba(encode(texts, encoder=scorer))[:, 1]
                return fitted.predict_proba(texts)[:, 1]

            tau = rcps_threshold(calib.assign(score=score(calib)),
                                 target_recall=args.target_recall,
                                 n_resamples=RCPS_RESAMPLES)["threshold"]
            s = score(test)
            thresholds[name] = tau
            metrics.append(evaluate_slice(test["label"].astype(int).to_numpy(), s,
                           threshold=tau, slice_name="test_real_internal",
                           model=name, doc_ids=test["doc_id"].to_numpy()))
            scored_frames[name] = test.assign(score=s, pred=(s >= tau).astype(int))

    table = results_table(metrics)
    save_table(table, "training_mix_results",
               caption="Three training arms on the real internal test slice, "
                       "at thresholds fixed on real validation paragraphs")
    print()
    print(table[["model", "n_paragraphs", "n_positive", "prevalence", "threshold",
                 "precision", "recall", "f2", "average_precision"]].round(3).to_string(index=False))

    # Intervals on the headline metric.
    rows = []
    for name, frame in scored_frames.items():
        tau = thresholds[name]
        r = bs.document_bootstrap(frame, bs.make_recall(tau), n_resamples=N_RESAMPLES)
        p = bs.document_bootstrap(frame, bs.make_precision(tau), n_resamples=N_RESAMPLES)
        ap = bs.document_bootstrap(frame, bs.make_average_precision(), n_resamples=N_RESAMPLES)
        rows.append({"model": name,
                     "recall": f"{r['point']:.3f} [{r['low']:.3f}, {r['high']:.3f}]",
                     "precision": f"{p['point']:.3f} [{p['low']:.3f}, {p['high']:.3f}]",
                     "average_precision": f"{ap['point']:.3f} [{ap['low']:.3f}, {ap['high']:.3f}]"})
    intervals = pd.DataFrame(rows)
    save_table(intervals, "training_mix_intervals",
               caption="Document-level bootstrap intervals, real internal test slice")
    print()
    print(intervals.to_string(index=False))

    # Per-category recall for the best arm. This is the U-4 replacement
    # experiment: descriptive, deliberately NOT Holm-corrected, with raw
    # counts beside every rate so a reader can see how thin a cell is.
    # why: `personnel` has 7 positives in the whole slice, so its rate moves
    # by 0.14 per paragraph and must not be read as a per-category ranking.
    trained = [m for m in metrics if "[" in m.model]
    best = max(trained or metrics, key=lambda m: m.average_precision).model
    print(f"\nPER-CATEGORY, best arm by average precision: {best}")
    cats = by_category(scored_frames[best], threshold=thresholds[best], model=best)
    save_table(cats, "per_category_results",
               caption=f"Per-category counts and rates on the frozen test slice, "
                       f"{best}. Descriptive; not Holm-corrected.")
    print(cats.to_string(index=False))

    cat_ci = category_intervals(scored_frames[best], threshold=thresholds[best],
                                model=best, n_resamples=N_RESAMPLES)
    save_table(cat_ci, "per_category_intervals",
               caption=f"Per-category recall with document-level bootstrap "
                       f"intervals, {best}")
    print()
    print(cat_ci.to_string(index=False))

    # Per-source precision for the best arm. This answers a specific
    # challenge: FTC Microsoft documents have markedly worse text layers --
    # the per-document usability gate rejected 88 of 124 of them against 14 of
    # 220 for DOJ 2020 -- and a bad text layer could manufacture false
    # positives. Precision is the metric that misses target, so if poor OCR
    # drives it, that shows up as a per-source precision gap.
    src_rows = []
    frame = scored_frames[best]
    for source, part in frame.groupby("source", observed=True):
        y = part["label"].astype(int).to_numpy()
        pred = part["pred"].to_numpy()
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        src_rows.append({
            "source": source, "n_paragraphs": len(part), "n_positive": int(y.sum()),
            "prevalence": float(y.mean()),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
            "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        })
    by_source = pd.DataFrame(src_rows)
    # why: raw precision is NOT comparable across these three rows, because
    # prevalence differs by a factor of seven (0.063 to 0.463) and precision
    # moves mechanically with it. The comparable quantity is precision divided
    # by the source's own all-positive floor, which IS its prevalence. Without
    # this column the FTC row reads as a text-quality failure when it is
    # mostly a base-rate effect.
    by_source["precision_lift_over_floor"] = (
        by_source["precision"] / by_source["prevalence"])
    save_table(by_source, "per_source_results",
               caption=f"Precision and recall by source case, {best}. Prevalence "
                       f"sits beside precision because the two move together.")
    print(f"\nPER-SOURCE, {best}")
    print(by_source.to_string(index=False))

    # The pre-declared significance tests (F-4). These had never been run:
    # the functions were implemented and unit-tested, and no script called
    # them, so R-9 argued from non-overlapping intervals instead. Interval
    # overlap and a hypothesis test are different claims, and the report
    # names Holm and approximate randomization, so they are produced here.
    #
    # why: the FAMILY STAYS AT FIVE even though only three comparisons are
    # runnable. `fusion_vs_best_single` and `bge_small_vs_minilm` were cut
    # (U-3, U-4) after the family was declared but before the test set was
    # unblinded. Shrinking the family to three after unblinding would make
    # Holm less conservative on exactly the comparisons that remain, which is
    # the standard way to buy significance for free. The two cut comparisons
    # enter as p = 1.0 -- not run, therefore not rejected -- so the surviving
    # three are held to the stricter threshold that was promised.
    comparisons = {
        "embedding_vs_tfidf": ("embed+mlp [real-only]", "tfidf+lr [real-only]"),
        "mixed_vs_synthetic_only_training": ("tfidf+lr [mixed]",
                                             "tfidf+lr [synthetic-only]"),
        "tfidf_vs_keyword_rule": ("tfidf+lr [real-only]", "keyword-rule"),
    }
    CUT = {"fusion_vs_best_single": "fusion arm cut (U-4)",
           "bge_small_vs_minilm": "encoder swap cut (U-3)"}

    def f2_of(pred, labels):
        """F2 from hard predictions. Argument order is the randomization
        test's own: predictions first, labels second."""
        pred = np.asarray(pred).astype(int)
        labels = np.asarray(labels).astype(int)
        tp = int(((pred == 1) & (labels == 1)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        fn = int(((pred == 0) & (labels == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        return fbeta(prec, rec, beta=2.0)

    sig_rows, p_values = [], {}
    for label, (a, b) in comparisons.items():
        if a not in scored_frames or b not in scored_frames:
            p_values[label] = 1.0
            sig_rows.append({"comparison": label, "note": "an arm was not trained"})
            continue
        paired = test[["doc_id"]].copy()
        paired["label"] = test["label"].astype(int).to_numpy()
        paired["pred_a"] = scored_frames[a]["pred"].to_numpy()
        paired["pred_b"] = scored_frames[b]["pred"].to_numpy()
        rand = document_randomization_test(paired, metric_fn=f2_of)
        mc = mcnemar(paired["label"].to_numpy(), paired["pred_a"].to_numpy(),
                     paired["pred_b"].to_numpy())
        p_values[label] = float(rand["p_value"])
        sig_rows.append({
            "comparison": label, "model_a": a, "model_b": b,
            "f2_a": f2_of(paired["pred_a"], paired["label"]),
            "f2_b": f2_of(paired["pred_b"], paired["label"]),
            "f2_difference": rand["observed_difference"],
            "p_randomization": rand["p_value"],
            "n_permutations": rand["n_permutations"],
            "p_mcnemar_mid": mc.get("p_value_mid"),
            "n_discordant": mc.get("n_discordant"),
        })
    for label, why in CUT.items():
        p_values[label] = 1.0
        sig_rows.append({"comparison": label, "note": f"NOT RUN: {why}; "
                                                      "enters the family at p = 1.0"})

    save_table(pd.DataFrame(sig_rows), "significance_tests",
               caption="Pre-declared comparisons on F2 at the frozen threshold, "
                       "real internal slice. Primary test: document-level "
                       "approximate randomization. McNemar mid-p secondary.")
    holm = holm_correction(p_values)
    save_table(holm, "holm_correction",
               caption="Holm step-down over the five pre-declared comparisons. "
                       "Two were cut before unblinding and enter at p = 1.0, "
                       "which keeps the family size as declared.")
    print("\nPRE-DECLARED COMPARISONS (F2, document randomization)")
    print(pd.DataFrame(sig_rows).to_string(index=False))
    print()
    print(holm.to_string(index=False))

    # What this test set can show at all.
    outcome = scored_frames[best].assign(
        correct=lambda d: (d["pred"] == d["label"].astype(int)).astype(int))
    rho = intraclass_correlation(outcome, outcome_col="correct")
    n_pos = int((test["label"] == 1).sum())
    mcs = n_pos / max(test.loc[test["label"] == 1, "doc_id"].nunique(), 1)
    power = minimum_detectable_difference(n_pos, mean_cluster_size=mcs, icc=rho)
    save_table(pd.DataFrame([power]), "detectable_difference",
               caption="What the real internal slice can and cannot show")
    print("\nWHAT THIS SLICE CAN SHOW")
    for k, v in power.items():
        print(f"  {k}: {round(v, 4) if isinstance(v, float) else v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
