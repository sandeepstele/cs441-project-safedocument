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
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from freeze_lib import code_provenance, git_commit  # noqa: E402

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from safedoc import schema
from safedoc.config import MANIFESTS, PROCESSED, SEED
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
    paired_document_bootstrap_difference,
    holm_correction,
    intraclass_correlation,
    mcnemar,
    minimum_detectable_difference,
)
from safedoc.models.embed_mlp import SeedAveragedMLP, class_weights, encode
from safedoc.models.keyword import (
    ANY_MARKER_THRESHOLD,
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

    # why: a fourth arm, added once SEC EDGAR finally unblocked. It is the
    # original design: real PUBLIC negatives, the role UCSF was standing in
    # for and never filled (O-7). It is the direct test of the project's one
    # failing target -- every arm misses precision 0.75, and genuine public
    # business prose is the negative class the models have never seen.
    #
    # why: adding an arm does NOT disturb the other three. Each arm is fitted
    # independently and calibrated on the same held-out `calib` frame, so the
    # frozen three-arm comparison is bit-identical with or without this. What
    # it cannot join is the PRE-DECLARED FAMILY: it arrived after the test set
    # was unblinded, so its comparisons are descriptive only, exactly like the
    # length baseline.
    edgar_train_path = PROCESSED / "edgar_train.parquet"
    edgar_train = None
    if edgar_train_path.exists():
        edgar_train = schema.read(edgar_train_path)
        edgar_train = edgar_train[edgar_train["label"].notna()]
        arms["real+edgar [exploratory]"] = pd.concat(
            [real_train, edgar_train], ignore_index=True)
        print(f"edgar train        {len(edgar_train):,} public negatives "
              f"({edgar_train['group_id'].nunique()} companies)")

    metrics, scored_frames, thresholds = [], {}, {}
    fitted_models: dict = {}

    # Baselines, trained on nothing in particular, reported once.
    for name, model in (("all-positive", AllPositive()), ("all-negative", AllNegative()),
                        ("keyword-rule", KeywordRule())):
        model.fit(test["text"].astype(str).tolist())
        s = model.predict_proba(test["text"].astype(str).tolist())[:, 1]
        # why: the keyword rule is scored at its declared hand-set operating
        # point (any marker present), not at an RCPS-calibrated one. See
        # ANY_MARKER_THRESHOLD in models/keyword.py for why calibrating it
        # would collapse it into AllPositive.
        tau = FIXED_THRESHOLD if name in FIXED_THRESHOLD_MODELS else ANY_MARKER_THRESHOLD
        metrics.append(evaluate_slice(test["label"].astype(int).to_numpy(), s,
                       threshold=tau, slice_name="test_real_internal",
                       model=name, doc_ids=test["doc_id"].to_numpy()))
        scored_frames[name] = test.assign(score=s, pred=(s >= tau).astype(int))
        thresholds[name] = tau

    # why: a LENGTH-ONLY baseline, added 2026-12-09 after an audit found that
    # ranking paragraphs by word count alone reaches AP 0.532 on this slice --
    # above the keyword rule's 0.439. A trained model has to beat length, not
    # just beat the trivial floors, or the result is partly a measurement of
    # how this corpus was segmented.
    #
    # why: the honest reading of why length carries signal here is a
    # segmentation artifact, and it is disclosed rather than fixed. `segment.py`
    # splits on blank lines only, so the longest "paragraph" in the frozen
    # slice runs to about 25,900 words; a long block has more chances to
    # contain something confidential. Re-segmenting would invalidate every
    # label and the frozen digest, so it is a limitation, not a to-do.
    #
    # why: calibrated by RCPS like the trained arms, not hand-set. Word count
    # has a real score range over the whole slice, so threshold selection is
    # meaningful for it -- unlike the keyword rule.
    def _length_score(frame):
        """Word count as a score. Monotone, so AP is rank-based on length."""
        return frame["text"].astype(str).str.split().str.len().to_numpy(dtype=float)

    length_tau = rcps_threshold(
        calib.assign(score=_length_score(calib)),
        target_recall=args.target_recall, n_resamples=RCPS_RESAMPLES)["threshold"]
    s_len = _length_score(test)
    thresholds["length-only"] = length_tau
    metrics.append(evaluate_slice(test["label"].astype(int).to_numpy(), s_len,
                   threshold=length_tau, slice_name="test_real_internal",
                   model="length-only", doc_ids=test["doc_id"].to_numpy()))
    scored_frames["length-only"] = test.assign(
        score=s_len, pred=(s_len >= length_tau).astype(int))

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
            fitted_models[name] = fitted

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

    # The false-alarm slice: how often does each arm fire on ordinary public
    # business prose?
    #
    # why: this is the measurement the project has never had. Every negative
    # in the headline comes from the same exhibit documents as the positives,
    # so nothing until now said how often the system fires on text that is
    # simply public. 3,585 paragraphs of real 2025-26 SEC filings at a TRUE
    # PREVALENCE OF ZERO answer it with no label decisions and no
    # adjudication: every flag is a false alarm by construction.
    #
    # why: scored at the SAME frozen thresholds as the headline. A threshold
    # re-fitted per slice would measure nothing -- the question is what the
    # deployed operating point does on new text.
    #
    # why: reported as a FLAG RATE, never as precision. At zero prevalence
    # precision is undefined (no true positives are possible) and recall has
    # no denominator. This table is never pooled with a labelled slice.
    edgar_test_path = PROCESSED / "edgar_test.parquet"
    if edgar_test_path.exists():
        pub = schema.read(edgar_test_path)
        fa_rows = []
        for name in sorted(scored_frames):
            tau = thresholds[name]
            texts = pub["text"].astype(str).tolist()
            if name == "length-only":
                sc = _length_score(pub)
            elif name in fitted_models:
                fm = fitted_models[name]
                sc = (fm.predict_proba(encode(texts, encoder=args.encoder))[:, 1]
                      if "embed" in name else fm.predict_proba(texts)[:, 1])
            else:
                base = {"all-positive": AllPositive(), "all-negative": AllNegative(),
                        "keyword-rule": KeywordRule()}.get(name)
                if base is None:
                    continue
                sc = base.fit(texts).predict_proba(texts)[:, 1]
            flagged = int((sc >= tau).sum())
            frame = pub.assign(score=sc, pred=(sc >= tau).astype(int))
            ci = bs.document_bootstrap(
                frame, lambda d: float((d["pred"] == 1).mean()),
                n_resamples=N_RESAMPLES)
            fa_rows.append({
                "model": name, "threshold": float(tau),
                "n_paragraphs": len(pub), "n_documents": pub["doc_id"].nunique(),
                "n_flagged": flagged,
                "flag_rate": flagged / len(pub),
                "flag_rate_ci": f"[{ci['low']:.3f}, {ci['high']:.3f}]"})
        fa = pd.DataFrame(fa_rows)
        save_table(fa, "false_alarm_public",
                   caption=f"Flag rate on {len(pub):,} SEC EDGAR filing "
                           f"paragraphs from {pub['group_id'].nunique()} "
                           f"companies, TRUE PREVALENCE ZERO, at the same "
                           f"frozen thresholds as the headline. Every flag is "
                           f"a false alarm. Precision and recall are undefined "
                           f"here and deliberately absent; never pool this "
                           f"slice with a labelled one.")
        print(f"\nFALSE ALARM RATE on public filings ({len(pub):,} paragraphs, "
              f"prevalence 0)")
        print(fa.to_string(index=False))

    # Leakage sensitivity: does residual production-ID text carry the result?
    #
    # why: an audit withdrew the claim that "the label leak is closed", and it
    # was right to. The evidence previously cited was the marker ablation,
    # which masks author-typed WORDS ("confidential", "do not forward") and
    # never touched production IDs -- so it was never evidence about the Bates
    # leak at all. Measured directly: 52 of the 1,100 frozen test paragraphs
    # still match a production-ID pattern, and their prevalence is 0.692
    # against 0.324 for the rest. The cleaning closed most of that leak (it
    # was 88.9% vs 15.3% before), not all of it.
    #
    # why: the honest test is not whether residue exists -- it does -- but
    # whether the headline depends on it. This re-scores every arm on the
    # 1,048 paragraphs with no production-ID residue, at the SAME thresholds.
    # If the numbers hold there, the result does not rest on the leak.
    id_pattern = r"[A-Z]{2,}(?:-[A-Z]{2,})*-?\s?\d[\d\s]{4,}\d"
    has_id = test["text"].astype(str).str.contains(id_pattern, regex=True)
    clean_rows = []
    for name, frame in scored_frames.items():
        sub = frame[~has_id.to_numpy()]
        y = sub["label"].astype(int).to_numpy()
        pred = sub["pred"].to_numpy()
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rec = tp / (tp + fn) if (tp + fn) else float("nan")
        ap = (float(average_precision_score(y, sub["score"].to_numpy()))
              if len(np.unique(y)) > 1 else float("nan"))
        clean_rows.append({"model": name, "n_paragraphs": len(sub),
                           "n_positive": int(y.sum()),
                           "prevalence": float(y.mean()),
                           "precision": prec, "recall": rec,
                           "average_precision": ap})
    clean_table = pd.DataFrame(clean_rows).sort_values("model")
    save_table(clean_table, "leakage_sensitivity",
               caption=f"Every arm re-scored on the {int((~has_id).sum())} frozen "
                       f"test paragraphs with NO production-ID residue, at "
                       f"unchanged thresholds. {int(has_id.sum())} paragraphs "
                       f"excluded; their prevalence is "
                       f"{float(test.loc[has_id.to_numpy(), 'label'].mean()):.3f} "
                       f"against {float(test.loc[~has_id.to_numpy(), 'label'].mean()):.3f}.")
    print(f"\nLEAKAGE SENSITIVITY ({int((~has_id).sum())} paragraphs, "
          f"{int(has_id.sum())} with ID residue excluded)")
    print(clean_table.to_string(index=False))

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
    # why: NOT in the Holm family. The length baseline was added after the
    # test set was unblinded, so adding it to the five pre-declared
    # comparisons would be exactly the post-hoc family expansion that the
    # family-size discipline exists to prevent. It is reported as a descriptive
    # paired AP interval with no significance claim attached.
    EXPLORATORY = {"tfidf_vs_length_only": ("tfidf+lr [real-only]", "length-only")}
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

    # Threshold-free comparisons on average precision, paired by document.
    #
    # why: this exists because the F2 comparisons above are NOT threshold-free,
    # and the keyword-rule one is the worst affected: its operating point is
    # hand-set (ANY_MARKER_THRESHOLD) while every trained arm's is RCPS-
    # calibrated, so part of that +0.49 F2 gap is calibration rather than
    # model. Average precision reads the whole ranking and never sees a
    # threshold, so an AP difference cannot be an artifact of either choice.
    #
    # why: PAIRED, resampling documents once and scoring both models on the
    # same draw. The marginal AP intervals in training_mix_intervals overlap
    # heavily, which says nothing about the difference -- two overlapping
    # marginal intervals are routinely consistent with a difference that
    # excludes zero. Until now every AP claim in the report rested on reading
    # those marginals, in both directions, which is the error this function
    # was written for and never called to prevent.
    ap_rows = []
    for label, (a, b) in {**comparisons, **EXPLORATORY}.items():
        if a not in scored_frames or b not in scored_frames:
            continue
        paired = test[["doc_id"]].copy()
        paired["label"] = test["label"].astype(int).to_numpy()
        paired["score_a"] = scored_frames[a]["score"].to_numpy()
        paired["score_b"] = scored_frames[b]["score"].to_numpy()

        def ap_gap(d):
            """AP(model a) minus AP(model b) on one document resample."""
            y = d["label"].to_numpy()
            if len(np.unique(y)) < 2:
                return float("nan")
            return float(average_precision_score(y, d["score_a"].to_numpy())
                         - average_precision_score(y, d["score_b"].to_numpy()))

        res = paired_document_bootstrap_difference(paired, ap_gap,
                                                  n_resamples=N_RESAMPLES)
        ap_rows.append({"comparison": label, "model_a": a, "model_b": b,
                        "ap_difference": res["observed_difference"],
                        "ci_low": res["low"], "ci_high": res["high"],
                        "excludes_zero": res["excludes_zero"],
                        "n_valid_resamples": res["n_resamples"],
                        "in_holm_family": label in comparisons})
    ap_table = pd.DataFrame(ap_rows)
    save_table(ap_table, "ap_difference_paired",
               caption="Paired document-bootstrap intervals on the AVERAGE "
                       "PRECISION difference. Threshold-free, so unaffected by "
                       "the keyword rule's hand-set operating point.")
    print("\nPAIRED AP DIFFERENCES (threshold-free)")
    print(ap_table.to_string(index=False))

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
    # why: all three inputs are computed on POSITIVE paragraphs, because the
    # quantity being bounded is RECALL. An earlier version mixed units in one
    # formula -- an ICC of overall correctness across all 1,100 paragraphs,
    # a cluster size counted in positives per document, and an n counted in
    # positives -- which is not a design effect for anything. Recall's
    # denominator is the positives, so the cluster is "positives of one
    # document" and the outcome is "was this positive caught".
    positives = scored_frames[best]
    positives = positives[positives["label"].astype("Int8") == 1].assign(
        caught=lambda d: (d["pred"] == 1).astype(int))
    rho = intraclass_correlation(positives, outcome_col="caught")
    n_pos = int(len(positives))

    # why: the KISH mean, sum(n_i^2) / sum(n_i), not the arithmetic mean.
    # Positives per document are heavily skewed -- most documents contribute
    # one, a few contribute many -- and the design effect of unequal clusters
    # is driven by the larger ones. The arithmetic mean understates it badly:
    # it gave 2.17 where the Kish mean gives the figure below, and reported a
    # variance inflation of 1.33 while the bootstrap's own half-width implied
    # about 2.2. "Cannot certify the target" survived either way; "the
    # clustering penalty is mild" did not, and that sentence was wrong.
    sizes = positives.groupby("doc_id", observed=True).size().to_numpy()
    kish_mean = float((sizes ** 2).sum() / sizes.sum()) if sizes.sum() else 1.0
    power = minimum_detectable_difference(n_pos, mean_cluster_size=kish_mean,
                                          icc=rho)
    power["cluster_mean_arithmetic"] = float(sizes.mean()) if len(sizes) else 1.0
    power["cluster_mean_kish"] = kish_mean
    power["max_positives_in_one_document"] = int(sizes.max()) if len(sizes) else 0
    power["icc_computed_on"] = "positive paragraphs caught/missed, by document"

    # why: the design effect that gets REPORTED is measured from the bootstrap
    # we actually quote, not from the ANOVA ICC. The two disagree by a factor
    # of two, and the analytic one is the optimistic one, so taking it would
    # overstate what this slice can show.
    #
    # The analytic route gives VIF 1.17 (Kish mean 7.5, ICC 0.026 on positives
    # caught/missed). But the reported recall interval is [0.846, 0.939], a
    # half-width of 0.047 against a Wilson half-width of 0.031 at the same n
    # and p -- a ratio of 1.49, so an empirical design effect of 2.23 and an
    # effective n of 168 rather than 321. The bootstrap resamples whole
    # documents and carries every dependence in the data, including the ones a
    # single ICC cannot express; the ANOVA estimate is a summary that here
    # happens to miss most of them. Where they disagree, trust the one the
    # intervals come from.
    #
    # This is the third value this figure has taken, and the first two were
    # both wrong for different reasons: 0.631 came from measuring a trivial
    # baseline's correctness pattern, 0.278 from mixing three units in one
    # formula. Recorded in R-10 rather than quietly replaced.
    rec = bs.document_bootstrap(scored_frames[best],
                                bs.make_recall(thresholds[best]),
                                n_resamples=N_RESAMPLES)
    boot_hw = (rec["high"] - rec["low"]) / 2
    phat = rec["point"]
    wilson_hw = 1.96 * float(np.sqrt(phat * (1 - phat) / n_pos)) if n_pos else float("nan")
    deff = float((boot_hw / wilson_hw) ** 2) if wilson_hw else float("nan")
    n_eff_boot = n_pos / deff if deff else float("nan")
    power["design_effect_analytic"] = power.get("variance_inflation_factor")
    power["design_effect_from_bootstrap"] = deff
    power["effective_n_from_bootstrap"] = n_eff_boot
    power["required_recall_to_certify_from_bootstrap"] = float(
        0.90 + 1.645 * np.sqrt(0.9 * 0.1 / n_eff_boot)) if n_eff_boot else float("nan")
    power["which_to_report"] = (
        "the bootstrap figures: they come from the interval the report quotes, "
        "and the analytic design effect is the optimistic one")
    save_table(pd.DataFrame([power]), "detectable_difference",
               caption="What the real internal slice can and cannot show. "
                       "ICC, cluster size and n are all on positive "
                       "paragraphs, and the cluster mean is Kish.")
    print("\nWHAT THIS SLICE CAN SHOW")
    for k, v in power.items():
        print(f"  {k}: {round(v, 4) if isinstance(v, float) else v}")

    # Persist the best arm and its calibrated threshold, so the demo can use
    # them.
    #
    # why: this existed nowhere. `joblib.dump` appeared in no script in the
    # repository, while `scripts/60_demo.py` loaded
    # `models/embed_mlp_<encoder>.joblib` and read a frozen threshold from
    # `threshold_calibration.csv` -- a table that `50_train_evaluate.py` has
    # never produced, because that script has never run to completion. Both
    # lookups failed silently into their fallbacks, so the demo had only ever
    # run the KEYWORD RULE at an uncalibrated 0.5 while printing that it was
    # the demo of this project. The graded deliverable existed as code and had
    # never existed as a working demo.
    #
    # why: the saved arm is the best by average precision, which for the
    # frozen run is the lexical model -- so the demo serves tfidf+lr, not the
    # embedding model its old filename assumed. The file is named after the
    # arm rather than the encoder for that reason.
    MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_fitted = fitted_models.get(best)
    if best_fitted is not None:
        slug = best.replace(" ", "_").replace("+", "_").replace("[", "").replace("]", "")
        model_path = MODEL_DIR / f"{slug}.joblib"
        joblib.dump({"model": best_fitted,
                     "arm": best,
                     "threshold": float(thresholds[best]),
                     "encoder": args.encoder if "embed" in best else None,
                     "git_commit": git_commit()}, model_path)
        print(f"\nsaved best arm -> {model_path}")

    # why: the demo reads its operating point from this table, so it is
    # written even though training_mix_results.csv already carries a
    # `threshold` column -- 60_demo.py looks for this filename, and pointing
    # it at a one-row-per-model table keeps the lookup trivial.
    save_table(pd.DataFrame([{"model": k, "threshold": float(v)}
                             for k, v in sorted(thresholds.items())]),
               "threshold_calibration",
               caption="Operating point per model. Calibrated by RCPS on real "
                       "validation paragraphs, except the trivial baselines "
                       "(fixed by definition) and the keyword rule (hand-set "
                       "at 'any marker present'; see ANY_MARKER_THRESHOLD).")

    # why: rule 5 -- a number without provenance cannot go in the report, and
    # this script produces the headline. It wrote no manifest until
    # 2026-12-09, which made its own tables unquotable by the project's
    # standard while scripts 56 and 57 recorded theirs. Written to
    # data/manifests/ rather than results/logs/, which is gitignored.
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / "training_mix.json").write_text(json.dumps({
        "run_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        **code_provenance(["scripts/55_training_mix.py", "src/safedoc"]),
        "script": "scripts/55_training_mix.py",
        "test_slice": {"paragraphs": int(len(test)),
                       "documents": int(test["doc_id"].nunique()),
                       "positive": int((test["label"] == 1).sum()),
                       "freeze_hash": freeze_hash(test)},
        "train_sizes": {k: int(len(v)) for k, v in arms.items()},
        "calibration_paragraphs": int(len(calib)),
        "seed": SEED,
        "encoder": args.encoder,
        "target_recall": float(args.target_recall),
        "bootstrap_resamples": int(N_RESAMPLES),
        "rcps_resamples": int(RCPS_RESAMPLES),
        "randomization_permutations": int(
            sig_rows[0].get("n_permutations", 0) if sig_rows else 0),
        "thresholds": {k: float(v) for k, v in thresholds.items()},
        "best_arm_by_average_precision": best,
        "tables_written": [
            "training_mix_results", "training_mix_intervals",
            "per_category_results", "per_category_intervals",
            "per_source_results", "significance_tests", "holm_correction",
            "ap_difference_paired", "detectable_difference",
        ],
    }, indent=2, default=str) + "\n")
    print(f"\nprovenance -> {MANIFESTS / 'training_mix.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
