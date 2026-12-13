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
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import joblib
import numpy as np
import pandas as pd
from freeze_lib import code_provenance, git_commit  # noqa: E402
from sklearn.metrics import average_precision_score

from safedoc import schema
from safedoc.config import MANIFESTS, PROCESSED, SEED, TABLES
from safedoc.eval import bootstrap as bs
from safedoc.eval.bootstrap import N_RESAMPLES
from safedoc.eval.metrics import (
    by_category,
    category_intervals,
    evaluate_slice,
    fbeta,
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
    paired_document_bootstrap_difference,
)
from safedoc.models.embed_mlp import SeedAveragedMLP, class_weights, encode
from safedoc.models.finetune import (
    BATCH_SIZE,
    MAX_LENGTH,
    N_SEEDS,
    STEP_BUDGET,
    FineTunedEncoder,
    TruncationView,
    epochs_for,
)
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
from safedoc.text.clean import strip_redaction_placeholders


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


def matched_recall_threshold(scores, labels, target: float) -> float | None:
    """The highest threshold that still reaches `target` recall.

    Args:
        scores: Model scores for a labelled slice.
        labels: Binary labels, same order.
        target: Recall to hit, e.g. 0.90.

    Returns:
        The threshold, or None when the slice has no positives. Taking the
        k-th highest POSITIVE score, with k = ceil(target * n_positive),
        guarantees at least k positives score at or above it, so recall is at
        least `target` by construction.

    # why: this exists because a flag rate on negatives is meaningless unless
    # recall is held equal. The false-alarm tables fix each arm's RCPS
    # THRESHOLD, which is the right thing for "what would the deployed
    # operating point do" but the wrong thing for ranking arms: an arm can post
    # a low flag rate purely by flagging less of everything. In this project
    # that is not hypothetical -- `length-only` flags 0.141 of the
    # register-controlled slice against the selected arm's 0.259, from which a
    # reader could lift "the trivial length baseline produces fewer false
    # alarms than the proposed model". At matched recall the comparison is
    # apples to apples.
    # why: DATED 2026-12-10, pre-R-39, and kept because it is what motivated
    # this table. The example has since INVERTED: live values are length-only
    # 0.141 and the selected arm 0.137 (`false_alarm_register_controlled.csv`
    # at 593e31d), so the trivial baseline now flags slightly MORE, not less.
    # The rationale for matching on recall is unaffected -- it never depended
    # on the direction of the gap -- but do not quote "0.259" as current.
    # why: an arm that CANNOT reach the target at any threshold still gets a
    # number here rather than a blank -- its scores bottom out, the threshold
    # falls to the floor, and it flags nearly everything. That is the honest
    # answer to "what would it cost to run this at 90% recall", and it is the
    # most informative cell in the table for the keyword rule.
    """
    import numpy as _np

    pos = _np.sort(_np.asarray(scores)[_np.asarray(labels) == 1])[::-1]
    if pos.size == 0:
        return None
    k = int(_np.ceil(target * pos.size))
    return float(pos[min(k, pos.size) - 1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default="minilm", choices=["minilm", "bge-small"])
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--real-train-fraction", type=float, default=0.5,
                        help="share of labelled validation documents used for "
                             "training in the real-only and mixed arms")
    # why: ON by default, because the fine-tune is part of the harness now and
    # a default run whose tables silently omit a family is the stale-figure
    # failure this project keeps hitting. The flag exists because the family
    # costs roughly 40 minutes against 5 for everything else combined, so an
    # iteration on any OTHER part of this script should not pay for it. Which
    # way it ran is recorded in the manifest.
    parser.add_argument("--no-finetune", dest="finetune", action="store_false",
                        help="skip the fine-tuned encoder family (saves ~40 min)")
    # why: exposed so a smoke test of this code path costs seconds instead of
    # 40 minutes. Any value other than the module defaults makes the run a
    # SMOKE TEST and not a reportable one -- three seeds and three epochs are
    # what the numbers in the report are produced with, and the manifest
    # records what was actually used so an under-trained run cannot be mistaken
    # for the real one.
    parser.add_argument("--finetune-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--finetune-steps", type=int, default=STEP_BUDGET,
                        help="optimiser steps per member; epochs are derived "
                             "per arm from this so every arm gets a comparable "
                             "amount of optimisation")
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
              f"({edgar_train['company_id'].nunique()} companies, "
              f"{edgar_train['doc_id'].nunique()} filing sections)")

    metrics, scored_frames, thresholds = [], {}, {}
    fitted_models: dict = {}
    clip_report: dict = {}

    # why: `tables_written` in the manifest used to be a STATIC LIST of the
    # tables this script can write, hand-maintained beside the code. That is a
    # provenance break waiting to happen and it happened: a --no-finetune run
    # rewrote training_mix.json with `finetune_family_run: false` while the
    # static list still named `finetune_seed_variance`, so the manifest
    # simultaneously claimed to have written a table and recorded that the
    # family producing it had not run -- and the manifest describing the
    # parameters behind the on-disk table was gone. A reader could not tell
    # which run any table came from.
    # why: recorded at the moment of writing instead. `_save` is the only way
    # a table leaves this script, so the list cannot drift from reality.
    written_tables: list[str] = []

    def _save(table, name, *, caption):
        """Write a results table and record that this run wrote it.

        Args:
            table: The frame to write.
            name: Stem for results/tables/<name>.{csv,md}.
            caption: Caption stored with the table.
        """
        save_table(table, name, caption=caption)
        written_tables.append(name)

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
        """Word count as a score, after the R-39 strip.

        Args:
            frame: Rows carrying a `text` column.

        Returns:
            float array of word counts. Monotone, so AP is rank-based on
            length.
        """
        # why: `[REDACTED]` is removed before counting, because the
        # feature-extraction contract (R-39) is about features and a word
        # count is a feature. Applied for UNIFORMITY, not for the number: the
        # leak is worth +0.0005 AUC here (0.7935 raw against 0.7930 stripped
        # on val_real's 873 rows), since only 29 rows carry the token and they
        # gain 4.38 words on a mean of 504.
        # why: it matters anyway because `length-only` is the shortcut
        # battery's own CONTROL, and a control that is itself contaminated
        # weakens R-13's verdict regardless of how small the contamination is.
        # Measured by session 05; the matching strip in `eval/shortcuts.py`
        # landed in 3fb0e00.
        cleaned = frame["text"].astype(str).map(strip_redaction_placeholders)
        return cleaned.str.split().str.len().to_numpy(dtype=float)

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

        # why: a LIST built conditionally rather than the tuple literal this
        # used to be, for two reasons that are both about the fine-tune: it is
        # optional (--no-finetune), and it is fitted ONCE and scored TWICE,
        # so the fitted object has to be bound before the entries that share
        # it. The loop body below is unchanged, and the two pre-declared
        # families are still constructed exactly as they were -- which is what
        # keeps the frozen three-arm comparison bit-identical.
        families = [
            ("tfidf+lr", build_model(seed=SEED).fit(X, y), None),
            ("embed+mlp",
             SeedAveragedMLP(seed=SEED).fit(encode(X, encoder=args.encoder), y,
                                            sample_weight=weights),
             args.encoder),
        ]
        if args.finetune:
            n_ep = epochs_for(len(X), BATCH_SIZE, args.finetune_steps)
            steps = (len(X) // BATCH_SIZE + 1) * n_ep
            print(f"  fine-tuning {args.encoder} on {arm}: {len(X):,} rows, "
                  f"{int(y.sum())} positive, {args.finetune_seeds} seeds x "
                  f"{n_ep} epochs = {steps} steps/seed", flush=True)
            # why: the SAME `weights` the MLP head gets, so class balancing and
            # the real-paragraph up-weighting are identical across families and
            # a gap between them is not a weighting artifact.
            ft = FineTunedEncoder(encoder=args.encoder, seed=SEED,
                                  n_seeds=args.finetune_seeds,
                                  step_budget=args.finetune_steps).fit(
                X, y, sample_weight=weights)
            clip_report[arm] = {
                "train_rows": int(len(X)),
                "train_rows_clipped_fraction": float(ft.train_clipped_fraction_),
                "epochs": int(ft.epochs_used_),
                "steps_per_seed": int(ft.steps_per_member_),
                "final_epoch_loss_per_seed": [round(v, 4) for v in ft.final_loss_],
            }
            families.append((f"finetune+{args.encoder}", ft, None))
            # why: two truncation ABLATIONS, from the same weights and seeds,
            # so any gap is attributable to the context-window policy alone
            # with model, data and threshold procedure held fixed. They are
            # here for every arm rather than only the best one because the
            # cost is inference-only and the per-arm penalties differ -- the
            # synthetic arm's rows never clip at all, so it is the control
            # where all three policies must agree.
            # why: head+tail is included because it is the policy that WON the
            # only controlled comparison in the literature (Sun et al. 2019
            # measured it ahead of max-pooling on IMDb and Sogou), and the
            # windowing choice here was made against that evidence on the
            # grounds that our truncation is label-confounded and theirs was
            # not. Running the rival policy is how that reasoning gets tested
            # rather than merely asserted.
            families.append((f"finetune+{args.encoder} head{MAX_LENGTH}",
                             TruncationView(ft, mode="head"), None))
            families.append((f"finetune+{args.encoder} headtail{MAX_LENGTH}",
                             TruncationView(ft, mode="head_tail"), None))

        for family, fitted, scorer in families:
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
    _save(table, "training_mix_results",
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
    _save(intervals, "training_mix_intervals",
               caption="Document-level bootstrap intervals, real internal test slice")
    print()
    print(intervals.to_string(index=False))

    # Seed variance of the fine-tuned family, reported rather than averaged away.
    #
    # why: this table decides whether the fine-tune result MEANS anything. The
    # effect under test -- a transformer's edge over a linear baseline at this
    # data scale -- is a 2-3 point effect, and Zhang et al. (ICLR 2021) measure
    # a seed-induced std of 1.4-4.2 F1 at 1,000 examples over 20 seeds. If the
    # spread across our five members is of the same order as the gap to
    # tfidf+lr, then the gap is not resolvable with this many seeds and the
    # honest report says so instead of quoting the ensemble point estimate.
    #
    # why: computed on the WINDOWED arm only, and at that arm's own frozen
    # threshold. The ensemble is the arm, so the per-member figures are a
    # dispersion diagnostic for it and not five competing candidates -- Zhang
    # et al. show that choosing among seeds on validation makes expected test
    # performance worse, so no member is ever promoted.
    if args.finetune:
        seed_rows = []
        y_true = test["label"].astype(int).to_numpy()
        test_texts = test["text"].astype(str).tolist()
        for name in sorted(fitted_models):
            fm = fitted_models[name]
            if not isinstance(fm, FineTunedEncoder):
                continue
            tau = thresholds[name]
            per = fm.member_row_scores(test_texts, mode="windows")
            aps, f2s = [], []
            for row in per:
                aps.append(float(average_precision_score(y_true, row)))
                pred = (row >= tau).astype(int)
                tp = int(((pred == 1) & (y_true == 1)).sum())
                fp = int(((pred == 1) & (y_true == 0)).sum())
                fn = int(((pred == 0) & (y_true == 1)).sum())
                prec = tp / (tp + fp) if (tp + fp) else 0.0
                rec = tp / (tp + fn) if (tp + fn) else 0.0
                f2s.append(fbeta(prec, rec, beta=2.0))
            ens = next((m for m in metrics if m.model == name), None)
            seed_rows.append({
                "model": name, "n_seeds": len(per),
                "epochs": int(fm.epochs_used_),
                "steps_per_seed": int(fm.steps_per_member_),
                # why: `average_precision` is None on a single-class slice
                # (SliceMetrics declares it float | None). The frozen test
                # slice is never single-class, so this guard never fires here
                # -- it is present because an unguarded float(None) would
                # crash the seed-variance block at the very end of a
                # 90-minute run, after every expensive step had succeeded.
                "ap_ensemble": (float(ens.average_precision)
                                if ens is not None
                                and ens.average_precision is not None
                                else float("nan")),
                "ap_seed_mean": float(np.mean(aps)),
                "ap_seed_sd": float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0,
                "ap_seed_min": float(np.min(aps)), "ap_seed_max": float(np.max(aps)),
                "f2_ensemble": (float(ens.f2) if ens else float("nan")),
                "f2_seed_mean": float(np.mean(f2s)),
                "f2_seed_sd": float(np.std(f2s, ddof=1)) if len(f2s) > 1 else 0.0,
                "f2_seed_min": float(np.min(f2s)), "f2_seed_max": float(np.max(f2s)),
            })
        if seed_rows:
            seed_table = pd.DataFrame(seed_rows)
            _save(seed_table, "finetune_seed_variance",
                       caption="Per-seed spread of the fine-tuned arms on the "
                               "frozen test slice, at each arm's own threshold. "
                               "The ensemble mean is the arm; these columns say "
                               "whether a gap of the reported size is resolvable "
                               "with this many seeds. No seed is ever selected.")
            print("\nFINE-TUNE SEED VARIANCE (the ensemble is the arm; "
                  "spread says whether the gap is resolvable)")
            print(seed_table.round(3).to_string(index=False))

    # Per-category recall for the best arm. This is the U-4 replacement
    # experiment: descriptive, deliberately NOT Holm-corrected, with raw
    # counts beside every rate so a reader can see how thin a cell is.
    # why: `personnel` has 7 positives in the whole slice, so its rate moves
    # by 0.14 per paragraph and must not be read as a per-category ranking.
    # why: `best` is chosen among the PRE-DECLARED families and arms only, and
    # this guard is load-bearing. `best` does not just label a table -- it
    # selects the frame behind per_category_results, per_category_intervals,
    # per_source_results and the whole detectable_difference / design-effect
    # block (R-10), and it decides which model is persisted as the demo's
    # served arm. Without the filter, an EXPLORATORY family added after the
    # test set was unblinded could win on AP and silently rewrite those
    # frozen, already-reported numbers from a post-hoc arm. That would be
    # undetectable in the diff of any single table.
    # why: the exploratory set is `real+edgar` (arm, added post-unblinding) and
    # every `finetune+*` row (family, added post-unblinding). Their results are
    # reported in full beside the others; they are simply not eligible to
    # become the arm that defines the headline's derived tables.
    EXPLORATORY_MARKERS = ("[exploratory]", "finetune+")
    trained = [m for m in metrics if "[" in m.model
               and not any(k in m.model for k in EXPLORATORY_MARKERS)]
    best = max(trained or metrics, key=lambda m: m.average_precision).model
    exploratory_best = max(
        (m for m in metrics if any(k in m.model for k in EXPLORATORY_MARKERS)),
        key=lambda m: m.average_precision, default=None)
    if exploratory_best is not None and exploratory_best.average_precision > \
            max(m.average_precision for m in trained or metrics):
        print(f"\nNOTE: exploratory arm {exploratory_best.model} has the "
              f"highest AP ({exploratory_best.average_precision:.3f}) of any "
              f"arm, above the best pre-declared arm. It is reported but is "
              f"NOT eligible to define the derived tables or the demo model.")
    print(f"\nPER-CATEGORY, best arm by average precision: {best}")
    cats = by_category(scored_frames[best], threshold=thresholds[best], model=best)
    _save(cats, "per_category_results",
               caption=f"Per-category counts and rates on the frozen test slice, "
                       f"{best}. Descriptive; not Holm-corrected.")
    print(cats.to_string(index=False))

    cat_ci = category_intervals(scored_frames[best], threshold=thresholds[best],
                                model=best, n_resamples=N_RESAMPLES)
    _save(cat_ci, "per_category_intervals",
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
    _save(by_source, "per_source_results",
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
    # simply public. 3,576 paragraphs of real 2025-26 SEC filings at a TRUE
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
    # why: ONE scoring path, used by both all-negative slices below. It was
    # inline in the EDGAR block and is extracted here because a second slice
    # now needs it: two copies of this dispatch would be two places for an arm
    # to be scored differently, and the whole point of the second slice is that
    # its numbers are comparable with the first's.
    def _score_on(name, frame):
        """Positive-class score for one model on an arbitrary frame.

        Args:
            name: A key of `thresholds` / `scored_frames`.
            frame: Rows carrying a `text` column.

        Returns:
            float array of shape (len(frame),), or None when `name` is not a
            model this function can reconstruct.
        """
        texts = frame["text"].astype(str).tolist()
        if name == "length-only":
            return _length_score(frame)
        if name in fitted_models:
            fm = fitted_models[name]
            # why: the encoder branch keys on "embed" in the NAME. The
            # fine-tuned family takes raw text, so it must not match here --
            # which it does not, because its names begin "finetune+".
            return (fm.predict_proba(encode(texts, encoder=args.encoder))[:, 1]
                    if "embed" in name else fm.predict_proba(texts)[:, 1])
        base = {"all-positive": AllPositive(), "all-negative": AllNegative(),
                "keyword-rule": KeywordRule()}.get(name)
        if base is None:
            return None
        return base.fit(texts).predict_proba(texts)[:, 1]

    # why: the scores on both all-negative slices are KEPT, so the
    # matched-recall table below is pure arithmetic over them rather than a
    # second inference pass. Re-scoring would have roughly doubled the cost of
    # the most expensive block in the script to answer a question that needs
    # only a different threshold on the same numbers.
    pub = neg = None
    edgar_scores: dict = {}
    ucsf_scores: dict = {}

    edgar_test_path = PROCESSED / "edgar_test.parquet"
    if edgar_test_path.exists():
        pub = schema.read(edgar_test_path)
        fa_rows = []
        for name in sorted(scored_frames):
            tau = thresholds[name]
            sc = _score_on(name, pub)
            if sc is None:
                continue
            edgar_scores[name] = sc
            flagged = int((sc >= tau).sum())
            frame = pub.assign(score=sc, pred=(sc >= tau).astype(int))
            # why: a TWO-STAGE resample -- companies, then their sections --
            # because neither single-level choice is correct here and both are
            # wrong in ways that matter. The slice is 12 companies x 3 sections
            # (Items 1, 1A and 7) of one 10-K each. Clustering on the SECTION
            # treats three parts of one filing as independent. Clustering on
            # the COMPANY is worse than it looks: a company block always
            # contains all three section types, so every draw reproduces the
            # full section mix and the interval comes out NARROWER than the
            # section-level one -- measured at 0.80x its width, which would
            # have meant publishing a TIGHTER headline interval in response to
            # an audit asking for a more conservative one.
            # why: the variance lives at the SECTION level. Section type drives
            # the flag rate -- the served arm flags 0.512 of Item 7 (MD&A),
            # 0.391 of Item 1A and 0.214 of Item 1 (DATED 2026-12-10,
            # pre-R-39; kept as the motivating measurement, not as current --
            # see the matching note in `eval/bootstrap.py`) -- so
            # between-section
            # variance is 0.097 of the total against 0.021 between companies.
            # Only the two-stage draw lets a resample be mostly MD&A while
            # still treating companies as the independent units. Measured at
            # 1.18x the section-level width, and reproduced independently by
            # two implementations to within Monte Carlo noise.
            # why: 12 outer clusters is very few and percentile-bootstrap
            # coverage is poor at that size WHATEVER the estimator, so this
            # buys the right comparison and not precision. The caption says so.
            # The flag RATES are unaffected by any of this; only intervals move.
            ci = bs.nested_cluster_bootstrap(
                frame, lambda d: float((d["pred"] == 1).mean()),
                outer_col="company_id", inner_col="doc_id",
                n_resamples=N_RESAMPLES)

            # Is the arm classifying PARAGRAPHS, or recognising DOCUMENTS?
            #
            # why: 205 of the 242 frozen test documents are entirely one class
            # (43% of paragraphs), and 72 of 81 val_real documents likewise, so
            # an arm can score well by learning document-level register rather
            # than paragraph content -- and a 22.7M-parameter fine-tune will
            # find that route faster than a bag of words did. On a slice of a
            # WHOLE NEW GENRE at true prevalence zero, that route has a
            # signature: flags arrive all-or-nothing per document rather than
            # scattered across paragraphs. This is a candidate mechanism for
            # R-19, and a better one than the AP delta.
            #
            # why: the comparison needs a NULL, because per-document rates vary
            # even under independence. Under independent Bernoulli(p) within a
            # document of n_i paragraphs the per-document rate has variance
            # p(1-p)/n_i, so the expected spread across documents is the root
            # of its mean. The ratio of observed to expected spread is a
            # design effect for the flag rate: 1.0 means paragraph-by-paragraph
            # decisions, and large values mean whole documents move together.
            #
            # why: computed for EVERY arm, not just the fine-tuned ones. A
            # dispersion ratio is only interpretable against what the existing
            # arms already do, and the trivial baselines pin the scale -- an
            # all-positive arm is perfectly clustered by construction.
            # why: measured per FILING SECTION and also per COMPANY, with
            # column names that say which. The two answer different questions:
            # a 10-K's Business, Risk Factors and MD&A sections are distinct
            # genres, so section-level dispersion asks "does this arm fire on
            # whole genres", while company-level asks "does it fire on whole
            # firms". An earlier version of this block called sections
            # "documents" -- the same conflation that made the intervals too
            # narrow.
            rate = flagged / len(pub)
            _disp = {}
            for _key in ("doc_id", "company_id"):
                _agg = frame.groupby(_key, observed=True)["pred"].agg(
                    ["mean", "size"])
                _obs = float(_agg["mean"].std(ddof=0))
                _exp = float(np.sqrt(np.mean(
                    rate * (1.0 - rate) / _agg["size"].to_numpy())))
                _disp[_key] = (_obs, _exp, _agg["mean"].to_numpy())
            obs_sd, exp_sd, doc_rate = _disp["doc_id"]
            co_obs_sd, co_exp_sd, _ = _disp["company_id"]
            # why: 0.02 and 0.98 rather than exactly 0 and 1, so a single
            # stray paragraph in a 200-paragraph filing does not move a
            # section out of the "silent" bucket.
            fa_rows.append({
                "model": name, "threshold": float(tau),
                "n_paragraphs": len(pub),
                "n_companies": int(pub["company_id"].nunique()),
                "n_filing_sections": int(pub["doc_id"].nunique()),
                "ci_cluster_unit": "company>section (two-stage)",
                "n_flagged": flagged,
                "flag_rate": rate,
                "flag_rate_ci": f"[{ci['low']:.3f}, {ci['high']:.3f}]",
                "section_rate_sd": obs_sd,
                "section_rate_sd_if_independent": exp_sd,
                "section_dispersion_ratio": (obs_sd / exp_sd if exp_sd > 0
                                             else float("nan")),
                "company_dispersion_ratio": (co_obs_sd / co_exp_sd
                                             if co_exp_sd > 0 else float("nan")),
                "sections_silent_frac": float((doc_rate <= 0.02).mean()),
                "sections_saturated_frac": float((doc_rate >= 0.98).mean()),
                "sections_mixed_frac": float(((doc_rate > 0.02)
                                              & (doc_rate < 0.98)).mean())})
        fa = pd.DataFrame(fa_rows)
        _save(fa, "false_alarm_public",
                   caption=f"Flag rate on {len(pub):,} SEC EDGAR filing "
                           f"paragraphs from {pub['company_id'].nunique()} "
                           f"companies ({pub['doc_id'].nunique()} filing "
                           f"sections: Item 1, Item 1A and Item 7 of each "
                           f"10-K), TRUE PREVALENCE ZERO, at the same frozen "
                           f"thresholds as the headline. Every flag is a false "
                           f"alarm. Precision and recall are undefined here "
                           f"and deliberately absent; never pool this slice "
                           f"with a labelled one. Intervals resample "
                           f"COMPANIES, not sections -- three sections of one "
                           f"10-K are not independent -- and then resample "
                           f"those companies' SECTIONS within them, because "
                           f"the variance sits at section level (Item 7 flags "
                           f"far more than Item 1) and a company-only draw "
                           f"always reproduces the full section mix, giving an "
                           f"interval 0.80x the section-level width. Resting "
                           f"on {pub['company_id'].nunique()} outer clusters, "
                           f"percentile-bootstrap coverage is approximate "
                           f"whatever the estimator; read these as the right "
                           f"comparison rather than as precise.")
        print(f"\nFALSE ALARM RATE on public filings ({len(pub):,} paragraphs, "
              f"{pub['company_id'].nunique()} companies, "
              f"{pub['doc_id'].nunique()} sections, prevalence 0; "
              f"intervals two-stage: companies then their sections)")
        print(fa[["model", "threshold", "n_flagged", "flag_rate",
                  "flag_rate_ci"]].to_string(index=False))
        print(f"\nDISPERSION of those flags across "
              f"{pub['doc_id'].nunique()} filing sections and "
              f"{pub['company_id'].nunique()} companies. A ratio near 1 means "
              f"paragraph-level decisions; a large ratio with most sections "
              f"silent or saturated means the arm is recognising whole "
              f"documents rather than paragraphs.")
        print(fa[["model", "flag_rate", "section_rate_sd",
                  "section_rate_sd_if_independent", "section_dispersion_ratio",
                  "company_dispersion_ratio", "sections_silent_frac",
                  "sections_mixed_frac",
                  "sections_saturated_frac"]].round(3).to_string(index=False))

    # The REGISTER-CONTROLLED false-alarm slice.
    #
    # why: the EDGAR slice confounds two things -- "public" and "formal SEC
    # filing prose". Scoring the served arm on UCSF paragraphs that two
    # independent annotators both marked negative holds the register roughly
    # constant (internal business memos, the same genre as the positives) while
    # staying overwhelmingly negative, and it put the served arm at 0.259
    # [0.222, 0.295] against EDGAR's 0.408 [0.354, 0.454] -- non-overlapping,
    # so roughly 15 of those 40.8 points are a genre artifact. Measured by
    # session 05 and DATED 2026-12-10, pre-R-39: kept as the measurement that
    # motivated building this slice at all. The live figures STRENGTHEN the
    # conclusion rather than weakening it -- 0.137 [0.109, 0.167] against
    # 0.349 [0.284, 0.405], so about 21 of the 34.9 points are genre, not 15
    # of 40.8. Quote the live pair; this one explains why the block exists.
    # This block extends the same measurement to EVERY arm,
    # including the fine-tuned family, because the question it answers for the
    # fine-tune is the one that matters: is a stronger model's higher false
    # alarm rate genre-driven, or real?
    #
    # why: UCSF is safe to score and this is not a backdoor into training data.
    # O-7 records that UCSF is collected and never trained on, and no arm here
    # includes it -- the arms are synthetic, val_real exhibits and EDGAR.
    #
    # why: flag rate and its document bootstrap ONLY. No dispersion columns,
    # deliberately: UCSF documents average about 2.4 paragraphs against roughly
    # 99 for an EDGAR filing, so silent/saturated fractions and a dispersion
    # ratio here would be dominated by near-singleton clusters and would NOT be
    # comparable with the EDGAR figures. Reporting them would invite exactly
    # that comparison.
    ucsf_path = PROCESSED / "paragraphs_ucsf.parquet"
    if ucsf_path.exists():
        ucsf = schema.read(ucsf_path)
        # why: agreement-only negatives, which is what makes the register
        # control meaningful -- and also what makes this a FLOOR rather than a
        # point estimate, because excluding the 73 disagreements biases the
        # negative set toward easy negatives.
        # why: `.eq(...).fillna(False).to_numpy(dtype=bool)` rather than the
        # obvious `(a == 0) & (b == "...")`. `label` is a nullable Int8 with
        # pd.NA on the 73 unlabelled rows, so `==` yields pd.NA there and `&`
        # propagates it; using that as a mask raises "boolean value of NA is
        # ambiguous". This exact trap has now cost this project two separate
        # crashes (see metrics.by_category), and it fails LATE -- here it
        # aborted a two-hour run after every expensive table had been written.
        _neg_mask = (ucsf["label"].eq(0).fillna(False).to_numpy(dtype=bool)
                     & ucsf["label_source"].eq("annotator_agreement")
                     .fillna(False).to_numpy(dtype=bool))
        neg = ucsf[_neg_mask].copy()
        if len(neg):
            reg_rows = []
            for name in sorted(scored_frames):
                tau = thresholds[name]
                sc = _score_on(name, neg)
                if sc is None:
                    continue
                ucsf_scores[name] = sc
                flagged = int((sc >= tau).sum())
                rframe = neg.assign(score=sc, pred=(sc >= tau).astype(int))
                ci = bs.document_bootstrap(
                    rframe, lambda d: float((d["pred"] == 1).mean()),
                    n_resamples=N_RESAMPLES)
                reg_rows.append({
                    "model": name, "threshold": float(tau),
                    "n_paragraphs": int(len(neg)),
                    "n_documents": int(neg["doc_id"].nunique()),
                    "n_flagged": flagged,
                    "flag_rate": flagged / len(neg),
                    "flag_rate_ci": f"[{ci['low']:.3f}, {ci['high']:.3f}]"})
            reg = pd.DataFrame(reg_rows)
            _save(reg, "false_alarm_register_controlled",
                       caption=f"Flag rate on {len(neg):,} UCSF paragraphs that "
                               f"TWO independent annotators both labelled "
                               f"negative, from {neg['doc_id'].nunique()} "
                               f"documents, at the same frozen thresholds as "
                               f"the headline. These are internal business "
                               f"memos, so this holds REGISTER constant where "
                               f"the EDGAR slice does not -- the difference "
                               f"between the two tables separates 'flags "
                               f"public prose' from 'flags formal filing "
                               f"prose'. A FLOOR, not a point estimate: "
                               f"agreement-only labels exclude the 73 "
                               f"disagreements and so bias the negative set "
                               f"toward easy negatives. Dispersion columns are "
                               f"deliberately absent (about 2.4 paragraphs per "
                               f"document here against ~99 per EDGAR filing, so "
                               f"they would not be comparable).")
            print(f"\nREGISTER-CONTROLLED FALSE ALARM RATE "
                  f"({len(neg):,} agreement-negative UCSF paragraphs, "
                  f"{neg['doc_id'].nunique()} documents; a FLOOR)")
            print(reg[["model", "threshold", "n_flagged", "flag_rate",
                       "flag_rate_ci"]].to_string(index=False))

    # Calibration scores, computed ONCE and shared.
    #
    # why: the matched-recall table fits its threshold on these, and the
    # persistence block archives them. Computing them twice would risk the
    # archived scores and the threshold describing different numbers, and
    # would double the calibration inference for the fine-tuned family.
    calib_scores: dict = {}
    for _n in sorted(scored_frames):
        _s = _score_on(_n, calib)
        if _s is not None:
            calib_scores[_n] = _s

    # why: the per-model scores on both all-negative slices are persisted to a
    # gitignored interim file. Two separate interval-methodology corrections in
    # one day each needed a full refit to recompute numbers from scores that
    # had already been produced and thrown away; this makes the next such
    # question arithmetic. Scores only -- no text, so it carries no corpus
    # content (CLAUDE.md).
    try:
        from safedoc.config import INTERIM
        INTERIM.mkdir(parents=True, exist_ok=True)
        _long = []
        _test_scores = {k: v["score"].to_numpy() for k, v in scored_frames.items()}
        for _slice_name, _store, _frame in (("edgar_test", edgar_scores, pub),
                                            ("ucsf_negatives", ucsf_scores, neg),
                                            ("test_real_internal", _test_scores, test),
                                            ("calibration", calib_scores, calib)):
            if _frame is None:
                continue
            for _m, _sc in _store.items():
                _long.append(pd.DataFrame({
                    "slice": _slice_name, "model": _m,
                    "para_id": _frame["para_id"].to_numpy(), "score": _sc}))
        if _long:
            _path = INTERIM / "negative_slice_scores.parquet"
            pd.concat(_long, ignore_index=True).to_parquet(_path, index=False)
            print(f"\nnegative-slice scores -> {_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"\ncould not persist negative-slice scores: {exc!r}")

    # The same false alarms, at MATCHED RECALL rather than matched threshold.
    #
    # why: the two tables above hold each arm's own operating point fixed,
    # which answers "what would this arm do if deployed" and cannot rank arms
    # -- a low flag rate may just mean a timid threshold. This table re-reads
    # the SAME scores at the threshold each arm needs to reach the project's
    # target recall, so the flag rates are comparable. Both tables are needed
    # and neither replaces the other.
    #
    # why: no extra inference. The scores were cached above; only the
    # threshold changes.
    if edgar_scores or ucsf_scores:
        y_t = test["label"].astype(int).to_numpy()
        y_c = calib["label"].astype(int).to_numpy()
        mr_rows = []
        for name in sorted(scored_frames):
            sc_t = scored_frames[name]["score"].to_numpy()
            # why: the matched threshold is fitted on the CALIBRATION half,
            # never on the frozen test slice. An earlier version of this block
            # fitted it on `y_t`, which made every learned arm's `recall_test`
            # exactly 0.901596 -- pinned by construction, not measured -- and
            # biased `precision_test` optimistically, because the same 1,100
            # rows whose labels chose the threshold were then scored at it.
            # That is an ORACLE threshold and it is a protocol this project
            # forbids everywhere else: RCPS exists precisely so test labels
            # never select an operating point.
            # why: matching on `calib` costs exact equality of test recall and
            # buys back three things. The threshold is deployable, because it
            # uses only data a deployer would have. `recall_test` becomes a
            # real measurement that varies by arm, and the spread across arms
            # is itself informative -- it is how well each arm's calibration
            # transfers. And `precision_test` is uncontaminated.
            # why: the flag rates on EDGAR and UCSF were already unbiased
            # GIVEN the threshold, since those slices are disjoint from test.
            # What changes for them is that the threshold they are evaluated
            # at is now one a deployer could actually have chosen.
            sc_c = calib_scores.get(name)
            if sc_c is None:
                continue
            tau_m = matched_recall_threshold(sc_c, y_c, args.target_recall)
            if tau_m is None:
                continue
            pred_t = (sc_t >= tau_m).astype(int)
            tp = int(((pred_t == 1) & (y_t == 1)).sum())
            fp = int(((pred_t == 1) & (y_t == 0)).sum())
            fn = int(((pred_t == 0) & (y_t == 1)).sum())

            # why: every rate here carries a document-level interval, in the
            # cell, for the same reason the frozen-threshold tables do -- a
            # point estimate on a clustered slice invites a comparison the
            # data cannot support, and this is the table meant to RANK arms,
            # so it is the one most likely to be read that way.
            # why: each slice keeps the cluster unit that slice requires. The
            # test frame clusters on its 242 real documents; the EDGAR frame
            # uses the two-stage company-then-section draw for the reasons in
            # `nested_cluster_bootstrap`; UCSF clusters on doc_id. Using one
            # unit everywhere would reintroduce the error this day was spent
            # correcting.
            tframe = test.assign(score=sc_t, pred=pred_t)
            p_ci = bs.document_bootstrap(tframe, bs.make_precision(tau_m),
                                         n_resamples=N_RESAMPLES)
            r_ci = bs.document_bootstrap(tframe, bs.make_recall(tau_m),
                                         n_resamples=N_RESAMPLES)
            row = {
                "model": name,
                "target_recall_on_calibration": float(args.target_recall),
                "threshold_matched": tau_m,
                "recall_calibration": float(
                    (sc_c[y_c == 1] >= tau_m).mean()) if (y_c == 1).any()
                    else float("nan"),
                "threshold_frozen": float(thresholds[name]),
                "recall_test": tp / (tp + fn) if (tp + fn) else float("nan"),
                "recall_test_ci": f"[{r_ci['low']:.3f}, {r_ci['high']:.3f}]",
                "precision_test": tp / (tp + fp) if (tp + fp) else float("nan"),
                "precision_test_ci": f"[{p_ci['low']:.3f}, {p_ci['high']:.3f}]",
            }
            if name in edgar_scores:
                _sc = edgar_scores[name]
                _f = pub.assign(pred=(_sc >= tau_m).astype(int))
                _ci = bs.nested_cluster_bootstrap(
                    _f, lambda d: float((d["pred"] == 1).mean()),
                    outer_col="company_id", inner_col="doc_id",
                    n_resamples=N_RESAMPLES)
                row["flag_rate_edgar_public"] = float((_sc >= tau_m).mean())
                row["flag_rate_edgar_public_ci"] = (
                    f"[{_ci['low']:.3f}, {_ci['high']:.3f}]")
            if name in ucsf_scores:
                _sc = ucsf_scores[name]
                _f = neg.assign(pred=(_sc >= tau_m).astype(int))
                _ci = bs.document_bootstrap(
                    _f, lambda d: float((d["pred"] == 1).mean()),
                    n_resamples=N_RESAMPLES)
                row["flag_rate_internal_negatives"] = float((_sc >= tau_m).mean())
                row["flag_rate_internal_negatives_ci"] = (
                    f"[{_ci['low']:.3f}, {_ci['high']:.3f}]")
            mr_rows.append(row)
        if mr_rows:
            mr = pd.DataFrame(mr_rows)
            _save(mr, "false_alarm_matched_recall",
                  caption=f"False-alarm rates on both all-negative slices at "
                          f"a threshold chosen to reach recall "
                          f"{args.target_recall:.2f} ON THE CALIBRATION HALF. "
                          f"This is the table that RANKS arms: a low flag rate "
                          f"at each arm's own operating point can simply mean a "
                          f"timid threshold. The threshold NEVER uses frozen "
                          f"test labels, so `recall_test` is a measurement "
                          f"rather than a target -- the spread across arms is "
                          f"how well each one's calibration transfers -- and "
                          f"`precision_test` is uncontaminated. Intervals "
                          f"condition on the estimated threshold, as every "
                          f"other table in this project does; RCPS threshold "
                          f"noise is disclosed separately and is not included "
                          f"here. Constant models (all-positive, all-negative) "
                          f"have no meaningful matched threshold and their rows "
                          f"are degenerate by definition; the keyword rule "
                          f"reaching the target only at its floor, and so "
                          f"flagging everything, is the honest cost of running "
                          f"it at this recall. The frozen-threshold tables "
                          f"answer a different and equally necessary question "
                          f"and are not superseded.")
            print(f"\nFALSE ALARMS AT RECALL {args.target_recall:.2f} MATCHED "
                  f"ON THE CALIBRATION HALF (no frozen test labels choose this "
                  f"threshold; recall_test is therefore measured, not pinned)")
            cols = [c for c in ("model", "threshold_matched",
                                "recall_calibration", "recall_test",
                                "precision_test", "precision_test_ci",
                                "flag_rate_edgar_public",
                                "flag_rate_edgar_public_ci",
                                "flag_rate_internal_negatives",
                                "flag_rate_internal_negatives_ci") if c in mr]
            print(mr[cols].round(3).to_string(index=False))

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
    _save(clean_table, "leakage_sensitivity",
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
            # why: the column is named for its ESTIMAND, not its test. McNemar
            # here is defined on correctness, so it tests 0/1 ACCURACY -- a
            # different quantity from the f2_difference two columns to its
            # left. The embedding-versus-tfidf row is the worked example of why
            # that matters: f2_difference 6.6e-05 with p_randomization 0.998
            # beside a McNemar p of 1.3e-34. Both are right. The arms sit at
            # very different operating points (recall 0.987 at precision 0.377
            # against 0.862 at 0.484), so accuracy differs by roughly twenty
            # points on the negatives while F2 ties to five decimals. Under the
            # old name `p_mcnemar_mid` a reader scanning the row concluded the
            # F2 difference was significant at 1e-34. Renamed 2026-12-11.
            "p_mcnemar_mid_accuracy": mc.get("p_value_mid"),
            "n_discordant_accuracy": mc.get("n_discordant"),
            # why: mcnemar() returns b, c and note deliberately so the
            # direction and the caveat travel with the number into the table
            # rather than staying in the docstring -- significance.py calls
            # that "part of the contract, not a comment". The caller was
            # keeping only the p-value and the count, which dropped both.
            "mcnemar_a_right_b_wrong": mc.get("b"),
            "mcnemar_b_right_a_wrong": mc.get("c"),
            "mcnemar_caveat": mc.get("note"),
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
    _save(ap_table, "ap_difference_paired",
               caption="Paired document-bootstrap intervals on the AVERAGE "
                       "PRECISION difference. Threshold-free, so unaffected by "
                       "the keyword rule's hand-set operating point.")
    print("\nPAIRED AP DIFFERENCES (threshold-free)")
    print(ap_table.to_string(index=False))

    _save(pd.DataFrame(sig_rows), "significance_tests",
               caption="Pre-declared comparisons on F2 at the frozen threshold, "
                       "real internal slice. Primary test: document-level "
                       "approximate randomization. McNemar mid-p secondary.")
    holm = holm_correction(p_values)
    _save(holm, "holm_correction",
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
    # The analytic route gives VIF 1.00 (Kish mean 7.53, ICC 0.0 on positives
    # caught/missed). But the reported recall interval is [0.806, 0.917], a
    # half-width of 0.0555 against a Wilson half-width of 0.0349 at the same n
    # and p -- a ratio of 1.59, so an empirical design effect of 2.557 and an
    # effective n of 147 rather than 376. The bootstrap resamples whole
    # documents and carries every dependence in the data, including the ones a
    # single ICC cannot express; the ANOVA estimate is a summary that here
    # happens to miss most of them. Where they disagree, trust the one the
    # intervals come from.
    #
    # why: the figures in the paragraph above were refreshed 2026-12-12 from
    # `detectable_difference.csv` at 593e31d. They previously read VIF 1.17 /
    # ICC 0.026 / [0.846, 0.939] / design effect 2.23 / effective n 168 of 321,
    # all pre-R-39. Unlike the dated figures elsewhere in this file, these
    # ILLUSTRATE the argument rather than motivating it, so they are corrected
    # rather than dated. The argument -- trust the interval the report quotes
    # over the ANOVA summary -- is unchanged and in fact strengthened: the
    # analytic route now reports NO clustering at all (ICC 0.0) where the
    # bootstrap finds a design effect of 2.56, so the gap this comment warns
    # about is wider than when it was written.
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
    _save(pd.DataFrame([power]), "detectable_difference",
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
    _save(pd.DataFrame([{"model": k, "threshold": float(v)}
                             for k, v in sorted(thresholds.items())]),
               "threshold_calibration",
               caption="Operating point per model. Calibrated by RCPS on real "
                       "validation paragraphs, except the trivial baselines "
                       "(fixed by definition) and the keyword rule (hand-set "
                       "at 'any marker present'; see ANY_MARKER_THRESHOLD).")

    # Context-window exposure per slice: the figures behind E-6.
    #
    # why: computed HERE, by the script that writes a manifest, rather than in
    # the ad-hoc command that first found it. E-6's numbers (253 of 1,100 test
    # rows clipped; 0.617 positive among them against 0.260) were originally
    # produced interactively, which under rule 6 makes them untraceable -- a
    # figure in the report with no script and no commit behind it. This block
    # is the fix, and it costs one tokenizer pass and no model forward.
    #
    # why: the limit comes from SentenceTransformer's own `max_seq_length`, read
    # off the loaded object rather than assumed. all-MiniLM-L6-v2 reports
    # max_position_embeddings 512 and model_max_length 512, so nothing in the
    # model's metadata reveals the 256 cap that `embed_mlp.encode` has in fact
    # been applying to every published embed+mlp number.
    #
    # why: reported per slice and NOT as one headline percentage, because the
    # point of E-6 is the CONTRAST between the half that fixes the threshold
    # and the slice it is applied to -- 11.0% of calibration rows clipped
    # against 23.0% of test rows, and a clipped/unclipped prevalence ratio of
    # about 20 on calibration against 2.4 on test. A single pooled figure would
    # destroy the finding.
    clip_stats = {}
    try:
        from sentence_transformers import SentenceTransformer
        from transformers import AutoTokenizer

        from safedoc.models.embed_mlp import ENCODERS
        _name = ENCODERS[args.encoder]
        _limit = int(SentenceTransformer(_name).max_seq_length)
        _tok = AutoTokenizer.from_pretrained(_name)
        for _sl, _frame in (("calibration", calib), ("real_train", real_train),
                            ("test_real_internal", test)):
            _n = np.array([len(_tok(t, add_special_tokens=True)["input_ids"])
                           for t in _frame["text"].astype(str)])
            _y = _frame["label"].astype(int).to_numpy()
            _clip = _n > _limit
            clip_stats[_sl] = {
                "rows": int(len(_frame)),
                "clipped": int(_clip.sum()),
                "clipped_fraction": float(_clip.mean()),
                # why: "tokens reaching the encoder", never a per-paragraph
                # average. It is tail-driven -- the calibration half's figure
                # is dominated by a few enormous paragraphs, including the
                # 59,399-word row in val_real -- so the phrasing is part of
                # the measurement.
                "tokens_reaching_encoder_fraction": float(
                    np.minimum(_n, _limit).sum() / _n.sum()) if _n.sum() else float("nan"),
                "prevalence_clipped": (float(_y[_clip].mean()) if _clip.any()
                                       else float("nan")),
                "prevalence_unclipped": (float(_y[~_clip].mean())
                                         if (~_clip).any() else float("nan")),
            }
        clip_stats["encoder_max_seq_length"] = _limit
        print(f"\nCONTEXT-WINDOW EXPOSURE at max_seq_length {_limit} "
              f"(E-6; applies to the PUBLISHED embed+mlp arm, not just the "
              f"fine-tune)")
        for _sl, _v in clip_stats.items():
            if isinstance(_v, dict):
                print(f"  {_sl:20s} {_v['clipped']:4d}/{_v['rows']:<5d} clipped "
                      f"({_v['clipped_fraction']:.3f})  prevalence "
                      f"{_v['prevalence_clipped']:.3f} clipped vs "
                      f"{_v['prevalence_unclipped']:.3f} rest")
    except Exception as exc:  # noqa: BLE001
        # why: diagnostic only, and it runs after every reported table is
        # already written. A tokenizer failure must not cost a 90-minute run
        # its results, so it is recorded as unavailable rather than raised.
        clip_stats = {"error": repr(exc)}
        print(f"\ncontext-window exposure unavailable: {exc!r}")

    # why: rule 5 -- a number without provenance cannot go in the report, and
    # this script produces the headline. It wrote no manifest until
    # 2026-12-09, which made its own tables unquotable by the project's
    # standard while scripts 56 and 57 recorded theirs. Written to
    # data/manifests/ rather than results/logs/, which is gitignored.
    # why: a run that does NOT train the fine-tuned family must not leave the
    # previous run's seed-variance table sitting in results/tables, where the
    # next reader would pair it with this run's manifest. Rule 7: a superseded
    # figure that reads as current is the most expensive artifact in this repo.
    if not args.finetune:
        for _ext in ("csv", "md"):
            _stale = TABLES / f"finetune_seed_variance.{_ext}"
            if _stale.exists():
                _stale.unlink()
                print(f"removed stale {_stale.name} (no fine-tune in this run)")

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / "training_mix.json").write_text(json.dumps({
        "run_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        **code_provenance(["scripts/55_training_mix.py", "src/safedoc"]),
        "script": "scripts/55_training_mix.py",
        "test_slice": {"paragraphs": int(len(test)),
                       "documents": int(test["doc_id"].nunique()),
                       "positive": int((test["label"] == 1).sum()),
                       "freeze_hash": freeze_hash(test)},
        # why: CLAUDE.md requires any script that touches the frozen rows to
        # record the fact in its manifest, with no size threshold -- counting
        # and aggregating both count as reading. This script's whole purpose is
        # to score that slice, so the flag is declared rather than argued: the
        # clause's remedy for a legitimate touch is disclosure, not abstention.
        "read_frozen_test_slice": True,
        "read_frozen_test_slice_reason": (
            "this script IS the reportable scoring pass over "
            "test_real_internal: every headline metric, interval and "
            "significance test is computed from those rows. The context-window "
            "exposure figures below (E-6) are derived from the same frames in "
            "one tokenizer pass and add no separate read."),
        "context_window_exposure": clip_stats,
        "train_sizes": {k: int(len(v)) for k, v in arms.items()},
        # why: `real_train_fraction` sets the calibration split, the split sets
        # every RCPS and matched-recall threshold, and those thresholds set
        # every number in the false-alarm, matched-recall and leakage tables.
        # It was the most consequential parameter in this script and the only
        # one of the three CLI arguments absent from the manifest: a run at a
        # non-default value would have produced different thresholds and
        # different published rates with nothing on disk to say so. Rule 5.
        # why: the ROW counts are recorded beside the fraction because the two
        # do not correspond, and the mismatch invites a wrong inference.
        # `group_holdout` splits by GROUP, so a 0.5 split of DOCUMENTS yields
        # 590 training rows against 283 calibration rows -- 67.6 / 32.4 --
        # because documents differ in paragraph count. A reader told only "the
        # calibration half" expects about 437 rows and finds 283, and may
        # conclude a non-default fraction was used.
        "real_train_fraction": float(args.real_train_fraction),
        "split_unit": "group (document), not row",
        "train_calibration_rows": [int(len(real_train)), int(len(calib))],
        "train_calibration_groups": [int(real_train["group_id"].nunique()),
                                     int(calib["group_id"].nunique())],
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
        "best_arm_selected_among": "pre-declared families and arms only; "
                                   "exploratory arms are excluded from this "
                                   "choice because it drives the per-category, "
                                   "per-source and design-effect tables",
        # why: recorded per family, because the R-39 strip is only a valid
        # control if EVERY family honours it -- an arm that still reads the
        # token has an advantage the others gave up, and the comparison stops
        # being a comparison of models. An auditor should be able to see which
        # families stripped without reading five modules.
        # why: the keyword rule says "no-op, measured" and not "not applied".
        # Those read very differently: the first is a tested finding, the
        # second is an omission. It was measured on texts the rule actually
        # fires on, with the token leading, mid-string and doubled; the score
        # delta is exactly 0.0000 in every case because the rule matches fixed
        # markers and the placeholder is not one.
        "redaction_placeholder_contract": {
            "tfidf+lr": "stripped inside build_vectorizer, on BOTH the word "
                        "and char sub-vectorisers (preprocessor="
                        "model_preprocessor); no call-site change",
            "embed+mlp": "stripped inside embed_mlp.encode, above the cache "
                         "key, so stripped and unstripped inputs never share "
                         "a cache entry",
            "finetune+minilm": "stripped in FineTunedEncoder.fit and in "
                               "member_row_scores, so train and inference see "
                               "the same distribution",
            "length-only": "stripped before the word count; worth +0.0005 AUC, "
                           "applied for uniformity of the control",
            "keyword-rule": "no-op, measured: score delta exactly 0.0000 with "
                            "the token leading, mid-string and doubled",
            "all-positive / all-negative": "no text input",
            "fusion": "moot; the arm has no caller (models/__init__.py)",
        },
        "finetune_family_run": bool(args.finetune),
        "finetune": ({"encoder": args.encoder, "max_length": MAX_LENGTH,
                      "step_budget": int(args.finetune_steps),
                      "n_seeds": int(args.finetune_seeds),
                      "is_smoke_test": bool(args.finetune_steps != STEP_BUDGET
                                            or args.finetune_seeds != N_SEEDS),
                      "batch_size": BATCH_SIZE,
                      "inference": "whole paragraph in non-overlapping windows, "
                                   "max-pooled; truncN rows are the same "
                                   "weights scored head-truncated",
                      "status": "EXPLORATORY: added after the test set was "
                                "unblinded, so outside the Holm family",
                      "per_arm": clip_report}
                     if args.finetune else None),
        "tables_written": written_tables,
    }, indent=2, default=str) + "\n")
    print(f"\nprovenance -> {MANIFESTS / 'training_mix.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
