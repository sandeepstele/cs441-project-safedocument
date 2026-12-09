"""Paired within-pair diagnostic on the release-status minimal pairs (twins).

Produces:
    results/tables/twin_diagnostic.{csv,md}   one row per slice x model x stratum
    data/manifests/twin_diagnostic.json       provenance + the robustness checks
                                              that do not fit in the table

Reads:
    data/processed/synthetic_train.parquet     240 pairs, scored OUT OF FOLD
    data/processed/synthetic_test.parquet      20 pairs, scored directly

Called from the command line; nothing imports it. Reads no other slice: in
particular it never touches `test_real_internal`, and it writes no table that
any other script owns.

THE QUESTION. Each twin is one business fact written twice: once as not yet
released (label 1) and once as publicly released (label 0), with topic,
figures, company and named entities held constant by construction. For each
pair this script asks one thing -- does the model score the UNRELEASED member
above its RELEASED twin? That is the project's own claim about what a keyword
rule cannot do, reduced to a single comparison in which the confound is held
fixed instead of controlled statistically.

WHAT THIS RESULT IS NOT -- read before quoting any number from it.
This is a SYNTHETIC-slice diagnostic and it does not transfer to real
documents without separate evidence. DECISIONS.md R-2 measured the synthetic
paragraphs as separable by the generator's writing style alone: average
precision stays at 1.000 after masking release channels, then years and dates,
then every number in the corpus. A twin result is therefore evidence about the
DECISION RULE THE MODEL LEARNED on generator text -- whether release status is
part of it at all -- and not evidence about real-world performance. The real
numbers are R-9's, and the honest reading of a strong twin result is "the
learned rule is release-sensitive on text written by this generator", full
stop.

WHY THIS EXISTS WHEN U-4 CUT TWINS. U-4 cut the EXPENSIVE twin experiment --
"does twin augmentation raise F1", which needs a size-matched unpaired control
arm and 3-5 seeds because published standard deviations reach +/-4.6. It
priced nothing else. This is the cheap version: no new training arm, no seed
budget, no control arm, because the comparison is within a pair rather than
between two models. It answers a different question from the one U-4 cut, and
it cannot answer U-4's.

WHY U-3's POWER OBJECTION DOES NOT APPLY. U-3 says the twin experiment is
unfalsifiable at this sample size, reasoning from the +/-5-point interval on
F1 over ~150-200 real test paragraphs. That reasoning is about an UNPAIRED
between-arm difference on the real test slice. This design is paired: the unit
of analysis is the pair, the two members differ in release status and in
nothing else by construction, and the between-pair variance -- topic, company,
figures, document type, generator style -- cancels in the difference. The
noise floor U-3 computed is the noise floor of the wrong estimator. What
replaces it here is the exact binomial test on 240 within-pair outcomes, which
is sharp enough to separate 0.5 from 0.9 many times over. The limitation that
DOES survive is the one above: 240 pairs of generator text, from 40 companies,
with no real-document counterpart.

DECISIONS BAKED IN:
  * Pairs are read from the `meta` JSON (`pair_id`, `pair_role`,
    `pair_direction`), never reconstructed from text.
  * Training-slice scores are OUT OF FOLD under `splits.grouped_folds`, so no
    pair is scored by a model that saw it. Both members of a pair share a
    `group_id`, so a pair cannot straddle a fold -- asserted, not assumed.
  * A tie counts as a FAILURE in `prop_correct` and is EXCLUDED from the sign
    test, which is what a sign test does. `n_tied` is printed beside every
    proportion so the two conventions can be told apart.
  * Intervals are reported twice: Wilson (the labelled independence
    reference) and a cluster bootstrap over documents (F-4). The pairs are
    clustered -- four per document -- so the Wilson interval is the optimistic
    one and is reported as the reference, not the headline.
  * Every trained family is run TWICE, raw and with release channels masked,
    because the raw arms are not interpretable on their own. Measured here
    before anything else: `mask_release_channels` alters 240 of 240 released
    members and 0 of 240 unreleased members, so an explicit release-channel
    citation ("as was announced during the trade-press briefing on ...") is a
    PERFECT within-pair discriminator. A raw arm ordering every pair correctly
    is consistent with reading that phrase and nothing else. R-2 masked the
    same phrases corpus-wide and average precision stayed at 1.000, but that
    is a different measurement: corpus-wide the generator's style carries the
    classes anyway, whereas within a pair the phrase is the one surface
    feature that differs. The masked rows are therefore the rows to read.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from freeze_lib import git_commit  # noqa: E402

from safedoc import schema  # noqa: E402
from safedoc.config import MANIFESTS, PROCESSED, SEED  # noqa: E402
from safedoc.eval import bootstrap as bs  # noqa: E402
from safedoc.eval import significance as sig  # noqa: E402
from safedoc.eval.bootstrap import N_RESAMPLES  # noqa: E402
from safedoc.eval.report import save_table  # noqa: E402
from safedoc.models.embed_mlp import SeedAveragedMLP, class_weights, encode  # noqa: E402
from safedoc.models.keyword import (  # noqa: E402
    ANY_MARKER_THRESHOLD,
    FIXED_THRESHOLD,
    AllPositive,
    KeywordRule,
)
from safedoc.models.splits import assert_disjoint, grouped_folds  # noqa: E402
from safedoc.models.tfidf_lr import build_model  # noqa: E402
from safedoc.text.entities import mask_release_channels  # noqa: E402

TRAIN_PARQUET = PROCESSED / "synthetic_train.parquet"
TEST_PARQUET = PROCESSED / "synthetic_test.parquet"

# why: 5 is `grouped_folds`' own default and the number every other
# cross-validated figure in this project uses, so the out-of-fold scores here
# are produced under the same fold scheme as the rest of the repo. It is not
# tuned, and there is nothing to tune it on: no metric here is read off the
# folds themselves.
N_FOLDS = 5

# why: 0.5 for the trained arms, matching scripts/59_synthetic_diagnostics.py,
# and NOT an RCPS threshold. F-5 forbids calibrating a threshold on synthetic
# paragraphs, so no certified operating point exists for this slice and none is
# invented here. It is used for ONE column -- the McNemar flag counts -- while
# the proportion-ordered-correctly and mean-difference columns, which carry the
# finding, are threshold-free.
TRAINED_THRESHOLD = 0.5

# why: the clustering unit for every bootstrap below. Twins come four to a
# document, so the document is the smallest unit whose draws are plausibly
# exchangeable, which is also what F-4 declares for the headline intervals.
# `group_id` (the company) is coarser still, and the manifest records a
# company-clustered interval beside each headline one as a robustness check.
CLUSTER_COLUMN = "doc_id"

# why: a twin pair holds exactly one positive and one negative member, so the
# prevalence of every row in this table is 0.5 by construction rather than
# measured. It is printed because a rate in a slice-level table is unreadable
# without the base rate beside it, and because 0.5 is itself the reason the
# chance level of `prop_correct` is 0.5.
PAIR_PREVALENCE = 0.5

PAIR_META_FIELDS = ("pair_id", "pair_role", "pair_direction", "pair_fact_id")


def _pair_frame(df: pd.DataFrame, *, slice_name: str) -> pd.DataFrame:
    """Lift the twin metadata out of `meta` and keep only paired rows.

    Args:
        df: A schema-conformant synthetic paragraph frame.
        slice_name: Name used in error messages and in the output table.

    Returns:
        The subset of `df` carrying a `pair_id`, with `pair_id`, `pair_role`,
        `pair_direction` and `pair_fact_id` added as columns.

    Raises:
        AssertionError: If any pair does not consist of exactly one
            `unreleased` member labelled 1 and one `released` member labelled
            0 inside a single `group_id` and a single `pair_direction`. The
            whole diagnostic rests on that structure, so it is checked rather
            than trusted.
    """
    # why: `meta` is a JSON STRING in the parquet, not a struct, and every row
    # carries the pair keys with a null value when it is not part of a pair.
    # Selecting on `pair_id.notna()` is therefore the membership test; there is
    # no separate flag column to read.
    meta = df["meta"].map(lambda s: json.loads(s) if isinstance(s, str) and s else {})
    out = df.copy()
    for field in PAIR_META_FIELDS:
        out[field] = meta.map(lambda m, f=field: m.get(f))
    out = out[out["pair_id"].notna()].copy()

    counts = out.groupby("pair_id").agg(
        n=("para_id", "size"),
        n_roles=("pair_role", "nunique"),
        n_groups=("group_id", "nunique"),
        n_directions=("pair_direction", "nunique"),
        label_sum=("label", lambda s: int(s.astype(int).sum())),
    )
    broken = counts[(counts.n != 2) | (counts.n_roles != 2) | (counts.n_groups != 1)
                    | (counts.n_directions != 1) | (counts.label_sum != 1)]
    if len(broken):
        raise AssertionError(
            f"{slice_name}: {len(broken)} malformed pair(s), e.g. "
            f"{broken.head(3).to_dict('index')}. A pair must be two rows, one "
            "per role, one group, one direction, exactly one positive."
        )
    return out


def _to_pairs(scored: pd.DataFrame) -> pd.DataFrame:
    """Pivot scored paragraph rows into one row per pair.

    Args:
        scored: Output of `_pair_frame` with a `score` column added.

    Returns:
        One row per `pair_id`: `score_unreleased`, `score_released`,
        `score_diff` (unreleased minus released), the shared `doc_id`,
        `group_id` and `pair_direction`, and `marker_on_unreleased` --
        `has_author_marker` on the unreleased member.
    """
    wide = scored.pivot(index="pair_id", columns="pair_role", values="score")
    keys = scored.groupby("pair_id").agg(
        doc_id=("doc_id", "first"),
        group_id=("group_id", "first"),
        pair_direction=("pair_direction", "first"),
    )
    # why: the twins hold topic, figures, company and entities constant but NOT
    # author-typed confidentiality markers: on the training slice 33 of 240
    # unreleased members carry one and 0 of 240 released members do. That
    # asymmetry is the only channel through which a keyword rule can order a
    # pair at all, so it is carried through to the table as its own stratum
    # rather than left for a reader to discover. Taken from the unreleased
    # member specifically, not from the pair, so the column means what its
    # name says even if a later generation puts markers on released members.
    keys["marker_on_unreleased"] = (
        scored[scored["pair_role"] == "unreleased"]
        .set_index("pair_id")["has_author_marker"].astype(bool))
    pairs = keys.join(wide.rename(columns={"unreleased": "score_unreleased",
                                           "released": "score_released"}))
    pairs["score_diff"] = pairs["score_unreleased"] - pairs["score_released"]
    return pairs.reset_index()


def _oof_scores(df: pd.DataFrame, builder, *, embeddings: np.ndarray | None = None,
                n_folds: int = N_FOLDS) -> np.ndarray:
    """Out-of-fold P(confidential) for every row, under group-disjoint folds.

    Args:
        df: The full training frame (paired and unpaired rows alike -- the
            unpaired rows are training signal, not scored output).
        builder: Zero-argument callable returning an unfitted estimator.
        embeddings: Pre-computed feature matrix for the embedding arm. None
            means the estimator is fitted on raw text.
        n_folds: Folds to use.

    Returns:
        float array of shape (len(df),): each row's score from the one fold in
        which it was held out.

    Raises:
        AssertionError: If a fold assignment splits a pair across folds.
        ValueError: From scikit-learn if a fold ends up single-class.
    """
    y = df["label"].astype(int).to_numpy()
    texts = df["text"].astype(str).tolist()
    folds = list(grouped_folds(df, n_splits=n_folds, seed=SEED))

    fold_of = np.full(len(df), -1, dtype=int)
    for i, (_, held_out) in enumerate(folds):
        fold_of[held_out] = i
    # why: this is the invariant the whole design depends on and it is checked
    # here rather than assumed from the grouping argument. Both members of a
    # pair share one `group_id` (synthetic groups are companies), and
    # `grouped_folds` keeps a group whole, so a pair cannot straddle a fold --
    # but if the group key ever changed, every within-pair difference would
    # silently become a comparison between a seen and an unseen member, which
    # looks like a strong result rather than like a bug.
    straddle = (pd.DataFrame({"pair_id": df["pair_id"].to_numpy(), "fold": fold_of})
                .dropna(subset=["pair_id"]).groupby("pair_id")["fold"].nunique())
    if (straddle != 1).any():
        raise AssertionError(
            f"{int((straddle != 1).sum())} pair(s) straddle a fold boundary; "
            "both members must share a group_id"
        )

    scores = np.full(len(df), np.nan)
    for train_idx, test_idx in folds:
        model = builder()
        if embeddings is None:
            model.fit([texts[i] for i in train_idx], y[train_idx])
            scores[test_idx] = model.predict_proba([texts[i] for i in test_idx])[:, 1]
        else:
            # why: `class_weights` is called with no `real_mask`. Every row in
            # this diagnostic is synthetic, so the real-paragraph
            # up-weighting has nothing to apply to; passing an all-False mask
            # would be the same computation with a misleading argument.
            model.fit(embeddings[train_idx], y[train_idx],
                      sample_weight=class_weights(y[train_idx]))
            scores[test_idx] = model.predict_proba(embeddings[test_idx])[:, 1]
    if np.isnan(scores).any():
        raise AssertionError("some rows were never held out; folds do not cover the frame")
    return scores


def _sign_test(n_correct: int, n_wrong: int) -> dict:
    """Exact two-sided binomial sign test on the non-tied pairs.

    Args:
        n_correct: Pairs where the unreleased member scored strictly higher.
        n_wrong: Pairs where the released member scored strictly higher.

    Returns:
        ``{"n_used", "p_value"}``. ``p_value`` is nan when every pair tied,
        because a test with no informative observations has no p-value and 1.0
        would read as a measured null.

    # why: ties are DROPPED rather than split, which is the standard sign test
    # and the conservative choice here: a tie is a model that did not
    # distinguish the two members, and crediting half of each tie to the
    # alternative would flatter exactly the arm that distinguishes nothing.
    # The cost is that `n_used` is the real sample size of this test and must
    # be read beside it -- for the keyword rule it collapses to the handful of
    # pairs that contain a marker at all.
    # why: this IS McNemar's test in its conditional-binomial form, applied to
    # score ordering instead of to hard predictions. `significance.mcnemar` is
    # called separately on the thresholded flags, so the table carries both
    # the threshold-free and the operating-point version of the same test.
    """
    n_used = int(n_correct + n_wrong)
    if n_used == 0:
        return {"n_used": 0, "p_value": float("nan")}
    return {"n_used": n_used,
            "p_value": float(binomtest(int(n_correct), n_used, 0.5).pvalue)}


def _paired_stats(pairs: pd.DataFrame, *, threshold: float, n_resamples: int,
                  cluster_column: str = CLUSTER_COLUMN) -> dict:
    """Every statistic the table reports for one arm on one stratum.

    Args:
        pairs: Pair-level frame from `_to_pairs`, already subset to the
            stratum.
        threshold: Score at or above which a member counts as flagged; used
            only for the McNemar columns.
        n_resamples: Bootstrap draws.
        cluster_column: Resampling unit for the bootstrap intervals.

    Returns:
        A flat dict of table cells: counts, `prop_correct` with both its
        intervals, the sign-test p-value, the mean within-pair difference with
        its paired bootstrap interval, and the McNemar counts and p-values at
        `threshold`.
    """
    n_pairs = len(pairs)
    diff = pairs["score_diff"].to_numpy(dtype=float)
    n_correct = int((diff > 0).sum())
    n_wrong = int((diff < 0).sum())
    n_tied = int((diff == 0).sum())

    # why: the denominator is ALL pairs, ties included, so `prop_correct` is
    # "the model got this pair the right way round" and nothing softer. The
    # sign test below uses the other convention; both are in the table.
    wilson_low, wilson_high = bs.wilson_interval(n_correct, n_pairs)

    prop_boot = bs.document_bootstrap(
        pairs, lambda d: float((d["score_diff"] > 0).mean()),
        doc_col=cluster_column, n_resamples=n_resamples, seed=SEED)
    # why: the paired bootstrap resamples WHOLE CLUSTERS of pair differences,
    # which is what makes it paired -- the two members of a pair are never
    # drawn apart, and `score_diff` has already collapsed the pair to one
    # number, so no between-pair variance enters the interval.
    mean_boot = bs.document_bootstrap(
        pairs, lambda d: float(d["score_diff"].mean()),
        doc_col=cluster_column, n_resamples=n_resamples, seed=SEED)

    sign = _sign_test(n_correct, n_wrong)

    # why: `significance.mcnemar` compares two sets of hard predictions
    # against a truth vector, so the paired outcome is encoded by handing it
    # the unreleased member's flag as model A, the released member's flag as
    # model B, and an all-ones truth vector. Then "A right, B wrong" is
    # exactly "flagged the unreleased member only" (b, the correct direction)
    # and "B right, A wrong" is "flagged the released member only" (c). This
    # reuses the project's own exact test and its mid-p variant rather than
    # re-deriving one.
    flags_unreleased = (pairs["score_unreleased"].to_numpy() >= threshold).astype(int)
    flags_released = (pairs["score_released"].to_numpy() >= threshold).astype(int)
    mc = sig.mcnemar(np.ones(n_pairs, dtype=int), flags_unreleased, flags_released)

    return {
        "n_pairs": n_pairs,
        "n_positive": n_pairs,
        "prevalence": PAIR_PREVALENCE,
        "n_correct": n_correct,
        "n_wrong": n_wrong,
        "n_tied": n_tied,
        "prop_correct": n_correct / n_pairs if n_pairs else float("nan"),
        "prop_correct_wilson_low": wilson_low,
        "prop_correct_wilson_high": wilson_high,
        "prop_correct_boot_low": prop_boot["low"],
        "prop_correct_boot_high": prop_boot["high"],
        "sign_test_n_used": sign["n_used"],
        "sign_test_p": sign["p_value"],
        "mean_score_diff": mean_boot["point"],
        "mean_score_diff_low": mean_boot["low"],
        "mean_score_diff_high": mean_boot["high"],
        "flag_threshold": threshold,
        "mcnemar_b_unreleased_only": mc["b"],
        "mcnemar_c_released_only": mc["c"],
        "mcnemar_p": mc["p_value"],
        "mcnemar_p_mid": mc["p_value_mid"],
        "mcnemar_underpowered": mc["underpowered"],
        "n_clusters": int(pairs[cluster_column].nunique()),
    }


def _strata(pairs: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """The stratum breakdowns, in table order.

    Args:
        pairs: Pair-level frame from `_to_pairs`.

    Returns:
        ``(stratum label, subframe)`` pairs: every pair, then the two
        `pair_direction` values, then whether the unreleased member carries an
        author-typed marker. Empty strata are dropped, which is what keeps the
        20-pair test slice from emitting rows with no observations.
    """
    out: list[tuple[str, pd.DataFrame]] = [("every pair", pairs)]
    for direction in sorted(pairs["pair_direction"].dropna().unique()):
        out.append((f"direction={direction}", pairs[pairs["pair_direction"] == direction]))
    for flag, label in ((True, "author marker on unreleased member"),
                        (False, "no author marker on unreleased member")):
        out.append((label, pairs[pairs["marker_on_unreleased"] == flag]))
    return [(name, frame) for name, frame in out if len(frame)]


def main() -> int:
    """Score both slices, write the table, write the manifest."""
    train = schema.read(TRAIN_PARQUET)
    test = schema.read(TEST_PARQUET)
    # why: the held-out synthetic slice is only a held-out slice if it shares
    # no company with the training frame. Checked here because this script
    # fits on all of `train` and scores `test` directly, which is precisely
    # the call site the guard exists for.
    assert_disjoint(train, test, names=("synthetic_train", "synthetic_test"))

    train_pairs_rows = _pair_frame(train, slice_name="synthetic_train")
    test_pairs_rows = _pair_frame(test, slice_name="synthetic_test")
    train = train.join(train_pairs_rows["pair_id"]).copy()
    print(f"{train_pairs_rows['pair_id'].nunique()} training pairs in "
          f"{train_pairs_rows['doc_id'].nunique()} documents and "
          f"{train_pairs_rows['group_id'].nunique()} companies; "
          f"{test_pairs_rows['pair_id'].nunique()} held-out pairs in "
          f"{test_pairs_rows['group_id'].nunique()} companies")

    y_train = train["label"].astype(int).to_numpy()
    train_texts = train["text"].astype(str).tolist()
    test_texts = test["text"].astype(str).tolist()
    # why: encode the FULL text list once and index rows out of it. The
    # embedding cache is keyed on the exact text list, so encoding a fold's
    # subset would miss the cache every time and re-run the encoder five
    # times over.
    emb_train = encode(train_texts)
    emb_test = encode(test_texts)

    # why: the masked control. See the module docstring -- the release-channel
    # citation separates every pair on its own, so the raw arms cannot
    # distinguish "reads release status" from "reads one phrase". Masking is
    # applied to the TRAINING text as well as the scored text, so the masked
    # arm never had the phrase available to learn from in the first place;
    # masking only at scoring time would measure a train/score mismatch
    # instead of a model.
    masked_train_texts = [mask_release_channels(t) for t in train_texts]
    masked_test_texts = [mask_release_channels(t) for t in test_texts]
    masked_train = train.assign(text=masked_train_texts)
    emb_masked_train = encode(masked_train_texts)
    emb_masked_test = encode(masked_test_texts)

    # --- out-of-fold scores on the 240 training pairs ----------------------
    oof = {
        # why: the keyword rule and the all-positive floor are scored IN
        # SAMPLE and that is exact, not a shortcut: neither fits anything
        # (`KeywordRule.fit` only compiles its pattern), so a fold has nothing
        # to leak. Same reasoning as `eval.shortcuts.keyword_only`.
        "keyword-rule": (KeywordRule().fit(train_texts)
                         .predict_proba(train_texts)[:, 1], ANY_MARKER_THRESHOLD),
        "all-positive (trivial floor)": (AllPositive().fit(train_texts)
                                         .predict_proba(train_texts)[:, 1],
                                         FIXED_THRESHOLD),
        "tfidf+lr [synthetic-only]":
            (_oof_scores(train, lambda: build_model(seed=SEED)), TRAINED_THRESHOLD),
        "tfidf+lr [release channels masked]":
            (_oof_scores(masked_train, lambda: build_model(seed=SEED)),
             TRAINED_THRESHOLD),
        "embed(minilm)+mlp [synthetic-only]":
            (_oof_scores(train, lambda: SeedAveragedMLP(seed=SEED),
                         embeddings=emb_train), TRAINED_THRESHOLD),
        "embed(minilm)+mlp [release channels masked]":
            (_oof_scores(masked_train, lambda: SeedAveragedMLP(seed=SEED),
                         embeddings=emb_masked_train), TRAINED_THRESHOLD),
    }

    # --- direct scores on the 20 held-out pairs ----------------------------
    tfidf = build_model(seed=SEED).fit(train_texts, y_train)
    tfidf_masked = build_model(seed=SEED).fit(masked_train_texts, y_train)
    mlp = SeedAveragedMLP(seed=SEED).fit(emb_train, y_train,
                                         sample_weight=class_weights(y_train))
    mlp_masked = SeedAveragedMLP(seed=SEED).fit(
        emb_masked_train, y_train, sample_weight=class_weights(y_train))
    direct = {
        "keyword-rule": (KeywordRule().fit(train_texts)
                         .predict_proba(test_texts)[:, 1], ANY_MARKER_THRESHOLD),
        "all-positive (trivial floor)": (AllPositive().fit(train_texts)
                                         .predict_proba(test_texts)[:, 1],
                                         FIXED_THRESHOLD),
        "tfidf+lr [synthetic-only]":
            (tfidf.predict_proba(test_texts)[:, 1], TRAINED_THRESHOLD),
        "tfidf+lr [release channels masked]":
            (tfidf_masked.predict_proba(masked_test_texts)[:, 1], TRAINED_THRESHOLD),
        "embed(minilm)+mlp [synthetic-only]":
            (mlp.predict_proba(emb_test)[:, 1], TRAINED_THRESHOLD),
        "embed(minilm)+mlp [release channels masked]":
            (mlp_masked.predict_proba(emb_masked_test)[:, 1], TRAINED_THRESHOLD),
    }

    rows: list[dict] = []
    robustness: list[dict] = []
    for slice_name, frame, pair_rows, scored_arms in (
        ("train_oof_synthetic", train, train_pairs_rows, oof),
        ("test_synthetic", test, test_pairs_rows, direct),
    ):
        by_para = pd.Series(np.arange(len(frame)), index=frame["para_id"].to_numpy())
        for model, (scores, threshold) in scored_arms.items():
            positions = by_para.loc[pair_rows["para_id"].to_numpy()].to_numpy()
            pairs = _to_pairs(pair_rows.assign(score=scores[positions]))
            for stratum, subset in _strata(pairs):
                rows.append({"slice": slice_name, "model": model, "stratum": stratum,
                             **_paired_stats(subset, threshold=threshold,
                                             n_resamples=N_RESAMPLES)})
            # why: the headline interval clusters on the document, per F-4, but
            # twin documents nest inside companies (60 documents in 40
            # companies on the training slice), so that interval is the
            # optimistic one. The company-clustered interval goes in the
            # manifest rather than the table: it is a robustness check on an
            # interval, not a second result, and putting it in the table would
            # invite someone to quote whichever is narrower.
            company = _paired_stats(pairs, threshold=threshold,
                                    n_resamples=N_RESAMPLES,
                                    cluster_column="group_id")
            robustness.append({
                "slice": slice_name, "model": model,
                "clustered_on": "group_id (company)",
                "n_clusters": company["n_clusters"],
                "prop_correct": company["prop_correct"],
                "prop_correct_low": company["prop_correct_boot_low"],
                "prop_correct_high": company["prop_correct_boot_high"],
                "mean_score_diff_low": company["mean_score_diff_low"],
                "mean_score_diff_high": company["mean_score_diff_high"],
            })

    table = pd.DataFrame(rows)
    save_table(
        table, "twin_diagnostic",
        caption=(
            "NOT IN THE PRE-DECLARED COMPARISON FAMILY. Twins were cut as a reported experiment in DECISIONS.md U-4 before the test set was unblinded, so this diagnostic was added afterwards and is DESCRIPTIVE ONLY: it carries no Holm correction, no significance claim, and must not be quoted as one of the five pre-declared comparisons. Paired within-pair diagnostic on the release-status minimal pairs. "
            "Each pair is one business fact written twice, unreleased (label 1) "
            "and released (label 0), with topic, figures, company and entities "
            "held constant; `prop_correct` is the fraction of pairs whose "
            "unreleased member scored strictly above its released twin -- "
            "chance is 0.5 for an arm that always breaks the tie, and ties "
            "count as failures, so a tie-heavy arm cannot reach 0.5 at all. "
            "`sign_test_p` is an exact two-sided binomial test on the non-tied "
            "pairs, so read `sign_test_n_used` beside it: the keyword rule's "
            "p-value conditions on the 38 of 240 training pairs where it "
            "produced any ordering, and 33 of those are the pairs whose "
            "unreleased member carries an author-typed marker. Training-slice "
            "scores are out-of-fold under group-disjoint folds; the 20 held-out "
            "pairs sit in 5 companies, so every interval on that slice is very "
            "wide. SYNTHETIC SLICE ONLY -- this does NOT transfer to real "
            "documents without separate evidence: DECISIONS.md R-2 measured "
            "these paragraphs as separable by generator style alone (AP 1.000 "
            "through every masking condition), so a twin result is evidence "
            "about the decision rule the model learned on generator text, not "
            "about real-world performance. READ THE MASKED ROWS: "
            "`mask_release_channels` alters 240 of 240 released members and 0 of "
            "240 unreleased members, so an explicit release-channel citation "
            "separates every pair by itself and a raw arm's 1.000 is consistent "
            "with reading that one phrase. Wilson intervals assume independent "
            "pairs; the bootstrap intervals resample documents, and the "
            "company-clustered versions are in "
            "data/manifests/twin_diagnostic.json. The twins hold the business "
            "fact constant but NOT author-typed markers (33 of 240 unreleased "
            "members carry one, 0 of 240 released members do), which is the "
            "only channel by which the keyword rule can order a pair -- hence "
            "the marker strata."
        ))

    shown = ["slice", "model", "stratum", "n_pairs", "n_correct", "n_tied",
             "prop_correct", "prop_correct_boot_low", "prop_correct_boot_high",
             "sign_test_n_used", "sign_test_p", "mean_score_diff"]
    print()
    print(table[table.stratum == "every pair"][shown].to_string(index=False))
    print()
    print(table[table.stratum != "every pair"][shown].to_string(index=False))

    # why: both asymmetries are recorded as counts, not as prose, because they
    # are the two channels that could produce a strong twin result without any
    # release-status understanding at all. A reader of the table has to be able
    # to check them without re-running anything.
    def _asymmetry(pair_rows: pd.DataFrame) -> dict:
        """Per-role counts of author markers and of release-channel cues."""
        out = {}
        for role in ("unreleased", "released"):
            rows = pair_rows[pair_rows["pair_role"] == role]
            texts = rows["text"].astype(str)
            out[role] = {
                "n": int(len(rows)),
                "author_marker": int(rows["has_author_marker"].sum()),
                "release_channel_cue": int(sum(mask_release_channels(t) != t
                                               for t in texts)),
            }
        return out

    asymmetry = {name: _asymmetry(rows)
                 for name, rows in (("synthetic_train", train_pairs_rows),
                                    ("synthetic_test", test_pairs_rows))}

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    manifest_path = MANIFESTS / "twin_diagnostic.json"
    manifest_path.write_text(json.dumps({
        "run_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "script": "scripts/61_twin_diagnostic.py",
        "question": ("does the model score the unreleased member of a "
                     "release-status minimal pair above its released twin?"),
        "scope_caveat": ("synthetic slice only; R-2 measured these paragraphs as "
                         "separable by generator style alone (AP 1.000), so this "
                         "is evidence about the learned decision rule, not about "
                         "real-document performance. test_real_internal is not "
                         "read by this script."),
        "inputs": {"train": str(TRAIN_PARQUET), "test": str(TEST_PARQUET)},
        "parameters": {
            "seed": SEED,
            "n_folds": N_FOLDS,
            "bootstrap_resamples": int(N_RESAMPLES),
            "cluster_column": CLUSTER_COLUMN,
            "trained_threshold": TRAINED_THRESHOLD,
            "keyword_threshold": ANY_MARKER_THRESHOLD,
            "fixed_threshold": FIXED_THRESHOLD,
            "encoder": "minilm",
            "masked_arms": ("safedoc.text.entities.mask_release_channels applied "
                            "to training AND scoring text"),
            "tie_convention": ("ties counted as failures in prop_correct, "
                               "excluded from the sign test"),
        },
        "row_counts": {
            "train_rows": int(len(train)),
            "train_pair_rows": int(len(train_pairs_rows)),
            "train_pairs": int(train_pairs_rows["pair_id"].nunique()),
            "train_pair_documents": int(train_pairs_rows["doc_id"].nunique()),
            "train_pair_companies": int(train_pairs_rows["group_id"].nunique()),
            "test_rows": int(len(test)),
            "test_pair_rows": int(len(test_pairs_rows)),
            "test_pairs": int(test_pairs_rows["pair_id"].nunique()),
            "test_pair_documents": int(test_pairs_rows["doc_id"].nunique()),
            "test_pair_companies": int(test_pairs_rows["group_id"].nunique()),
            "table_rows": int(len(table)),
        },
        "within_pair_cue_counts": asymmetry,
        "company_clustered_robustness": robustness,
        "tables_written": ["twin_diagnostic"],
    }, indent=2, default=str) + "\n")
    print(f"\nprovenance -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
