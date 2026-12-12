"""Comparing two models honestly on one small, clustered test set.

McNemar's test is the classical answer and the one a course will recognise,
and Dietterich's simulations left it standing as the one test with acceptable
Type I error when an algorithm can be run only once. But it assumes
independent pairs, and the statistics literature on clustered matched pairs
rules the pooled test out: positive within-cluster correlation shrinks its
standard error.

A simulation at this project's shape of data made the risk concrete. When each
model had its own document-level strengths, as a lexical and an embedding
model plausibly do, exact McNemar rejected a true null in roughly 11-27% of
runs at alpha = 0.05, while a document-level randomization test stayed near
3-5%.

So the primary test is the randomization test, with McNemar reported alongside
and its assumption stated.

What this module produces
-------------------------
Dicts and one DataFrame. It writes no files. Through
``scripts/55_training_mix.py`` it contributes
``results/tables/detectable_difference.{csv,md}`` -- the
``minimum_detectable_difference`` output, which is the source of the R-10
figures in ``docs/DECISIONS.md``.

What it reads
-------------
Arrays and DataFrames handed in. ``intraclass_correlation`` expects a frame
with a 0/1 ``correct`` column and a document key, which the caller builds from
the fitted model's own per-paragraph outcomes.

Who calls it
------------
``scripts/55_training_mix.py``, for ``intraclass_correlation`` and
``minimum_detectable_difference`` ONLY. ``tests/test_eval_statistics.py``
covers everything else.

# why: SUPERSEDED 2026-12-11. This block previously read "NO PRODUCTION
# SCRIPT COMPUTES A P-VALUE ... there is no Holm-adjusted p-value for the five
# pre-declared comparisons, so any sentence of the form 'significantly better'
# is unsupported". That was true when written and is now false in both
# directions, which is why it is corrected rather than deleted: a report author
# reading it would either hedge a claim that IS now supported, or fail to
# notice the support exists. scripts/55_training_mix.py:1140-1227 runs the
# randomization test, McNemar, the paired-difference bootstrap and the Holm
# correction, and publishes results/tables/significance_tests.csv,
# holm_correction.csv and ap_difference_paired.csv. The Holm family is the five
# pre-declared comparisons, with the two uncomputable ones entered at p = 1.0
# so m stays 5.
#
# why: this is also the reason PRE_DECLARED_COMPARISONS is unreferenced in
# code -- see its own note.

Decisions baked in
------------------
* **The document is the exchangeable unit** in every test here, matching the
  bootstrap's resampling unit (F-4).
* **Primary: document-level approximate randomization. Secondary: McNemar,
  with its independence assumption stated in its own output.**
* **Holm, not Bonferroni, over exactly five pre-declared comparisons**, one
  metric (F2 at the frozen threshold), one slice (real internal).
* **Hard predictions are permuted, never scores**, because swapping raw
  scores between differently-scaled models is not well defined. The
  AP-difference case goes through ``paired_document_bootstrap_difference``
  instead.
* **A non-significant result at this size means "not distinguishable", never
  "equivalent"** -- see the power floor in ``mcnemar`` and the arithmetic in
  ``minimum_detectable_difference``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

N_PERMUTATIONS = 9_999
"""SciPy's default for ``permutation_test`` and ``bootstrap``, and the figure
written into the protocol before the test set was touched (F-4).

# why: 9,999 and not 10,000, and the odd number is the point. The add-one
# correction in ``document_randomization_test`` divides by
# ``n_permutations + 1``, so 9,999 gives p-values on clean 1/10,000
# boundaries with a floor of exactly 0.0001. Hesterberg puts ~15,000 as the
# count needed for a p-value within 10% of its true value at 95% probability,
# so this is the routine-use figure rather than the precise one; Yeh used
# 2^20 shuffles and Berg-Kirkpatrick et al. 10^6.
#
# why: this is an APPROXIMATE randomization test, which is what makes a
# sampled count legitimate at all -- an exact test would need all 2^n_docs
# sign-flips, i.e. about 10^15 at 50 documents.
"""

PRE_DECLARED_COMPARISONS = (
    "embedding_vs_tfidf",
    "fusion_vs_best_single",
    "mixed_vs_synthetic_only_training",
    "bge_small_vs_minilm",
    "tfidf_vs_keyword_rule",
)
"""Declared before the test set is unblinded.

Five comparisons, one metric (F2 at the frozen threshold), one slice (real
internal). Everything else is exploratory and is reported with intervals but
no significance claim. Holm's correction is applied across exactly these.

# why: this tuple is DOCUMENTATION, not a control. Nothing reads it --
# `holm_correction` takes whatever dict of p-values it is handed and corrects
# across those, without checking the keys against this tuple. The family size
# `m` is therefore `len(p_values)`, so passing four comparisons corrects as
# if four had been declared and quietly inflates every adjusted p-value's
# significance. Pass all five, or state the departure.
#
# why: the five are not all runnable as written. `fusion_vs_best_single`
# names a late-fusion model that was built, never wired to a caller, and
# REMOVED as dead code on 2026-12-09 (R-42); `bge_small_vs_minilm` is the
# encoder swap that E-2 records as unmeasured. Declaring a comparison before
# unblinding is correct practice; a reader should know that two of the five
# were never carried out rather than inferring they failed.
#
# why: this tuple KEEPS both entries even though neither ran and one no
# longer has code behind it. It is a pre-registration, not an index of the
# codebase: shortening it after unblinding would turn "we declared five and
# ran three" into "we declared three", which is the precise thing
# pre-declaration exists to prevent.
"""


def document_randomization_test(
    df: pd.DataFrame,
    *,
    metric_fn,
    model_a: str = "pred_a",
    model_b: str = "pred_b",
    doc_col: str = "doc_id",
    n_permutations: int = N_PERMUTATIONS,
    seed: int = 441,
) -> dict:
    """Yeh's approximate randomization with the document as exchangeable unit.

    Under the null that the two models are equivalent, swapping both models'
    predictions for a whole document leaves the distribution unchanged. We swap
    whole documents at random, recompute the metric difference each time, and
    read off how often the shuffled difference is at least as extreme as the
    observed one.

    Hard predictions are swapped, not scores: swapping raw scores from
    differently-scaled models is not well defined. For differences in average
    precision, use a paired document bootstrap instead.

    No source prescribes exactly this for paragraph classifiers; it is an
    adaptation, and the report says so.

    Args:
        df: Needs `doc_col`, ``label``, and both prediction columns.
        metric_fn: Called as ``metric_fn(predictions, labels)`` -- note the
            PREDICTION comes first, the opposite of scikit-learn's
            ``(y_true, y_pred)`` order. Passing a sklearn metric directly
            computes the metric with the arguments reversed, which is silently
            wrong for recall/precision and silently harmless for accuracy.
        model_a: Column of hard 0/1 predictions for model A.
        model_b: Column of hard 0/1 predictions for model B.
        doc_col: The exchangeable unit.
        n_permutations: Sign-flips drawn. See `N_PERMUTATIONS`.
        seed: Fixed.

    Returns:
        ``observed_difference`` (A minus B), ``p_value``, ``n_permutations``,
        ``n_documents`` and a ``test`` label for the table.

    Raises:
        KeyError: if a named column is absent.

    # why: TWO-SIDED, via `abs(diff) >= abs(observed)`. The pre-declared
    # comparisons do not predict a direction -- "is the embedding model
    # different from TF-IDF", not "better" -- and a one-sided test chosen
    # after seeing which way the difference fell would be the classic way to
    # halve a p-value for free.
    #
    # why: cost is O(n_permutations * n_documents) metric evaluations with a
    # Python-level inner loop over documents, so roughly 10,000 * 50 mask
    # applications per comparison. Slow but run at most five times, which is
    # why it was not optimised the way bootstrap.document_bootstrap was.
    """
    rng = np.random.default_rng(seed)
    docs = df[doc_col].unique()

    observed = metric_fn(df[model_a], df["label"]) - metric_fn(df[model_b], df["label"])

    a = df[model_a].to_numpy().copy()
    b = df[model_b].to_numpy().copy()
    doc_index = {d: (df[doc_col].to_numpy() == d) for d in docs}

    at_least_as_extreme = 0
    for _ in range(n_permutations):
        # why: an independent fair coin PER DOCUMENT, not a shuffle of the
        # document list. This is the sign-flip permutation the null allows:
        # if the two models are equivalent, exchanging their predictions on
        # any subset of documents leaves the joint distribution unchanged.
        # Permuting the document order instead would test a different and
        # wrong null, and would break the pairing that makes the test
        # sensitive at this sample size.
        swap = rng.random(len(docs)) < 0.5
        pa, pb = a.copy(), b.copy()
        for d, do_swap in zip(docs, swap, strict=True):
            if do_swap:
                mask = doc_index[d]
                pa[mask], pb[mask] = b[mask], a[mask]
        diff = metric_fn(pa, df["label"]) - metric_fn(pb, df["label"])
        if abs(diff) >= abs(observed):
            at_least_as_extreme += 1

    # Add-one correction: a permutation p-value is never exactly zero.
    # why: this is Phipson & Smyth (2010), and it is what SciPy's
    # `permutation_test` does too -- the observed arrangement is itself one
    # valid permutation, so it belongs in both numerator and denominator.
    # Without it a sampled test can report p = 0, which is not a probability
    # any finite number of draws can establish. The floor here is
    # 1/10,000 = 0.0001; report "p < 0.0001", never "p = 0".
    p_value = (at_least_as_extreme + 1) / (n_permutations + 1)
    return {
        "observed_difference": float(observed),
        "p_value": float(p_value),
        "n_permutations": int(n_permutations),
        "n_documents": int(len(docs)),
        "test": "document-level approximate randomization",
    }


def mcnemar(y_true, pred_a, pred_b, *, mid_p: bool = True) -> dict:
    """Exact McNemar on discordant pairs, with the mid-p variant.

    Reported as a secondary check only. The mid-p variant came out of a
    9,595-scenario comparison as the best-behaved option.

    Note the power floor: the exact test cannot reach p < 0.05 with fewer than
    six discordant pairs, and needs about 30 discordant pairs split three to
    one for 80% power. On 150 positives that leaves recall differences under
    roughly eight points undetectable. A non-significant result at this size
    means "not distinguishable", never "equivalent".

    Args:
        y_true: 0/1 labels.
        pred_a: Model A's hard 0/1 predictions.
        pred_b: Model B's hard 0/1 predictions.
        mid_p: Compute the mid-p variant as well. When False,
            ``p_value_mid`` is returned equal to the exact p-value rather
            than omitted.

    Returns:
        ``b`` (A right, B wrong), ``c`` (B right, A wrong),
        ``n_discordant``, ``p_value`` (exact), ``p_value_mid``,
        ``underpowered``, and a ``note`` carrying the independence caveat
        into any table built from this dict. With no discordant pairs, both
        p-values are 1.0 and ``underpowered`` is True.

    # why: the exact test is reported as the primary of the two even though
    # Fagerland et al. advise against it in every situation -- it is what the
    # course and Dietterich name, so it is the recognisable number. The mid-p
    # variant is reported beside it as the better-behaved one (it never
    # exceeded the nominal level across their 9,595 scenarios, maximum 4.95%,
    # against the exact test's barely-3% conservatism and poor power).
    #
    # why: a nuance on mid-p worth keeping. Its size CONDITIONAL on a fixed
    # discordant total can exceed 5% -- computed at 6.5% with 50 discordant
    # pairs and 5.7% with 100 -- because Fagerland et al.'s "never violated"
    # result is unconditional over their scenarios. That is the reason both
    # p-values are returned rather than just the better one.
    #
    # why: the `note` field is part of the contract, not a comment. It is the
    # mechanism that keeps the independence assumption attached to the number
    # when the dict becomes a table row -- the same pattern
    # `agreement_report` uses with `caveat`.
    """
    y_true = np.asarray(y_true).astype(int)
    a_ok = np.asarray(pred_a).astype(int) == y_true
    b_ok = np.asarray(pred_b).astype(int) == y_true

    b_count = int((a_ok & ~b_ok).sum())   # a right, b wrong
    c_count = int((~a_ok & b_ok).sum())   # b right, a wrong
    n_disc = b_count + c_count

    if n_disc == 0:
        return {"b": 0, "c": 0, "n_discordant": 0, "p_value": 1.0,
                "p_value_mid": 1.0, "underpowered": True,
                "note": "no discordant pairs"}

    # why: `min(b, c)` and p=0.5. Conditional on the discordant total, each
    # discordant pair is a fair coin under the null, so McNemar reduces to an
    # exact binomial sign test on the smaller count. The concordant pairs
    # carry no information about which model is better and are correctly
    # discarded -- which is also where the power floor comes from.
    k = min(b_count, c_count)
    p_exact = float(binomtest(k, n_disc, 0.5).pvalue)

    p_mid = p_exact
    if mid_p:
        from scipy.stats import binom
        point = float(binom.pmf(k, n_disc, 0.5))
        # why: subtracting a FULL pmf from the two-sided exact p-value is
        # correct, and looks like an off-by-two. Mid-p is defined as the
        # one-sided p minus HALF the observed point mass, doubled:
        # 2*(cdf(k) - pmf(k)/2) = 2*cdf(k) - pmf(k). Since binomtest's
        # two-sided p at p=0.5 is exactly 2*cdf(k) here, one whole pmf is the
        # right amount to remove. Verified against the research note's
        # formula `2*binom.cdf(k,n,0.5) - binom.pmf(k,n,0.5)`.
        #
        # why: clamped at 0.0 because the subtraction can go negative when
        # the exact p-value saturates at 1.0 (a near-even discordant split),
        # and a negative p-value in a results table is worse than a
        # conservative one.
        p_mid = max(p_exact - point, 0.0)

    return {
        "b": b_count,
        "c": c_count,
        "n_discordant": n_disc,
        "p_value": p_exact,
        "p_value_mid": p_mid,
        # why: 6 is not a convention, it is the exact power floor. With an
        # all-one-way split, 5 discordant pairs give exact p = 0.0625 and 6
        # give 0.031 -- so below six pairs the exact test CANNOT reach 0.05
        # however lopsided the result, and a non-significant p-value says
        # nothing at all. After a Holm first step the bar rises further: at
        # alpha = 0.0083 for six tests, at least 8 one-way pairs are needed.
        "underpowered": n_disc < 6,
        "note": "assumes independent paragraphs; paragraphs cluster in documents",
    }


def holm_correction(p_values: dict[str, float], *, alpha: float = 0.05) -> pd.DataFrame:
    """Holm's step-down correction over the pre-declared comparisons.

    Holm rather than Bonferroni-only because it is uniformly more powerful, and
    it stays valid under any dependence among the tests, which matters because
    these comparisons share a test set.

    Args:
        p_values: ``comparison name -> raw p-value``. The family size is
            ``len(p_values)``, so this dict defines the family -- see
            `PRE_DECLARED_COMPARISONS`, which is NOT consulted.
        alpha: Family-wise error rate.

    Returns:
        One row per comparison, ordered by raw p-value ascending:
        ``comparison``, ``p_raw``, ``holm_threshold`` (the step's uncorrected
        cutoff, for showing the working), ``p_adjusted``, ``significant``.

    # why: Holm over Hochberg as well as over Bonferroni. Hochberg's step-up
    # procedure is more powerful still but needs an assumption about
    # dependence among the tests; Holm needs none, and these five comparisons
    # share one test set and one metric, so their p-values are strongly and
    # unmodellably dependent.
    #
    # why: step-DOWN, from the smallest p-value upwards, which is why the
    # sort is ascending and the multiplier `m - rank` shrinks as it goes.
    # Bonferroni would multiply every p-value by m; Holm only does that to
    # the smallest.
    #
    # why: the `significant` column applies `alpha` to the ADJUSTED p-value,
    # not `holm_threshold` to the raw one. The two are equivalent for a
    # proper step-down sequence and the adjusted form composes better -- it
    # survives being read out of a CSV without alpha alongside.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    rows, previous = [], 0.0
    for rank, (name, p) in enumerate(items):
        threshold = alpha / (m - rank)
        # why: `max(previous, ...)` enforces monotonicity, and it is the part
        # of Holm people leave out. Raw p-values multiplied by a shrinking
        # factor can come out DECREASING down the sequence; carrying the
        # running maximum forward is what makes the adjusted values a valid
        # step-down procedure, and without it a later comparison could be
        # declared significant while an earlier, smaller one was not.
        adjusted = max(previous, min(1.0, p * (m - rank)))
        previous = adjusted
        rows.append({
            "comparison": name,
            "p_raw": float(p),
            "holm_threshold": float(threshold),
            "p_adjusted": float(adjusted),
            "significant": bool(adjusted <= alpha),
        })
    return pd.DataFrame(rows)


def paired_document_bootstrap_difference(
    df: pd.DataFrame, statistic, *, doc_col: str = "doc_id",
    n_resamples: int = 10_000, seed: int = 441,
) -> dict:
    """Interval for a difference between two models, resampling documents.

    Used where the randomization test does not apply — differences in average
    precision, where the two models' scores are on different scales.

    Args:
        df: One frame holding BOTH models' scores, so the same resampled
            documents are scored for both -- that pairing is what makes the
            interval on the difference much narrower than two separate
            intervals would suggest.
        statistic: Takes the frame and returns the DIFFERENCE directly, e.g.
            ``AP(model_a) - AP(model_b)``. It must read both models' columns
            itself; this function does not know which they are.
        doc_col: The resampling unit.
        n_resamples: Draws.
        seed: Fixed.

    Returns:
        ``observed_difference``, ``low``, ``high``, ``excludes_zero`` and
        ``n_resamples`` (the number of VALID draws, not the number requested
        -- the key name is misleading, so compare it against the argument you
        passed before reading the interval).

    Raises:
        TypeError: from ``np.isfinite`` if `statistic` returns None rather
            than ``nan`` for an undefined resample.

    # why: `excludes_zero` is the reportable conclusion, and it is deliberately
    # not called "significant". A paired bootstrap interval that excludes zero
    # supports "the difference is distinguishable from zero at this
    # confidence"; it carries no Holm correction and is not one of the five
    # pre-declared tests. Do not relabel it in a table.
    #
    # why: 10,000 is written as a literal here rather than referencing
    # bootstrap.N_RESAMPLES, so the two can drift apart. They currently agree.
    #
    # why: the percentile pair is hard-coded at [2.5, 97.5], so unlike
    # bootstrap.document_bootstrap this function has NO confidence parameter
    # -- it is 95% only.
    """
    rng = np.random.default_rng(seed)
    docs = df[doc_col].unique()
    by_doc = {d: g for d, g in df.groupby(doc_col)}

    observed = statistic(df)
    draws = []
    for _ in range(n_resamples):
        # why: this is the slow pd.concat pattern that
        # bootstrap.document_bootstrap was deliberately rewritten to avoid --
        # it rebuilds a DataFrame on every one of 10,000 draws, which was
        # measured there at minutes per metric. It survives here because this
        # function runs at most a handful of times on AP differences, not
        # once per metric per slice. If it ever becomes a bottleneck, the
        # positional-take approach in bootstrap.py is the fix.
        chosen = rng.choice(docs, size=len(docs), replace=True)
        resample = pd.concat([by_doc[d] for d in chosen], ignore_index=True)
        value = statistic(resample)
        if np.isfinite(value):
            draws.append(float(value))

    low, high = np.percentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan)
    return {
        "observed_difference": float(observed),
        "low": float(low),
        "high": float(high),
        "excludes_zero": bool(draws and (low > 0 or high < 0)),
        "n_resamples": len(draws),
    }


def intraclass_correlation(df: pd.DataFrame, *, doc_col: str = "doc_id",
                           outcome_col: str = "correct") -> float:
    """One-way ANOVA estimate of the intra-document correlation of outcomes.

    Measured from the data rather than assumed. It is the quantity that
    decides how much smaller the effective sample size is than the paragraph
    count, so guessing it would undermine every interval in the report.

    Args:
        df: Needs `doc_col` and `outcome_col`.
        doc_col: The cluster key.
        outcome_col: A 0/1 per-paragraph outcome. The caller builds this from
            the FITTED MODEL's own correctness
            (``(pred == label).astype(int)``), so the ICC measures
            correlation of model OUTCOMES within a document, not correlation
            of labels. That is the right quantity for inflating the variance
            of a performance metric.

    Returns:
        The ICC, clipped to [0, 1]. Returns 0.0 -- not ``nan`` -- for fewer
        than two clusters, degenerate degrees of freedom, or zero
        within-cluster variance.

    # why: one-way ANOVA (ANOVA(1) estimator) rather than a mixed model.
    # statsmodels is not installed in this project's environment, so a
    # variance-components fit was unavailable; the ANOVA estimator needs only
    # NumPy and is the standard choice for a binary outcome in unequal
    # clusters.
    #
    # why: clipping to [0, 1] hides a real signal. The ANOVA estimator is
    # genuinely negative when within-cluster variance exceeds between-cluster
    # variance, which means less clustering than independence would give. The
    # clip is conservative for this project's purpose -- a negative ICC would
    # SHRINK the variance inflation factor below 1 and widen the effective n
    # beyond the paragraph count, which is not a claim worth making -- but it
    # means a 0.0 here is ambiguous between "no clustering" and "fewer than
    # two clusters" and "negative estimate". Check the cluster count
    # separately.
    #
    # why: SUPERSEDED -- 0.631 came from a selector bug that always returned
    # the all-positive baseline, so it described a constant predictor's
    # correctness pattern. SUPERSEDED AGAIN: 0.278 was itself struck as the wrong unit (DECISIONS.md R-10). The current figures are ICC 0.026 on the matching unit and an EMPIRICAL design effect of 2.23 (effective n 168, required recall 0.938), which is what the report quotes. Documents do
    # succeed and fail together, but less strongly than that figure implied.
    #
    # why: R-16 flags a second problem this function cannot fix from inside.
    # The caller computes this ICC over overall correctness on all 1,100
    # paragraphs, then combines it with a cluster size and an n counted in
    # POSITIVES. Three units in one formula. For inflating the variance of
    # RECALL the quantity needed is the ICC of the recall indicator among the
    # positives only. Unresolved; do not quote the effective n as exact.
    """
    groups = [g[outcome_col].astype(float).to_numpy() for _, g in df.groupby(doc_col)]
    groups = [g for g in groups if len(g) > 0]
    k = len(groups)
    if k < 2:
        return 0.0

    n_total = sum(len(g) for g in groups)
    grand_mean = float(np.concatenate(groups).mean())

    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_within = sum(((g - g.mean()) ** 2).sum() for g in groups)

    df_between, df_within = k - 1, n_total - k
    if df_between <= 0 or df_within <= 0:
        return 0.0

    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    if ms_within <= 0:
        return 0.0

    # n0 corrects for unequal cluster sizes.
    # why: n0 is the standard "average cluster size" of the ANOVA estimator,
    # and it is NOT the arithmetic mean -- it discounts the largest clusters.
    # It matters here because document sizes are very uneven (a handful of
    # documents carry most paragraphs; see scripts/40_label_real.py:select).
    # Substituting n_total/k would overstate the effective cluster size and
    # bias the ICC, and through it every effective-n figure in the report.
    sizes = np.array([len(g) for g in groups], dtype=float)
    n0 = (n_total - (sizes**2).sum() / n_total) / (k - 1)
    icc = (ms_between - ms_within) / (ms_between + (n0 - 1) * ms_within)
    return float(np.clip(icc, 0.0, 1.0))


def effective_sample_size(n: int, *, mean_cluster_size: float, icc: float) -> float:
    """Shrink n by the design effect from clustering.

    VIF = 1 + (m - 1) * rho, the standard design effect for clustered
    proportions. At five positives per document and rho = 0.3 the variance
    inflation factor is 2.2, so 150 positives carry the information of about
    68 independent ones.

    Args:
        n: Raw count, usually the positive paragraph count.
        mean_cluster_size: Mean units per document. For a RECALL question
            this is positives per document, not paragraphs per document --
            passing the larger number inflates the design effect and
            understates effective n.
        icc: The measured intra-document correlation, from
            `intraclass_correlation`.

    Returns:
        ``n / VIF``, a float, not rounded to an integer. Both
        `mean_cluster_size` and `icc` are floored at their no-effect values,
        so a negative ICC or a sub-1 cluster size cannot inflate n above `n`.

    # why: SUPERSEDED (1.78 positives per document, VIF 1.49, effective n 187
    # from 280). Current measurement on the frozen slice: 376 positives across
    # 173 positive-bearing documents.
    #
    # why: this function takes an ARITHMETIC mean cluster size, which is wrong
    # for unequal clusters -- the design effect needs the Kish mean
    # sum(m^2)/sum(m). Positives per document are heavily skewed here (max 25),
    # so the two differ by a factor of 3.5: arithmetic 2.17 against Kish 7.53.
    #
    # why: do NOT fix that by passing the Kish mean with the ICC this module
    # currently receives. That corrects one unit mismatch and keeps another --
    # the ICC is measured over overall correctness on all 1,100 paragraphs,
    # while m and n are counted in positives. On the matching unit (positives
    # caught or missed, clustered by document) the ICC now measures exactly
    # 0.000, so this function returns a variance inflation of 1.000 -- no
    # clustering penalty whatsoever. That is not a finding that the documents
    # are independent; it is a sign the single-parameter ANOVA model does not
    # fit this dependence structure at all, which is a stronger version of the
    # same objection rather than a weaker one.
    #
    # why: take the design effect from the interval the report publishes
    # instead. Document-bootstrap recall 0.862 [0.806, 0.917] has half-width
    # 0.0555. The DENOMINATOR IS THE HALF-WIDTH AT THE OBSERVED p-hat, 1.96 *
    # sqrt(0.862 * 0.138 / 376) = 0.0349, giving (0.0555/0.0349)^2 = 2.56,
    # effective n 147, required measured recall 0.941 to certify 0.90. That is
    # the figure to quote. R-16.
    #
    # why: NOT the 0.0306 in `wilson_half_width_at_target` in the same CSV row.
    # That is computed at p = 0.90, the target, and dividing by it gives 3.29
    # and an effective n of 114 -- a different quantity that this comment
    # previously named as the denominator. Corrected 2026-12-11 after an
    # external review could not reproduce 2.56 from the stated arithmetic; rule
    # 6 requires the derivation a reader can follow to be the one that produced
    # the number. (The implementation at scripts/55_training_mix.py:1287 is also
    # misnamed `wilson_hw`: the formula there is Wald, which differs from Wilson
    # by 4e-05 at these values and so is numerically harmless but wrongly
    # labelled in the one place a reader checks the arithmetic.)
    #
    # why: these figures are RESULTS, so R-47's clause does not apply and they
    # are updated rather than dated-and-kept. They were refreshed from the
    # final run (2026-12-10, commit 593e31d, code_dirty false) after R-39
    # moved every operating point; the previous values (ICC 0.026, design
    # effect 2.23, effective n 168, recall 0.894) are superseded, not
    # historical evidence for a choice.
    #
    # why: the round-robin labelling rule (R-3) spread the budget across
    # documents instead of labelling a few long ones exhaustively, which kept
    # positives per document low. Concentrating the sample would have cost
    # about 60 effective positives.
    """
    vif = 1.0 + max(mean_cluster_size - 1.0, 0.0) * max(icc, 0.0)
    return float(n / vif) if vif > 0 else float(n)


def minimum_detectable_difference(
    n_positives: int,
    *,
    mean_cluster_size: float = 1.0,
    icc: float = 0.0,
    target: float = 0.90,
) -> dict:
    """What this test set can and cannot show, before anyone over-reads it.

    Call this with the MEASURED clustering, not the raw positive count.
    Paragraphs of one document succeed and fail together, so the raw count
    overstates the information available and every comparison in the results
    table would otherwise understate its own floor.

    The arithmetic is one-way. To claim recall >= `target` at one-sided 95%
    confidence on 150 independent positives you need 142 of them, a measured
    recall of 0.947. At five positives per document with rho = 0.3 the
    effective n falls to about 68 and the requirement rises to 0.971. Across
    the whole plausible range of rho, a slice of this size cannot certify
    0.90: it can detect a major failure, but it cannot confirm success.

    The reportable consequence is that the headline is a MEASUREMENT, not a
    certification, and should be written as one.

    Args:
        n_positives: Raw positive count on the slice.
        mean_cluster_size: Positives per document, MEASURED. Default 1.0
            means "no clustering", which is the wrong answer for this
            project -- calling it with the default silently reproduces the
            independence arithmetic the whole module exists to replace.
        icc: Measured ICC. Default 0.0, same warning.
        target: The recall floor to test certifiability against.

    Returns:
        A dict of the inputs plus ``variance_inflation_factor``,
        ``effective_n`` (rounded to 1dp), ``wilson_half_width_at_target``,
        ``required_recall_to_certify`` (None when no count clears the bound),
        ``can_certify_target``, and an ``interpretation`` sentence for the
        report. Written to
        ``results/tables/detectable_difference.{csv,md}``.

    # why: this is the only function in the module whose output reached the
    # report, and the figures in R-10 come from it.
    #
    # why: `can_certify_target` compares the REQUIRED measured recall against
    # the target -- it asks "is the bar at or below the target itself", i.e.
    # could a model that exactly achieves the target certify it. It does not
    # look at any model's actual recall. R-10: required 0.941 against a
    # target of 0.90, so False, and the best arm measured 0.921.
    #
    # why: the arithmetic is one-way on purpose. It can say a slice CANNOT
    # certify a floor; it cannot say a slice can, because clearing the
    # finite-sample bar says nothing about the distribution shift from
    # consulting/pharma training text to tech test text (U-1), which no
    # interval here models.
    """
    from safedoc.eval.bootstrap import wilson_interval

    n_eff = effective_sample_size(n_positives, mean_cluster_size=mean_cluster_size, icc=icc)
    n_eff_int = max(int(round(n_eff)), 1)

    low, high = wilson_interval(int(round(target * n_eff_int)), n_eff_int)
    half_width = (high - low) / 2

    # Smallest observed recall whose one-sided lower bound clears the target.
    # why: the Wilson interval is computed on the EFFECTIVE n, not the raw
    # positive count. That is the whole trick of this function -- it reuses
    # the independence-assuming interval but feeds it the clustering-shrunk
    # sample size, which is the cheap way to get a clustered bound without a
    # second bootstrap. It is an approximation: it discounts the sample size
    # but keeps Wilson's shape.
    required = None
    for k in range(n_eff_int, -1, -1):
        # why: confidence=0.90 gives a ONE-SIDED 95% lower bound, because a
        # two-sided 90% interval puts 5% in each tail. Certification is a
        # one-sided question -- "is recall at least 0.90" -- so passing 0.95
        # here would be a one-sided 97.5% bound and would overstate the
        # requirement.
        if wilson_interval(k, n_eff_int, confidence=0.90)[0] >= target:
            required = k
        else:
            # why: the early break is safe because the Wilson lower bound is
            # monotone in k at fixed n -- once a count fails, every smaller
            # count fails. Scanning downwards and stopping at the first
            # failure therefore leaves `required` holding the SMALLEST
            # qualifying count, which is the bar a measurement has to clear.
            break

    return {
        "n_positives": int(n_positives),
        "mean_cluster_size": float(mean_cluster_size),
        "icc": float(icc),
        "variance_inflation_factor": float(
            1.0 + max(mean_cluster_size - 1.0, 0.0) * max(icc, 0.0)
        ),
        "effective_n": round(n_eff, 1),
        "wilson_half_width_at_target": float(half_width),
        "required_recall_to_certify": (
            float(required / n_eff_int) if required is not None else None
        ),
        "can_certify_target": bool(required is not None and required / n_eff_int <= target),
        "interpretation": (
            "MEASUREMENT, not certification: report the point estimate with its "
            "document-level interval and say the slice cannot establish the "
            f"{target:g} floor at conventional confidence."
        ),
    }
