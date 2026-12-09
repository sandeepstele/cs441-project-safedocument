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
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

N_PERMUTATIONS = 9_999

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
    """
    rng = np.random.default_rng(seed)
    docs = df[doc_col].unique()

    observed = metric_fn(df[model_a], df["label"]) - metric_fn(df[model_b], df["label"])

    a = df[model_a].to_numpy().copy()
    b = df[model_b].to_numpy().copy()
    doc_index = {d: (df[doc_col].to_numpy() == d) for d in docs}

    at_least_as_extreme = 0
    for _ in range(n_permutations):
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

    k = min(b_count, c_count)
    p_exact = float(binomtest(k, n_disc, 0.5).pvalue)

    p_mid = p_exact
    if mid_p:
        from scipy.stats import binom
        point = float(binom.pmf(k, n_disc, 0.5))
        p_mid = max(p_exact - point, 0.0)

    return {
        "b": b_count,
        "c": c_count,
        "n_discordant": n_disc,
        "p_value": p_exact,
        "p_value_mid": p_mid,
        "underpowered": n_disc < 6,
        "note": "assumes independent paragraphs; paragraphs cluster in documents",
    }


def holm_correction(p_values: dict[str, float], *, alpha: float = 0.05) -> pd.DataFrame:
    """Holm's step-down correction over the pre-declared comparisons.

    Holm rather than Bonferroni-only because it is uniformly more powerful, and
    it stays valid under any dependence among the tests, which matters because
    these comparisons share a test set.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    rows, previous = [], 0.0
    for rank, (name, p) in enumerate(items):
        threshold = alpha / (m - rank)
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
    """
    rng = np.random.default_rng(seed)
    docs = df[doc_col].unique()
    by_doc = {d: g for d, g in df.groupby(doc_col)}

    observed = statistic(df)
    draws = []
    for _ in range(n_resamples):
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
    """
    from safedoc.eval.bootstrap import wilson_interval

    n_eff = effective_sample_size(n_positives, mean_cluster_size=mean_cluster_size, icc=icc)
    n_eff_int = max(int(round(n_eff)), 1)

    low, high = wilson_interval(int(round(target * n_eff_int)), n_eff_int)
    half_width = (high - low) / 2

    # Smallest observed recall whose one-sided lower bound clears the target.
    required = None
    for k in range(n_eff_int, -1, -1):
        if wilson_interval(k, n_eff_int, confidence=0.90)[0] >= target:
            required = k
        else:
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
