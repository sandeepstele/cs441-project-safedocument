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


def minimum_detectable_difference(n_positives: int) -> dict:
    """What this test set can and cannot show, printed before anyone over-reads it.

    A 95% Wilson half-width of +/-5 points at an observed recall of 0.90 needs
    about 141 confidential paragraphs if they were independent; 100 give about
    +/-6 and 50 about +/-8.5. Clustering widens all of these: at three
    positives per document and an intra-document correlation of 0.2, 150
    positives carry the information of about 107.

    Demonstrating the 0.90 target is harder than estimating it. The Wilson
    lower bound reaches 0.90 only when observed recall is at least 143 of 150.
    A point estimate of 0.90-0.92 supports "consistent with the target", not
    "target met".
    """
    from safedoc.eval.bootstrap import wilson_interval

    low, high = wilson_interval(int(round(0.90 * n_positives)), n_positives)
    need = int(np.ceil(0.90 * n_positives))
    lower_at_need = wilson_interval(need, n_positives)[0]
    return {
        "n_positives": int(n_positives),
        "wilson_half_width_at_recall_0.90": float((high - low) / 2),
        "wilson_lower_bound_at_recall_0.90": float(low),
        "can_demonstrate_0.90_target": bool(lower_at_need >= 0.90),
        "note": "clustering reduces effective n; treat these as optimistic",
    }
