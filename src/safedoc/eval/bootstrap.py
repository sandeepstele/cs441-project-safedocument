"""Document-level resampling.

Paragraphs are not independent. They cluster inside a few dozen documents, and
treating them as independent understates the uncertainty badly: on one
reading-comprehension evaluation of language models, ignoring passage-level
clustering understated standard errors by a factor of three.

A simulation run for this project's planning, at its actual shape of data (50
documents of 5-25 paragraphs), found nominal 95% Wilson intervals covering the
truth about 75% of the time, against about 93% for a document-level bootstrap
that was roughly 1.6 times as wide. The headline interval therefore comes from
the document bootstrap; the Wilson interval is reported beside it as the
independence reference, clearly labelled.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import binomtest

N_RESAMPLES = 10_000
"""Hesterberg's routine-use figure, and one more than SciPy's default."""


def wilson_interval(successes: int, total: int, *, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval. The independence reference, not the headline.

    Wilson rather than Wald: the plain Wald interval behaves erratically at
    these sample sizes.
    """
    if total == 0:
        return (float("nan"), float("nan"))
    ci = binomtest(int(successes), int(total)).proportion_ci(
        confidence_level=confidence, method="wilson"
    )
    return (float(ci.low), float(ci.high))


def document_bootstrap(
    df: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    doc_col: str = "doc_id",
    n_resamples: int = N_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 441,
) -> dict:
    """Percentile bootstrap that resamples whole documents, not paragraphs.

    Each resample draws documents with replacement and keeps every paragraph of
    a drawn document together, so the within-document correlation survives into
    the interval.

    Returns the point estimate, the interval, and the number of resamples that
    produced a defined statistic (a resample can contain no positives, which
    makes recall undefined; those are dropped and counted).
    """
    rng = np.random.default_rng(seed)
    docs = df[doc_col].unique()
    n_docs = len(docs)

    # Resample by row INDEX, not by concatenating frames. The obvious
    # implementation rebuilds a DataFrame on every draw, and at 10,000 draws
    # over a few hundred documents that dominates the entire evaluation --
    # measured at minutes per metric, and there are dozens of metrics. Taking
    # one positional slice instead is the same computation without the
    # per-draw allocation.
    df = df.reset_index(drop=True)
    positions = {d: g.to_numpy() for d, g in df.groupby(doc_col).groups.items()}
    doc_order = list(positions)
    index_of = {d: i for i, d in enumerate(doc_order)}
    blocks = [positions[d] for d in doc_order]

    point = statistic(df)
    draws: list[float] = []
    for _ in range(n_resamples):
        chosen = rng.integers(0, n_docs, size=n_docs)
        take = np.concatenate([blocks[index_of[docs[i]]] for i in chosen])
        value = statistic(df.take(take))
        if value is not None and np.isfinite(value):
            draws.append(float(value))

    if not draws:
        return {"point": point, "low": float("nan"), "high": float("nan"),
                "n_valid": 0, "n_documents": int(n_docs)}

    alpha = (1 - confidence) / 2
    low, high = np.percentile(draws, [100 * alpha, 100 * (1 - alpha)])
    return {
        "point": float(point),
        "low": float(low),
        "high": float(high),
        "n_valid": len(draws),
        "n_documents": int(n_docs),
        "se": float(np.std(draws, ddof=1)),
    }


# --- Statistics to pass in ---------------------------------------------------

def make_recall(threshold: float) -> Callable[[pd.DataFrame], float]:
    def recall(d: pd.DataFrame) -> float:
        pos = d["label"].astype(int) == 1
        n_pos = int(pos.sum())
        if n_pos == 0:
            return float("nan")
        return float(((d["score"] >= threshold) & pos).sum() / n_pos)
    return recall


def make_precision(threshold: float) -> Callable[[pd.DataFrame], float]:
    def precision(d: pd.DataFrame) -> float:
        flagged = d["score"] >= threshold
        n_flagged = int(flagged.sum())
        if n_flagged == 0:
            return float("nan")
        return float((flagged & (d["label"].astype(int) == 1)).sum() / n_flagged)
    return precision


def make_fbeta(threshold: float, beta: float = 2.0) -> Callable[[pd.DataFrame], float]:
    from safedoc.eval.metrics import fbeta

    r_fn, p_fn = make_recall(threshold), make_precision(threshold)

    def score(d: pd.DataFrame) -> float:
        r, p = r_fn(d), p_fn(d)
        if not (np.isfinite(r) and np.isfinite(p)):
            return float("nan")
        return fbeta(p, r, beta=beta)
    return score


def make_false_positive_rate(threshold: float) -> Callable[[pd.DataFrame], float]:
    def fpr(d: pd.DataFrame) -> float:
        neg = d["label"].astype(int) == 0
        n_neg = int(neg.sum())
        if n_neg == 0:
            return float("nan")
        return float(((d["score"] >= threshold) & neg).sum() / n_neg)
    return fpr


def make_average_precision() -> Callable[[pd.DataFrame], float]:
    from sklearn.metrics import average_precision_score

    def ap(d: pd.DataFrame) -> float:
        y = d["label"].astype(int)
        if y.nunique() < 2:
            return float("nan")
        return float(average_precision_score(y, d["score"]))
    return ap


def rule_of_three_upper_bound(n: int) -> float:
    """Upper bound on a rate when zero events were observed in `n` trials.

    Zero false alarms in 300 all-negative paragraphs does not mean the rate is
    zero; it bounds it at about 1%. Worth printing beside any clean public
    slice so the result is not over-read.
    """
    return 3.0 / n if n > 0 else float("nan")
