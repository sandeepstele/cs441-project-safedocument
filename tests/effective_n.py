"""Effective sample size for a clustered test slice.

Freeze precondition #7 says effective n must be known before the freeze. This
computes it.

Paragraphs cluster inside documents, so 150 positives spread over 30 documents
carry less information than 150 independent ones. The design effect quantifies
that, and effective n = N / DEFF is the number the report should reason with:
it drives the width of every interval and the minimum detectable difference
behind every comparison in the results table.

Estimator is the one-way random-effects (ANOVA) ICC, with Donner's correction
for unequal cluster sizes. For a binary outcome this is the standard approach
and is what the clustered-survey literature uses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta


def icc_oneway(values: np.ndarray, clusters: np.ndarray) -> float:
    """One-way random-effects ICC for a binary or continuous outcome.

    Returns 0.0 when the between-cluster variance does not exceed the
    within-cluster variance; a negative ICC is an artefact, not a finding.
    """
    df = pd.DataFrame({"y": np.asarray(values, dtype=float), "g": np.asarray(clusters)})
    sizes = df.groupby("g")["y"].size().to_numpy()
    k = len(sizes)
    n = int(sizes.sum())
    if k < 2 or n <= k:
        return 0.0

    grand = df["y"].mean()
    means = df.groupby("g")["y"].mean()

    ss_between = float((sizes * (means.to_numpy() - grand) ** 2).sum())
    ss_within = float(((df["y"] - df["g"].map(means)) ** 2).sum())

    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n - k)
    if ms_within == 0 and ms_between == 0:
        return 0.0

    # Donner's m0 for unequal cluster sizes.
    m0 = (n - float((sizes**2).sum()) / n) / (k - 1)
    if m0 <= 0:
        return 0.0

    icc = (ms_between - ms_within) / (ms_between + (m0 - 1) * ms_within)
    return float(max(0.0, min(1.0, icc)))


def design_effect(sizes: np.ndarray, icc: float) -> float:
    """DEFF = 1 + (m0 - 1) * ICC, using the unequal-size-corrected m0."""
    sizes = np.asarray(sizes, dtype=float)
    k, n = len(sizes), sizes.sum()
    if k < 2:
        return 1.0
    m0 = (n - (sizes**2).sum() / n) / (k - 1)
    return float(max(1.0, 1 + (m0 - 1) * icc))


def cluster_structure(df: pd.DataFrame, *, label_col: str = "label",
                      cluster_col: str = "doc_id", icc_grid=(0.05, 0.1, 0.2, 0.3, 0.5)) -> dict:
    """Pre-freeze view: how the positives are distributed across documents.

    Before any model exists there is no detection outcome to measure an ICC
    from, so the honest pre-freeze quantity is the *structure* — how many
    positives, over how many documents, with what corrected mean cluster size —
    plus the design effect across a grid of plausible ICCs. That is enough to
    answer "can this slice certify the target under any plausible clustering",
    which is the question the freeze gate needs answered.
    """
    work = df.dropna(subset=[label_col, cluster_col])
    pos = work[work[label_col].astype(int) == 1]
    sizes = pos[cluster_col].value_counts().to_numpy()
    n_pos, k = int(sizes.sum()), int(len(sizes))

    if k < 2:
        return {"n_positive": n_pos, "n_documents": k, "m0": float(n_pos),
                "deff_by_icc": {}, "effective_n_by_icc": {}}

    m0 = (n_pos - float((sizes**2).sum()) / n_pos) / (k - 1)
    deff = {float(r): design_effect(sizes, r) for r in icc_grid}
    return {
        "n_positive": n_pos,
        "n_documents": k,
        "mean_positives_per_document": float(sizes.mean()),
        "m0": float(m0),
        "deff_by_icc": deff,
        "effective_n_by_icc": {r: n_pos / d for r, d in deff.items()},
    }


def effective_n_from_outcome(df: pd.DataFrame, *, outcome_col: str,
                             cluster_col: str = "doc_id") -> dict:
    """Post-prediction view: measure the ICC of an actual 0/1 outcome.

    `outcome_col` is the per-paragraph detection indicator (was this positive
    caught at the frozen threshold). Run this once predictions exist; it gives
    the ICC the report should quote rather than an assumed one.
    """
    work = df.dropna(subset=[outcome_col, cluster_col])
    y = work[outcome_col].astype(float).to_numpy()
    g = work[cluster_col].to_numpy()
    sizes = pd.Series(g).value_counts().to_numpy()

    icc = icc_oneway(y, g)
    deff = design_effect(sizes, icc)
    n = len(work)
    return {
        "n": n,
        "n_documents": int(len(sizes)),
        "mean_cluster_size": float(sizes.mean()),
        "icc": icc,
        "design_effect": deff,
        "effective_n": float(n / deff),
    }


def clopper_pearson_lower(k: int, n: int, confidence: float = 0.95) -> float:
    """One-sided lower confidence bound on a proportion."""
    if n == 0:
        return float("nan")
    if k == 0:
        return 0.0
    if k >= n:
        return float((1 - confidence) ** (1 / n))
    return float(beta.ppf(1 - confidence, k, n - k + 1))


def can_certify(measured_recall: float, n_eff: float, target: float = 0.90,
                confidence: float = 0.95) -> dict:
    """Could this slice establish `target` as a floor, at this effective n?

    Answers the question the report has to answer honestly: not "did we beat
    the target" but "could this test set ever have shown that we did".
    """
    n_eff_int = max(1, int(round(n_eff)))
    k = int(round(measured_recall * n_eff_int))
    lower = clopper_pearson_lower(k, n_eff_int, confidence)

    required_k = next(
        (j for j in range(n_eff_int + 1)
         if clopper_pearson_lower(j, n_eff_int, confidence) >= target),
        None,
    )
    return {
        "measured": float(measured_recall),
        "effective_n": n_eff_int,
        "lower_bound": lower,
        "certifies_target": bool(lower >= target),
        "required_recall_to_certify": (
            float(required_k / n_eff_int) if required_k is not None else float("nan")
        ),
        "target": float(target),
    }
