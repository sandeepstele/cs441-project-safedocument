"""Effective sample size — freeze precondition #7 made executable.

The ICC estimator is checked against cases with a known answer: independent
data must give ~0, perfectly homogeneous clusters must give 1, and the design
effect must hit its theoretical ceiling of m when ICC = 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from effective_n import (
    can_certify,
    clopper_pearson_lower,
    cluster_structure,
    design_effect,
    effective_n_from_outcome,
    icc_oneway,
)


def test_icc_is_near_zero_for_independent_data():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(60), 5)
    y = rng.integers(0, 2, 300)
    assert icc_oneway(y, g) < 0.1


def test_icc_is_one_when_every_cluster_is_internally_identical():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(40), 5)
    y = np.repeat(rng.integers(0, 2, 40), 5)
    assert icc_oneway(y, g) == pytest.approx(1.0, abs=1e-9)


def test_icc_is_never_negative():
    """A negative ICC is an estimation artefact, not a finding."""
    rng = np.random.default_rng(2)
    g = np.tile(np.arange(30), 4)
    y = rng.integers(0, 2, 120)
    assert icc_oneway(y, g) >= 0.0


def test_design_effect_hits_its_ceiling_at_icc_one():
    """DEFF = 1 + (m-1)*ICC, so equal clusters of m at ICC=1 give exactly m."""
    assert design_effect(np.full(40, 5), 1.0) == pytest.approx(5.0)
    assert design_effect(np.full(40, 5), 0.0) == pytest.approx(1.0)


def test_design_effect_matches_the_closed_form_for_equal_clusters():
    assert design_effect(np.full(30, 5), 0.3) == pytest.approx(1 + 4 * 0.3)


def test_design_effect_is_at_least_one():
    assert design_effect(np.full(10, 3), 0.0) >= 1.0


# --- the certification question the report must answer -------------------------


def test_certification_threshold_matches_the_hand_derivation():
    """142/150 at n=150, and ~0.97 at the clustered effective n of 68."""
    assert can_certify(1.0, 150)["required_recall_to_certify"] == pytest.approx(142 / 150)
    assert can_certify(0.91, 68)["required_recall_to_certify"] == pytest.approx(66 / 68)


def test_a_realistic_result_does_not_certify_the_target():
    out = can_certify(0.91, 68, target=0.90)
    assert out["certifies_target"] is False
    assert out["lower_bound"] < 0.90


def test_the_restated_target_is_reachable():
    """R >= 0.85 / P >= 0.60 was recommended precisely because it is certifiable."""
    assert can_certify(0.93, 68, target=0.85)["certifies_target"] is True


def test_clopper_pearson_lower_is_monotone_in_successes():
    bounds = [clopper_pearson_lower(k, 100) for k in range(0, 101, 10)]
    assert bounds == sorted(bounds)


def test_clopper_pearson_lower_is_below_the_point_estimate():
    for k, n in [(90, 100), (142, 150), (50, 60)]:
        assert clopper_pearson_lower(k, n) < k / n


# --- pre-freeze structure -------------------------------------------------------


def _slice(n_docs, pos_per_doc):
    rows = []
    for d in range(n_docs):
        for _i in range(pos_per_doc):
            rows.append({"doc_id": f"d{d}", "label": 1, "para_id": f"d{d}:p{i:04d}"})
        rows.append({"doc_id": f"d{d}", "label": 0, "para_id": f"d{d}:p9999"})
    return pd.DataFrame(rows)


def test_cluster_structure_counts_only_positives():
    out = cluster_structure(_slice(30, 5))
    assert out["n_positive"] == 150
    assert out["n_documents"] == 30
    assert out["mean_positives_per_document"] == pytest.approx(5.0)


def test_cluster_structure_reports_effective_n_across_the_icc_grid():
    out = cluster_structure(_slice(30, 5))
    eff = out["effective_n_by_icc"]
    assert eff[0.3] == pytest.approx(150 / 2.2, rel=1e-6)
    assert eff[0.05] > eff[0.5], "effective n must fall as clustering rises"


def test_cluster_structure_says_the_slice_cannot_certify_under_any_plausible_icc():
    """The planning conclusion, mechanised: 150 positives never certify 0.90."""
    out = cluster_structure(_slice(30, 5))
    for icc, n_eff in out["effective_n_by_icc"].items():
        required = can_certify(0.91, n_eff)["required_recall_to_certify"]
        assert required > 0.93, (icc, n_eff, required)


def test_cluster_structure_handles_a_single_document():
    out = cluster_structure(_slice(1, 5))
    assert out["n_documents"] == 1


# --- post-prediction measurement ------------------------------------------------


def test_effective_n_from_outcome_detects_clustered_detection():
    """Documents the model gets wholly right or wholly wrong: high ICC."""
    rng = np.random.default_rng(3)
    rows = []
    for d in range(40):
        easy = rng.random() < 0.5
        for _i in range(5):
            rows.append({"doc_id": f"d{d}", "caught": int(easy)})
    out = effective_n_from_outcome(pd.DataFrame(rows), outcome_col="caught")
    assert out["icc"] > 0.9
    assert out["effective_n"] < out["n"] / 4


def test_effective_n_from_outcome_is_near_n_when_detection_is_independent():
    rng = np.random.default_rng(4)
    rows = [
        {"doc_id": f"d{d}", "caught": int(rng.random() < 0.9)}
        for d in range(40) for _ in range(5)
    ]
    out = effective_n_from_outcome(pd.DataFrame(rows), outcome_col="caught")
    assert out["effective_n"] > 0.8 * out["n"]
