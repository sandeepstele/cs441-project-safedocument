"""The statistics the report's headline numbers rest on.

Every claim in the report — the interval beside the recall, the significance of
one model over another, the "we could not have detected a difference this
small" caveat — comes out of `safedoc.eval`. A silent bug here does not crash
anything; it produces a confident wrong number that survives into the PDF.

So these tests check against *independent* implementations wherever one exists
(statsmodels, sklearn, closed-form results), rather than re-deriving the same
arithmetic a second time and agreeing with ourselves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from safedoc.eval import bootstrap, significance
from safedoc.eval.metrics import fbeta


# --- Wilson interval, against statsmodels --------------------------------------


@pytest.mark.parametrize("successes,total", [(5, 10), (0, 30), (30, 30), (7, 150), (140, 150)])
def test_wilson_matches_statsmodels(successes, total):
    from statsmodels.stats.proportion import proportion_confint

    lo, hi = bootstrap.wilson_interval(successes, total)
    ref_lo, ref_hi = proportion_confint(successes, total, alpha=0.05, method="wilson")
    assert lo == pytest.approx(ref_lo, abs=1e-9)
    assert hi == pytest.approx(ref_hi, abs=1e-9)


def test_wilson_stays_inside_zero_one_at_the_extremes():
    lo, hi = bootstrap.wilson_interval(0, 20)
    assert lo == pytest.approx(0.0, abs=1e-12) or lo >= 0.0
    assert 0.0 <= hi <= 1.0
    lo, hi = bootstrap.wilson_interval(20, 20)
    assert 0.0 <= lo <= 1.0 and hi <= 1.0 + 1e-12


def test_wilson_on_empty_is_nan_not_a_crash():
    lo, hi = bootstrap.wilson_interval(0, 0)
    assert np.isnan(lo) and np.isnan(hi)


def test_rule_of_three_is_three_over_n():
    assert bootstrap.rule_of_three_upper_bound(300) == pytest.approx(0.01)
    assert bootstrap.rule_of_three_upper_bound(150) == pytest.approx(0.02)


# --- fbeta, against the closed form and sklearn --------------------------------


def test_fbeta_beta_one_is_the_harmonic_mean():
    assert fbeta(0.6, 0.9, beta=1.0) == pytest.approx(2 * 0.6 * 0.9 / (0.6 + 0.9))


def test_fbeta_beta_two_weights_recall_more_than_precision():
    """F2 should prefer the high-recall model. SafeDocument is a recall-first task."""
    high_recall = fbeta(precision=0.5, recall=0.9, beta=2.0)
    high_precision = fbeta(precision=0.9, recall=0.5, beta=2.0)
    assert high_recall > high_precision


def test_fbeta_matches_sklearn():
    from sklearn.metrics import fbeta_score

    y = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    p = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    tp = int(((y == 1) & (p == 1)).sum())
    prec = tp / int((p == 1).sum())
    rec = tp / int((y == 1).sum())
    assert fbeta(prec, rec, beta=2.0) == pytest.approx(fbeta_score(y, p, beta=2.0))


# --- the statistics passed into the bootstrap ----------------------------------


def _scored(labels, scores, docs):
    return pd.DataFrame({"label": labels, "score": scores, "doc_id": docs})


def test_recall_and_precision_match_sklearn_at_a_threshold():
    from sklearn.metrics import precision_score, recall_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.random(200)
    df = _scored(y, s, ["d"] * 200)
    pred = (s >= 0.5).astype(int)

    assert bootstrap.make_recall(0.5)(df) == pytest.approx(recall_score(y, pred))
    assert bootstrap.make_precision(0.5)(df) == pytest.approx(precision_score(y, pred))


def test_recall_is_nan_when_a_resample_has_no_positives():
    df = _scored([0, 0, 0], [0.9, 0.9, 0.9], ["d"] * 3)
    assert np.isnan(bootstrap.make_recall(0.5)(df))


def test_precision_is_nan_when_nothing_is_flagged():
    df = _scored([1, 0, 1], [0.1, 0.1, 0.1], ["d"] * 3)
    assert np.isnan(bootstrap.make_precision(0.5)(df))


# --- the document bootstrap's whole reason to exist ----------------------------


def _clustered_corpus(n_docs=40, per_doc=25, seed=0):
    """Paragraphs correlate strongly inside a document.

    Each document is either 'easy' (model gets nearly all of it right) or
    'hard' (nearly all wrong). That is what clustering means here, and it is
    what the plan says real documents look like.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_docs):
        easy = rng.random() < 0.5
        for i in range(per_doc):
            label = 1
            hit = rng.random() < (0.95 if easy else 0.25)
            rows.append({"doc_id": f"d{d}", "label": label, "score": 0.9 if hit else 0.1})
    return pd.DataFrame(rows)


def test_document_bootstrap_is_wider_than_a_paragraph_bootstrap_under_clustering():
    """The central methodological claim of the project, checked empirically.

    `README` says paragraph-level intervals are overconfident because
    paragraphs cluster inside documents. If that is true, resampling documents
    must give a visibly wider interval than resampling paragraphs on the same
    data. If this test ever fails, the justification in the report is wrong.
    """
    df = _clustered_corpus()
    recall = bootstrap.make_recall(0.5)

    doc_ci = bootstrap.document_bootstrap(df, recall, n_resamples=400, seed=1)
    doc_width = doc_ci["high"] - doc_ci["low"]

    rng = np.random.default_rng(1)
    para_draws = [
        recall(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(400)
    ]
    para_lo, para_hi = np.percentile(para_draws, [2.5, 97.5])
    para_width = para_hi - para_lo

    assert doc_width > 2 * para_width, (
        f"document interval {doc_width:.4f} is not meaningfully wider than the "
        f"paragraph interval {para_width:.4f}; the report's justification for "
        "document-level resampling would not hold"
    )


def test_document_bootstrap_point_estimate_is_the_plain_statistic():
    df = _clustered_corpus(n_docs=10, per_doc=10)
    recall = bootstrap.make_recall(0.5)
    out = bootstrap.document_bootstrap(df, recall, n_resamples=100, seed=3)
    assert out["point"] == pytest.approx(recall(df))


def test_document_bootstrap_interval_brackets_the_point_estimate():
    df = _clustered_corpus(n_docs=30, per_doc=12, seed=5)
    out = bootstrap.document_bootstrap(df, bootstrap.make_recall(0.5), n_resamples=400, seed=7)
    assert out["low"] <= out["point"] <= out["high"]


def test_document_bootstrap_is_reproducible_under_a_fixed_seed():
    df = _clustered_corpus(n_docs=20, per_doc=10, seed=2)
    stat = bootstrap.make_recall(0.5)
    a = bootstrap.document_bootstrap(df, stat, n_resamples=200, seed=441)
    b = bootstrap.document_bootstrap(df, stat, n_resamples=200, seed=441)
    assert a == b


def test_document_bootstrap_counts_documents_not_paragraphs():
    df = _clustered_corpus(n_docs=17, per_doc=9)
    out = bootstrap.document_bootstrap(df, bootstrap.make_recall(0.5), n_resamples=50)
    assert out["n_documents"] == 17


def test_document_bootstrap_reports_how_many_resamples_were_usable():
    """Undefined resamples are dropped; the count must be visible, not hidden."""
    df = _scored([1] + [0] * 29, [0.9] + [0.1] * 29, [f"d{i}" for i in range(30)])
    out = bootstrap.document_bootstrap(df, bootstrap.make_recall(0.5), n_resamples=200, seed=11)
    assert out["n_valid"] < 200, "a corpus with one positive document must lose some resamples"
    assert out["n_valid"] > 0


# --- McNemar, against statsmodels ----------------------------------------------


@pytest.mark.parametrize("b,c", [(10, 3), (3, 10), (20, 20), (6, 0), (15, 8)])
def test_mcnemar_exact_matches_statsmodels(b, c):
    from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar

    y_true = np.array([1] * (b + c))
    pred_a = np.array([1] * b + [0] * c)
    pred_b = np.array([0] * b + [1] * c)

    out = significance.mcnemar(y_true, pred_a, pred_b)
    ref = sm_mcnemar([[0, b], [c, 0]], exact=True)
    assert out["p_value"] == pytest.approx(float(ref.pvalue), abs=1e-9)
    assert out["n_discordant"] == b + c


def test_mcnemar_mid_p_is_less_conservative_than_exact():
    y_true = np.array([1] * 13)
    pred_a = np.array([1] * 10 + [0] * 3)
    pred_b = np.array([0] * 10 + [1] * 3)
    out = significance.mcnemar(y_true, pred_a, pred_b)
    assert 0.0 <= out["p_value_mid"] <= out["p_value"]


def test_mcnemar_flags_the_power_floor():
    """Fewer than six discordant pairs cannot reach p<0.05; say so, don't imply equivalence."""
    y_true = np.array([1] * 4)
    out = significance.mcnemar(y_true, np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1]))
    assert out["underpowered"] is True


def test_mcnemar_on_identical_models_is_p_one():
    y = np.array([1, 0, 1, 0])
    out = significance.mcnemar(y, y, y)
    assert out["p_value"] == 1.0
    assert out["n_discordant"] == 0


def test_mcnemar_is_symmetric_in_its_two_models():
    y_true = np.array([1] * 18)
    a = np.array([1] * 11 + [0] * 7)
    b = np.array([0] * 11 + [1] * 7)
    assert significance.mcnemar(y_true, a, b)["p_value"] == pytest.approx(
        significance.mcnemar(y_true, b, a)["p_value"]
    )


# --- randomization test --------------------------------------------------------


def _accuracy(pred, label):
    return float((np.asarray(pred).astype(int) == np.asarray(label).astype(int)).mean())


def _two_model_frame(n_docs, per_doc, a_better_by, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_docs):
        for _ in range(per_doc):
            label = int(rng.random() < 0.5)
            a = label if rng.random() < 0.5 + a_better_by else 1 - label
            b = label if rng.random() < 0.5 else 1 - label
            rows.append({"doc_id": f"d{d}", "label": label, "pred_a": a, "pred_b": b})
    return pd.DataFrame(rows)


def test_randomization_test_on_identical_models_is_not_significant():
    df = _two_model_frame(20, 10, 0.0, seed=1)
    df["pred_b"] = df["pred_a"]
    out = significance.document_randomization_test(df, metric_fn=_accuracy, n_permutations=200)
    assert out["observed_difference"] == pytest.approx(0.0)
    assert out["p_value"] > 0.5


def test_randomization_test_detects_a_large_real_difference():
    df = _two_model_frame(30, 12, a_better_by=0.45, seed=2)
    out = significance.document_randomization_test(df, metric_fn=_accuracy, n_permutations=500)
    assert out["p_value"] < 0.05, out


def test_randomization_p_value_is_never_zero():
    """An add-one correction is required; a permutation p-value of 0 is a lie."""
    df = _two_model_frame(25, 10, a_better_by=0.49, seed=3)
    out = significance.document_randomization_test(df, metric_fn=_accuracy, n_permutations=100)
    assert out["p_value"] >= 1 / 101


def test_randomization_test_is_symmetric_under_swapping_the_models():
    df = _two_model_frame(20, 10, a_better_by=0.2, seed=4)
    forward = significance.document_randomization_test(
        df, metric_fn=_accuracy, n_permutations=300, seed=9
    )
    swapped = significance.document_randomization_test(
        df.rename(columns={"pred_a": "pred_b", "pred_b": "pred_a"}),
        metric_fn=_accuracy, n_permutations=300, seed=9,
    )
    assert forward["observed_difference"] == pytest.approx(-swapped["observed_difference"])
    assert forward["p_value"] == pytest.approx(swapped["p_value"])


def test_randomization_test_is_reproducible():
    df = _two_model_frame(15, 8, 0.2, seed=5)
    kw = dict(metric_fn=_accuracy, n_permutations=200, seed=441)
    assert (
        significance.document_randomization_test(df, **kw)
        == significance.document_randomization_test(df, **kw)
    )


# --- Holm, against statsmodels --------------------------------------------------


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests

    p = {"keyword": 0.001, "tfidf": 0.04, "embed": 0.03, "fusion": 0.20}
    out = significance.holm_correction(p, alpha=0.05)
    reject, p_adj, _, _ = multipletests(list(p.values()), alpha=0.05, method="holm")

    got = out.set_index(out.columns[0]) if out.index.name is None else out
    adj_col = [c for c in out.columns if "adj" in c.lower()][0]
    name_col = out.columns[0]
    mapping = dict(zip(out[name_col], out[adj_col], strict=True))
    for name, ref in zip(p.keys(), p_adj, strict=True):
        assert mapping[name] == pytest.approx(float(ref), abs=1e-9), name


def test_holm_is_more_conservative_than_the_raw_p_values():
    p = {"a": 0.01, "b": 0.02, "c": 0.03}
    out = significance.holm_correction(p)
    adj_col = [c for c in out.columns if "adj" in c.lower()][0]
    name_col = out.columns[0]
    for name, raw in p.items():
        adj = out.loc[out[name_col] == name, adj_col].iloc[0]
        assert adj >= raw - 1e-12


# --- the honesty caveat ---------------------------------------------------------


def test_minimum_detectable_difference_shrinks_as_positives_grow():
    small = significance.minimum_detectable_difference(100)
    large = significance.minimum_detectable_difference(400)
    key = next(k for k, v in small.items() if isinstance(v, (int, float)) and 0 < v < 1)
    assert large[key] < small[key], (small, large)
