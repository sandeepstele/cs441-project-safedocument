"""Late fusion of the lexical and embedding models.

Produces combiners that take two already-computed score vectors and return
one: `AverageFusion` (a fixed weighted mean, nothing fitted) and
`StackFusion` (a two-coefficient logistic regression fitted on out-of-fold
base predictions). Also holds the `error_agreement` table that decides
whether fusion is worth attempting, and `calibrate`, the project's one
calibration wrapper.

Reads nothing from disk and writes nothing. Inputs are score arrays from
`tfidf_lr`'s pipeline and `embed_mlp`'s MLP head; the labels and the
out-of-fold folds come from `splits.grouped_folds`.

# why: NOBODY CALLS THIS MODULE. No import of `safedoc.models.fusion` exists
# in src/, scripts/ or tests/. `fusion_vs_best_single` is nevertheless one of
# the five pre-declared comparisons in `eval/significance.py`, so a reader
# will go looking for the number — it is not in the frozen-test results table
# (DECISIONS.md R-9). The reason is U-3: at ~150-200 real test paragraphs the
# 95% interval on F1 is about +/-5 points, and late fusion is expected to move
# the metric by less than that, so it cannot be shown to work even if it does.
# Treat this file as implemented-but-unreported, and if it is wired up, report
# it as an exploratory row with intervals and no significance claim.

The cheapest way to make the two committed models more than rivals. Averaging
calibrated probabilities needs no training at all; stacking needs a
two-coefficient logistic regression fitted on out-of-fold predictions.

Expect a few points, and only if the two models err on different paragraphs —
check the agreement table first. The direct evidence is thin and
task-specific: one controlled comparison credited concatenating TF-IDF
features with BERT with 4.4 macro-F1 points, falling to 0.4 once class weights
were in place, and a sensitivity-review SVM moved from F2 0.487 to 0.5425 when
embedding and n-gram features were combined.

scikit-learn's StackingClassifier is deliberately not used: its default folds
ignore groups, and its cv="prefit" mode trains the meta-learner on predictions
the base models have already seen. Both would leak here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from safedoc.config import SEED


class AverageFusion:
    """Mean of two calibrated probability streams. No parameters to fit.

    Both inputs must be calibrated first, or the average is dominated by
    whichever model happens to produce more extreme numbers.
    """

    def __init__(self, weight_a: float = 0.5):
        """Set the mixing weight.

        Args:
            weight_a: Weight on the first stream; the second gets
                `1 - weight_a`. Must be in [0, 1].

        Raises:
            ValueError: If `weight_a` is outside [0, 1].
        """
        # why: 0.5 is an equal-weight default, not a tuned value. Nothing in
        # docs/ measures the two models' relative reliability on real
        # validation paragraphs, and DECISIONS.md U-3 rules out fitting a
        # weight on the test set. Anything other than 0.5 would need to be
        # chosen on val_real and declared before test.
        # why: the range check is here rather than in a `fit` because this
        # class has no fit, so __init__ is the only place a caller's mistake
        # can be caught. Note this does break scikit-learn's "__init__ must
        # not validate" convention — acceptable because the class deliberately
        # does not implement the estimator interface (no fit/predict).
        if not 0.0 <= weight_a <= 1.0:
            raise ValueError("weight_a must be in [0, 1]")
        self.weight_a = weight_a

    def predict_proba_from_scores(self, score_a: np.ndarray, score_b: np.ndarray) -> np.ndarray:
        """Weighted mean of two score vectors.

        Args:
            score_a: P(confidential) from the first model, shape (n,).
            score_b: P(confidential) from the second model, shape (n,).

        Returns:
            float array of shape (n,): the fused P(confidential).
        """
        # why: averages probabilities, not logits — unlike StackFusion, which
        # the research note's recipe feeds with logits. A plain mean of
        # probabilities is what the "no training at all" variant means, and it
        # is only meaningful if both inputs went through `calibrate` first.
        return self.weight_a * np.asarray(score_a) + (1 - self.weight_a) * np.asarray(score_b)


class StackFusion:
    """Two-coefficient logistic regression over out-of-fold base predictions.

    The meta-learner MUST be fitted on out-of-fold predictions produced with
    the same group-aware folds as the base models. Fitting it on in-sample
    predictions teaches it that the base models are more accurate than they
    are, and the fused model then trusts them too much on real data.
    """

    def __init__(self, seed: int = SEED):
        """Store the random seed for the meta-learner.

        Args:
            seed: `random_state` for the meta logistic regression. Defaults to
                `config.SEED`.
        """
        self.seed = seed

    def fit(self, oof_a: np.ndarray, oof_b: np.ndarray, y: np.ndarray) -> StackFusion:
        """Fit the two-coefficient meta-learner on out-of-fold predictions.

        Args:
            oof_a: Out-of-fold P(confidential) from the first base model,
                shape (n,). Must come from `splits.grouped_folds`.
            oof_b: Out-of-fold P(confidential) from the second base model,
                shape (n,), from the SAME folds as `oof_a`.
            y: Binary labels, shape (n,). Cast to int.

        Returns:
            self, with `meta_` fitted.
        """
        # why: the design matrix is only (n, 2) — two numbers per paragraph.
        # That is the whole point: three fitted parameters cannot overfit the
        # few hundred real paragraphs available, whereas feeding the base
        # models' features through as well (sklearn's `passthrough=True`)
        # could.
        X = np.column_stack([np.asarray(oof_a), np.asarray(oof_b)])
        # why: max_iter=1000 raises the scikit-learn default of 100 purely to
        # keep lbfgs from reporting non-convergence; on a 2-column problem it
        # converges long before the limit, so the value is not tuned.
        # why: class_weight="balanced" is a project-wide default, NOT a
        # reported intervention. DECISIONS.md E-3 measured class weighting as
        # non-additive with threshold tuning (balanced + tuned threshold
        # +0.055, worse than tuned threshold alone +0.059), so it stays for
        # consistency with `tfidf_lr.build_model` and is never claimed as a
        # win. The operating point comes from thresholding afterwards.
        # why: no `penalty=` argument — deprecated in scikit-learn 1.8 and
        # removed in 1.10; the 1.8+ default `l1_ratio=0.0` already means L2.
        self.meta_ = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=self.seed
        ).fit(X, np.asarray(y).astype(int))
        return self

    def predict_proba_from_scores(self, score_a: np.ndarray, score_b: np.ndarray) -> np.ndarray:
        """Fuse two score vectors with the fitted meta-learner.

        Args:
            score_a: P(confidential) from the first base model, shape (n,),
                produced by a base model refitted on all of the training data.
            score_b: Same for the second base model.

        Returns:
            float array of shape (n,): the fused P(confidential).

        Raises:
            AttributeError: If `fit` has not been called.
        """
        # why: the column order here must match `fit`'s. There is no name
        # check, so swapping the two streams between fit and predict would
        # silently apply the lexical coefficient to the embedding score.
        X = np.column_stack([np.asarray(score_a), np.asarray(score_b)])
        return self.meta_.predict_proba(X)[:, 1]

    @property
    def weights(self) -> dict[str, float]:
        """The fitted coefficients, for the report.

        Returns:
            dict with keys "lexical" (coefficient on stream A), "embedding"
            (stream B) and "intercept".

        Raises:
            AttributeError: If `fit` has not been called.

        Note:
            The key names assume stream A was the lexical model and stream B
            the embedding model. `fit` does not enforce that; the names are a
            labelling convention, not a check.
        """
        return {
            "lexical": float(self.meta_.coef_[0][0]),
            "embedding": float(self.meta_.coef_[0][1]),
            "intercept": float(self.meta_.intercept_[0]),
        }


def error_agreement(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
    *, name_a: str = "tfidf", name_b: str = "embedding",
) -> pd.DataFrame:
    """Do the two models make the same mistakes?

    Run this on real validation data before bothering with fusion. If the
    models agree on almost everything, fusion has nothing to combine and the
    hours are better spent elsewhere. The interesting cell is the count where
    exactly one model is right.

    Args:
        y_true: Binary gold labels, shape (n,).
        pred_a: Hard 0/1 predictions from the first model, shape (n,).
        pred_b: Hard 0/1 predictions from the second model, shape (n,).
        name_a: Label for the first model in the output rows.
        name_b: Label for the second model.

    Returns:
        A four-row DataFrame with columns "case" and "n": both correct, only
        `name_a` correct, only `name_b` correct, both wrong.

    Note:
        Run on real validation paragraphs, never on the frozen test slice.
    """
    # why: takes hard predictions rather than scores, so the caller must have
    # already applied each model's own threshold. Agreement measured at the
    # 0.5 default would describe an operating point the project never uses.
    # why: this is the 2x2 table the secondary McNemar test consumes
    # (DECISIONS.md F-4); the two off-diagonal cells are its discordant
    # counts. The primary test is a document-level randomization test,
    # because these four counts treat paragraphs as independent and
    # paragraphs within a document are not (R-10).
    y = np.asarray(y_true).astype(int)
    a_ok = np.asarray(pred_a).astype(int) == y
    b_ok = np.asarray(pred_b).astype(int) == y
    return pd.DataFrame([
        {"case": "both correct", "n": int((a_ok & b_ok).sum())},
        {"case": f"only {name_a} correct", "n": int((a_ok & ~b_ok).sum())},
        {"case": f"only {name_b} correct", "n": int((~a_ok & b_ok).sum())},
        {"case": "both wrong", "n": int((~a_ok & ~b_ok).sum())},
    ])


def calibrate(estimator, X_val, y_val):
    """Sigmoid-calibrate a fitted estimator on real validation data.

    Sigmoid rather than isotonic: scikit-learn discourages isotonic regression
    far below 1,000 samples, and we have a few hundred real validation
    paragraphs.

    FrozenEstimator rather than cv="prefit": the latter raises on
    scikit-learn 1.9.1.

    Args:
        estimator: An already-fitted classifier exposing `predict_proba`.
        X_val: Validation inputs in whatever form `estimator` expects — raw
            texts for the TF-IDF pipeline, embedding vectors for the MLP head.
        y_val: Binary labels for `X_val`.

    Returns:
        A fitted `CalibratedClassifierCV` wrapping a frozen copy of
        `estimator`; call `predict_proba` on it.
    """
    # why: `X_val` MUST be disjoint from the estimator's training data, and in
    # this project specifically it must be REAL paragraphs (slice val_real),
    # never synthetic. DECISIONS.md F-5: the synthetic class ratio is an
    # arbitrary design choice that carries no information about where to cut
    # real text, and calibration is known to degrade under distribution shift.
    # Nothing in the signature enforces this.
    # why: imports are function-local, matching the pattern used elsewhere in
    # this package, so that importing the module does not pull in the
    # calibration machinery for callers that only need AverageFusion.
    # why: calibration is monotone, so it cannot change average precision or
    # any ranking metric. Its only jobs here are to make the averaged
    # probabilities in AverageFusion commensurable and to make a threshold
    # interpretable.
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator

    return CalibratedClassifierCV(
        FrozenEstimator(estimator), method="sigmoid"
    ).fit(X_val, y_val)
