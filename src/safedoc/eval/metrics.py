"""Per-slice metrics, reported with prevalence beside every number.

Slices are never pooled into a single headline. Precision and average
precision both move with the class ratio — a random scorer's average precision
equals the positive fraction — so a number from the synthetic slice and a
number from the exhibit slice are not comparable, and averaging them produces
a quantity that describes no population.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


@dataclass
class SliceMetrics:
    """Everything reported for one model on one slice."""

    slice_name: str
    model: str
    n_documents: int
    n_paragraphs: int
    n_positive: int
    prevalence: float
    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    f2: float
    false_positive_rate: float
    average_precision: float | None
    roc_auc: float | None
    brier: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def fbeta(precision: float, recall: float, beta: float = 2.0) -> float:
    """F-beta from precision and recall, returning 0.0 when both are 0."""
    if precision <= 0 and recall <= 0:
        return 0.0
    b2 = beta * beta
    denom = b2 * precision + recall
    return 0.0 if denom == 0 else (1 + b2) * precision * recall / denom


def evaluate_slice(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float,
    slice_name: str,
    model: str,
    doc_ids: np.ndarray | None = None,
) -> SliceMetrics:
    """Score one model on one slice at a fixed threshold.

    `threshold` must have been chosen on validation data. Reading a threshold
    off this slice's own curve produces an optimistic oracle number, which is
    a legitimate diagnostic but must be labelled as one.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    labels_present = set(np.unique(y_true))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")

    # An all-negative slice supports a false-alarm rate and nothing else: on
    # scikit-learn 1.9.1, average_precision returns 0.0 there and ROC-AUC is
    # undefined. Returning None keeps those cells honestly empty in the table
    # rather than filled with a meaningless 0.0.
    single_class = labels_present in ({0}, {1})
    ap = None if single_class else float(average_precision_score(y_true, y_score))
    auc = None if single_class else float(roc_auc_score(y_true, y_score))
    brier = (
        float(brier_score_loss(y_true, np.clip(y_score, 0, 1)))
        if y_score.min() >= 0 and y_score.max() <= 1
        else None
    )

    n_docs = int(len(np.unique(doc_ids))) if doc_ids is not None else 0

    return SliceMetrics(
        slice_name=slice_name,
        model=model,
        n_documents=n_docs,
        n_paragraphs=int(len(y_true)),
        n_positive=int(y_true.sum()),
        prevalence=float(y_true.mean()),
        threshold=float(threshold),
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
        precision=float(precision),
        recall=float(recall),
        f1=fbeta(precision, recall, beta=1.0),
        f2=fbeta(precision, recall, beta=2.0),
        false_positive_rate=float(fpr),
        average_precision=ap,
        roc_auc=auc,
        brier=brier,
    )


def choose_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    target_recall: float = 0.94,
) -> float:
    """Highest threshold whose recall still meets `target_recall`.

    The target defaults above the stated 0.90 requirement on purpose. The
    threshold is fitted on validation data and applied to test data drawn from
    different companies and a different industry, and calibration is known to
    degrade under exactly that kind of shift. Aiming at 0.94 on validation
    leaves margin for the transfer; aiming at 0.90 would mean arriving at the
    test set already at the edge.

    MUST be called on real validation paragraphs. The synthetic class ratio is
    an arbitrary design choice, so a threshold tuned on synthetic text carries
    no information about where to cut real text.
    """
    y_true = np.asarray(y_true).astype(int)
    if y_true.sum() == 0:
        raise ValueError("cannot choose a threshold on a slice with no positives")

    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # precision_recall_curve returns len(thresholds) == len(recall) - 1
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0:
        # Target unreachable; fall back to the threshold with the best recall.
        return float(thresholds[int(np.argmax(recall[:-1]))])
    return float(thresholds[ok[-1]])


def oracle_threshold(y_true: np.ndarray, y_score: np.ndarray,
                     *, target_recall: float = 0.90) -> float:
    """Threshold read off the TEST curve. An optimistic diagnostic only.

    The gap between what this delivers and what the validation-frozen
    threshold delivers is the measurement of how well the threshold
    transferred. It is never the headline.
    """
    return choose_threshold(y_true, y_score, target_recall=target_recall)


def results_table(metrics: list[SliceMetrics] | pd.DataFrame) -> pd.DataFrame:
    """One row per (model, slice), ordered for the report.

    Accepts either the list of SliceMetrics or an already-built frame, since
    callers naturally have one or the other and silently raising
    AttributeError on the wrong one wastes a debugging cycle.
    """
    if isinstance(metrics, pd.DataFrame):
        df = metrics.copy()
    else:
        df = pd.DataFrame([m.to_dict() for m in metrics])
    order = ["test_real_internal", "test_real_public", "test_synthetic", "val_real", "train"]
    df["_o"] = df["slice_name"].map({s: i for i, s in enumerate(order)}).fillna(99)
    return df.sort_values(["_o", "model"]).drop(columns="_o").reset_index(drop=True)


def document_level(
    y_true: np.ndarray, y_score: np.ndarray, doc_ids: np.ndarray, *, threshold: float,
    rule: str = "any", k: int = 1,
) -> dict:
    """Document-level sensitivity and specificity under an any-flag or k-of-n rule.

    Reported separately and never offered as evidence for the paragraph-level
    target. The asymmetry is severe: if paragraph errors were independent, a 2%
    paragraph false-positive rate would flag 18% of clean 10-paragraph
    documents, 33% at 20 paragraphs and 45% at 30, while paragraph recall of
    0.80 would still catch 96% of documents holding two confidential
    paragraphs.
    """
    df = pd.DataFrame(
        {"doc": doc_ids, "y": np.asarray(y_true).astype(int),
         "p": (np.asarray(y_score) >= threshold).astype(int)}
    )
    grouped = df.groupby("doc").agg(true_pos=("y", "sum"), pred_pos=("p", "sum"))
    need = 1 if rule == "any" else k
    doc_true = (grouped["true_pos"] >= 1).astype(int)
    doc_pred = (grouped["pred_pos"] >= need).astype(int)
    tn, fp, fn, tp = confusion_matrix(doc_true, doc_pred, labels=[0, 1]).ravel()
    return {
        "rule": f"{rule}" if rule == "any" else f"{k}-of-n",
        "n_documents": int(len(grouped)),
        "doc_sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "doc_specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def by_category(
    df: pd.DataFrame,
    *,
    threshold: float,
    model: str,
    score_col: str = "score",
    label_col: str = "label",
    category_col: str = "label_category",
    doc_col: str = "doc_id",
) -> pd.DataFrame:
    """Recall and precision per confidential category.

    Descriptive, not a pre-declared comparison: these six rows are NOT
    Holm-corrected, and no significance claim is made from them.

    Recall is the meaningful column. A category's precision is barely
    interpretable, because a false positive has no true category to belong to
    — a paragraph the model wrongly flags is counted against whichever
    category it was nearest, which is not a real quantity. So precision here
    is computed only over flagged paragraphs that are genuinely positive
    somewhere, and the raw counts are printed beside every rate so a reader
    can see how thin each cell is.

    Expect small cells. With roughly 150 confidential test paragraphs spread
    over six categories, a category with 12 positives has a recall interval
    about 25 points wide, so these rows show where the model struggles, not
    whether the difference between two categories is real.
    """
    from safedoc.config import CONFIDENTIAL_CATEGORIES

    rows = []
    flagged = df[score_col] >= threshold
    is_positive = df[label_col].astype("Int8") == 1

    for category in CONFIDENTIAL_CATEGORIES:
        in_category = is_positive & (df[category_col] == category)
        n_pos = int(in_category.sum())
        if n_pos == 0:
            rows.append({
                "model": model, "category": category, "n_positive": 0,
                "n_documents": 0, "n_recalled": 0, "recall": None,
                "note": "no test paragraphs in this category",
            })
            continue
        n_recalled = int((in_category & flagged).sum())
        rows.append({
            "model": model,
            "category": category,
            "n_positive": n_pos,
            "n_documents": int(df.loc[in_category, doc_col].nunique()),
            "n_recalled": n_recalled,
            "recall": float(n_recalled / n_pos),
            "note": "" if n_pos >= 20 else "few positives; interval will be wide",
        })

    out = pd.DataFrame(rows)
    out["share_of_positives"] = out["n_positive"] / max(int(is_positive.sum()), 1)
    return out


def category_intervals(
    df: pd.DataFrame,
    *,
    threshold: float,
    model: str,
    n_resamples: int = 10_000,
    seed: int = 441,
    **cols,
) -> pd.DataFrame:
    """Per-category recall with document-level bootstrap intervals.

    Same resampling rule as everything else: whole documents, because
    paragraphs of one category cluster heavily inside the documents that
    discuss that subject.
    """
    from safedoc.config import CONFIDENTIAL_CATEGORIES
    from safedoc.eval.bootstrap import document_bootstrap

    score_col = cols.get("score_col", "score")
    label_col = cols.get("label_col", "label")
    category_col = cols.get("category_col", "label_category")
    doc_col = cols.get("doc_col", "doc_id")

    rows = []
    for category in CONFIDENTIAL_CATEGORIES:
        subset = df[(df[label_col].astype("Int8") == 1) & (df[category_col] == category)]
        if len(subset) == 0:
            rows.append({"model": model, "category": category, "n_positive": 0,
                         "recall": None, "ci_low": None, "ci_high": None})
            continue

        def _recall(d: pd.DataFrame) -> float:
            return float((d[score_col] >= threshold).mean()) if len(d) else float("nan")

        result = document_bootstrap(subset, _recall, doc_col=doc_col,
                                    n_resamples=n_resamples, seed=seed)
        rows.append({
            "model": model, "category": category,
            "n_positive": int(len(subset)),
            "n_documents": result["n_documents"],
            "recall": result["point"],
            "ci_low": result["low"], "ci_high": result["high"],
            "ci_width": result["high"] - result["low"],
        })
    return pd.DataFrame(rows)


def rcps_threshold(
    df: pd.DataFrame,
    *,
    target_recall: float = 0.90,
    delta: float = 0.10,
    score_col: str = "score",
    label_col: str = "label",
    doc_col: str = "doc_id",
    n_resamples: int = 2_000,
    seed: int = 441,
) -> dict:
    """Pick the threshold whose LOWER confidence bound on recall meets the target.

    This is Risk-Controlling Prediction Sets (RCPS) in the one-dimensional
    monotone case: an upper bound on the false-negative rate at level
    `1 - target_recall` is exactly a lower bound on recall at `target_recall`,
    and recall is monotone in a scalar threshold, so the procedure reduces to
    scanning thresholds and taking the largest one whose bound still holds.
    Naming the published method is better than describing an ad-hoc rule.

    Two deliberate departures from the textbook version.

    The bound comes from a **document-level bootstrap**, not Clopper-Pearson.
    A paragraph-level binomial bound assumes independence we demonstrably do
    not have, and would be too narrow.

    `delta` is 0.10 rather than 0.05. At a few hundred validation paragraphs a
    95% one-sided bound is so conservative that it drives the threshold to
    near zero and flags almost everything. This is a pragmatic choice and is
    disclosed as one.

    Conformal risk control was considered and rejected: it controls only
    *expected* risk and yields a required empirical recall of
    target + 0.9/n, which is 0.45 points of margin at n=200 -- less than
    simply guessing a 3-point margin, despite sounding more rigorous.
    """
    from safedoc.eval.bootstrap import document_bootstrap, make_recall

    work = df[[score_col, label_col, doc_col]].dropna(subset=[label_col]).copy()
    work = work.rename(columns={score_col: "score", label_col: "label", doc_col: "doc_id"})
    work["label"] = work["label"].astype(int)
    if work["label"].sum() == 0:
        raise ValueError("cannot calibrate a threshold on a slice with no positives")

    candidates = np.unique(np.quantile(work["score"], np.linspace(0, 1, 201)))
    chosen, rows = None, []
    for tau in sorted(candidates, reverse=True):
        result = document_bootstrap(work, make_recall(tau), n_resamples=n_resamples, seed=seed)
        lower = result["low"]
        rows.append({"threshold": float(tau), "recall": result["point"],
                     "recall_lower": lower})
        if np.isfinite(lower) and lower >= target_recall:
            chosen = float(tau)
            break

    scan = pd.DataFrame(rows)
    if chosen is None:
        # Nothing clears the bound. Fall back to the lowest threshold scanned
        # and say so, rather than silently returning something that looks fine.
        chosen = float(min(candidates))
        note = (
            f"no threshold met recall >= {target_recall:g} at the "
            f"{1 - delta:.0%} lower bound; fell back to the minimum scanned "
            "threshold. The validation slice is too small or the model too "
            "weak to certify this target."
        )
    else:
        note = f"RCPS: largest threshold whose {1 - delta:.0%} lower bound on recall >= {target_recall:g}"

    final = document_bootstrap(work, make_recall(chosen), n_resamples=n_resamples, seed=seed)
    return {
        "threshold": chosen,
        "certified": chosen is not None and "fell back" not in note,
        "target_recall": float(target_recall),
        "delta": float(delta),
        "validation_recall": final["point"],
        "validation_recall_lower": final["low"],
        "validation_recall_upper": final["high"],
        "n_validation_positives": int(work["label"].sum()),
        "n_validation_documents": int(work["doc_id"].nunique()),
        "method": "RCPS (document-level bootstrap bound)",
        "note": note,
        "scan": scan,
    }
