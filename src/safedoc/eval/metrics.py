"""Per-slice metrics, reported with prevalence beside every number.

Slices are never pooled into a single headline. Precision and average
precision both move with the class ratio — a random scorer's average precision
equals the positive fraction — so a number from the synthetic slice and a
number from the exhibit slice are not comparable, and averaging them produces
a quantity that describes no population.

What this module produces
-------------------------
Nothing on disk; it returns dataclasses, dicts and DataFrames that the caller
writes. Via ``scripts/50_train_evaluate.py`` it is the source of:

    results/tables/headline_results.{csv,md}       evaluate_slice + results_table
    results/tables/per_category_recall.{csv,md}    by_category
    results/tables/document_level.{csv,md}         document_level
    results/tables/threshold_calibration.{csv,md}  rcps_threshold

and via ``scripts/55_training_mix.py`` the training-mix tables. The R-9
headline numbers in ``docs/DECISIONS.md`` come from this module.

What it reads
-------------
Arrays and DataFrames handed in by the caller, plus
``safedoc.config.CONFIDENTIAL_CATEGORIES`` for the per-category rows. No file
access.

Who calls it
------------
``scripts/50_train_evaluate.py``, ``scripts/55_training_mix.py``,
``scripts/56_shortcut_battery.py`` (``rcps_threshold`` only),
``safedoc.eval.bootstrap.make_fbeta`` and
``safedoc.labeling.agreement.human_as_classifier`` (``fbeta`` only), and
``tests/test_eval_statistics.py``.

Decisions baked in
------------------
* **The operating threshold is chosen once, on real validation paragraphs, and
  then applied** (F-5). ``rcps_threshold`` is the production rule;
  ``choose_threshold`` is the simpler recall-target rule; ``oracle_threshold``
  reads the test curve and is a labelled diagnostic, never a headline.
* **Undefined is reported as empty, not as zero.** An all-negative slice gets
  ``None`` for AP and ROC-AUC rather than scikit-learn's 0.0.
* **Per-category rows are descriptive.** Six categories, not Holm-corrected,
  no significance claim (contrast ``significance.PRE_DECLARED_COMPARISONS``).
* **F2 is the summary metric** -- recall weighted four times precision -- and
  it is the one metric in the pre-declared comparison family.

# why: there is no calibration step anywhere in this module. ``brier`` is
# computed when the scores already look like probabilities and skipped
# otherwise; nothing fits a sigmoid/Platt or isotonic mapping. The project
# hits its recall target by moving the THRESHOLD (RCPS) rather than by
# calibrating the scores, which is why a model whose scores are on an
# arbitrary scale is still usable here. Consequence: Brier scores are not
# comparable across models, and the AP-difference path in
# ``significance.paired_document_bootstrap_difference`` exists precisely
# because the two model families' scores are not on a common scale.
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
    """Everything reported for one model on one slice.

    The field order is the column order of ``headline_results.csv``, so it is
    a published interface: reordering or renaming a field changes the table.

    # why: the raw confusion counts (`tp`, `fp`, `fn`, `tn`) are carried
    # alongside the rates even though they are redundant. A reader who prefers
    # explicit error costs to F-scores can recompute any metric from them, and
    # they are the only fields that let someone check an interval by hand.
    #
    # why: `prevalence` and `n_positive` sit in the same row as `precision` by
    # design, not for completeness. Precision moves mechanically with the
    # class ratio and the slices have different ratios, so a precision figure
    # quoted without its prevalence is unreadable.

    Attributes:
        slice_name: One of the names in `results_table`'s `order` list.
        model: Model arm label, e.g. ``tfidf+lr, mixed``.
        n_documents: Distinct documents, 0 when the caller passed no doc_ids.
        n_paragraphs: Row count.
        n_positive: Positive label count.
        prevalence: Positive fraction. Also the chance level for `average_precision`.
        threshold: The operating point these counts were taken at.
        tp: True positives. fp/fn/tn likewise.
        fp: False positives.
        fn: False negatives.
        tn: True negatives.
        precision: TP / (TP + FP); 0.0 when nothing was flagged.
        recall: TP / (TP + FN); ``nan`` when the slice has no positives.
        f1: F-beta at beta=1.
        f2: F-beta at beta=2, the project's summary metric.
        false_positive_rate: FP / (FP + TN); the one rate comparable across slices.
        average_precision: None on a single-class slice.
        roc_auc: None on a single-class slice.
        brier: None unless the scores already lie in [0, 1].
    """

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
        """Flat dict of every field, for building a DataFrame row.

        Returns:
            ``dataclasses.asdict`` of self; ``None`` values are preserved so
            the undefined cells stay empty in the table.
        """
        return asdict(self)


def fbeta(precision: float, recall: float, beta: float = 2.0) -> float:
    """F-beta from precision and recall, returning 0.0 when both are 0.

    Args:
        precision: Precision in [0, 1].
        recall: Recall in [0, 1].
        beta: Weight on recall; beta=2 weights recall four times precision.

    Returns:
        The F-beta score, or 0.0 when both inputs are 0 or the denominator
        vanishes.

    # why: hand-rolled rather than sklearn.metrics.fbeta_score, because the
    # callers already hold precision and recall as floats -- from a bootstrap
    # resample or from an annotator-vs-annotator comparison -- and never hold
    # the label arrays fbeta_score would demand. Reconstructing arrays to call
    # it would be the expensive step inside the 10,000-draw loop.
    #
    # why: returning 0.0 for the all-zero case propagates a real number into
    # the bootstrap instead of nan. That is the right direction HERE and only
    # here: a model that flagged nothing and caught nothing genuinely scored
    # zero on F2, whereas precision alone is undefined in that situation (see
    # bootstrap.make_precision, which returns nan). The make_fbeta wrapper
    # guards the undefined case before this is ever reached.
    """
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

    Args:
        y_true: 0/1 labels.
        y_score: Scores, higher = more confidential. Need not be calibrated
            or even bounded; only the ordering and the threshold matter.
        threshold: Operating point, ``score >= threshold`` flags. Frozen on
            validation data (F-5).
        slice_name: Row key for the table; use the names `results_table`
            orders by, or the row sorts to the end.
        model: Model arm label for the table.
        doc_ids: Optional, only to fill ``n_documents``. Passing None records
            0 documents -- it does not change any metric.

    Returns:
        A populated `SliceMetrics`.

    Raises:
        ValueError: from scikit-learn if the arrays differ in length.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    # why: `>=`, not `>`. The same comparison must be used everywhere or the
    # reported counts stop matching the bootstrap's: bootstrap.make_recall,
    # make_precision, make_false_positive_rate, document_level and
    # shortcuts.marker_ablation all use `>=`. It matters in practice because
    # the keyword rule emits tied integer scores, so a whole block of
    # paragraphs sits exactly ON the threshold.
    y_pred = (y_score >= threshold).astype(int)

    labels_present = set(np.unique(y_true))
    # why: labels=[0, 1] is load-bearing, not defensive. Without it
    # confusion_matrix returns a 1x1 matrix on a single-class slice -- which
    # the public slice is, by construction -- and `.ravel()` then raises a
    # cryptic unpacking error instead of giving the false-alarm count that is
    # the only thing that slice can measure.
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # why: precision falls back to 0.0 here while recall and the false-alarm
    # rate fall back to nan, and the asymmetry is deliberate. This is the
    # single-shot reporting path, where "the model flagged nothing" is a real
    # and reportable outcome worth a zero in the table. The resampling path
    # takes the opposite view -- bootstrap.make_precision returns nan so that
    # empty draws are dropped rather than averaged in as zeros. Do not
    # "harmonise" the two; they answer different questions.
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
    # why: Brier is computed only when the scores ALREADY lie in [0, 1], and
    # the `np.clip` inside is then a no-op kept as a guard. Squashing an
    # unbounded score into [0, 1] to force a Brier number out of it would
    # report a calibration figure for a transformation nobody applied. The
    # keyword rule's integer hit-counts are the case this skips.
    #
    # why: UNDOCUMENTED - a Brier score on uncalibrated model scores is of
    # limited meaning even when they happen to be in range, and no decision
    # records what it is for or whether any table reports it. It is not in
    # report.headline_table's column list.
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

    Args:
        y_true: 0/1 validation labels.
        y_score: Validation scores.
        target_recall: Recall floor the chosen threshold must still achieve on
            this data. Default 0.94 per F-5; see the note above on why it is
            above the stated 0.90 requirement.

    Returns:
        The chosen threshold. If `target_recall` is unreachable, the threshold
        with the highest achievable recall instead -- which means the returned
        value may NOT meet the target. The caller gets no flag for this; use
        `rcps_threshold`, which reports a ``certified`` field, when that
        distinction matters.

    Raises:
        ValueError: if the slice contains no positives.

    # why: this is the simple rule, and it is NOT the one that produced the
    # reported thresholds. scripts/50_train_evaluate.py and
    # scripts/55_training_mix.py both call rcps_threshold instead, which picks
    # the threshold whose LOWER CONFIDENCE BOUND on recall meets the target.
    # This function takes the point estimate at face value, so it carries no
    # finite-sample margin at all. Nothing in scripts/ calls it.
    """
    y_true = np.asarray(y_true).astype(int)
    if y_true.sum() == 0:
        raise ValueError("cannot choose a threshold on a slice with no positives")

    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # precision_recall_curve returns len(thresholds) == len(recall) - 1
    # why: the dropped last element is the curve's (recall=0, precision=1)
    # endpoint, which has no threshold behind it. Indexing `recall` and
    # `thresholds` with the same i would be off by one at the end without the
    # `[:-1]`.
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0:
        # Target unreachable; fall back to the threshold with the best recall.
        return float(thresholds[int(np.argmax(recall[:-1]))])
    # why: `ok[-1]` takes the LAST qualifying index, which is the highest
    # threshold, because precision_recall_curve returns thresholds ascending
    # and recall descending. Highest-threshold-that-still-clears-the-target is
    # the recall-first choice: it buys all the precision available without
    # giving up the recall floor. `ok[0]` would return the most permissive
    # threshold on the curve and flag far more than necessary.
    return float(thresholds[ok[-1]])


def oracle_threshold(y_true: np.ndarray, y_score: np.ndarray,
                     *, target_recall: float = 0.90) -> float:
    """Threshold read off the TEST curve. An optimistic diagnostic only.

    The gap between what this delivers and what the validation-frozen
    threshold delivers is the measurement of how well the threshold
    transferred. It is never the headline.

    Args:
        y_true: TEST labels.
        y_score: TEST scores.
        target_recall: Recall to hit on the test curve. Default 0.90 -- the
            stated project requirement, not `choose_threshold`'s 0.94. This
            function needs no transfer margin because there is no transfer
            left to make: it is already looking at the data it will score.

    Returns:
        The threshold, optimistic by construction.

    Raises:
        ValueError: if the slice contains no positives.

    # why: a thin wrapper that only changes a default would normally be worth
    # deleting. It earns its place by giving the oracle number its own NAME,
    # so an oracle threshold cannot reach a table through a call that looks
    # identical to the honest one. Nothing in scripts/ calls it either, so the
    # transfer gap it was written to measure has not been reported.
    """
    return choose_threshold(y_true, y_score, target_recall=target_recall)


def results_table(metrics: list[SliceMetrics] | pd.DataFrame) -> pd.DataFrame:
    """One row per (model, slice), ordered for the report.

    Accepts either the list of SliceMetrics or an already-built frame, since
    callers naturally have one or the other and silently raising
    AttributeError on the wrong one wastes a debugging cycle.

    Args:
        metrics: `SliceMetrics` objects, or a frame with a ``slice_name``
            column and a ``model`` column.

    Returns:
        A new frame sorted slice-first then model, index reset. The input is
        never mutated.

    Raises:
        KeyError: if a passed-in frame lacks ``slice_name`` or ``model``.
    """
    if isinstance(metrics, pd.DataFrame):
        df = metrics.copy()
    else:
        df = pd.DataFrame([m.to_dict() for m in metrics])
    # why: this ordering is the report's reading order, not alphabetical. The
    # primary slice (real internal, the one all pre-declared comparisons are
    # made on) comes first, then the other test slices, then validation, then
    # train -- so the honest headline is the first row a reader reaches and
    # the in-sample numbers are last.
    order = ["test_real_internal", "test_real_public", "test_synthetic", "val_real", "train"]
    # why: 99 is just "after everything named", so an unrecognised slice name
    # sorts to the bottom rather than raising. A silent typo in slice_name
    # therefore shows up as a stray last row -- check for one before reading
    # the table as complete.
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

    Args:
        y_true: Paragraph-level 0/1 labels.
        y_score: Paragraph-level scores.
        doc_ids: Document key per paragraph; the grouping unit.
        threshold: Paragraph operating point.
        rule: ``"any"`` flags a document when any paragraph is flagged.
            Anything else uses the k-of-n rule.
        k: Flags needed under the k-of-n rule. Ignored when ``rule="any"``.

    Returns:
        A dict with ``rule``, ``n_documents``, ``doc_sensitivity``,
        ``doc_specificity`` and the document-level confusion counts.
        Sensitivity/specificity are ``nan`` when their denominator is zero.

    # why: a document counts as truly confidential if it holds >= 1
    # confidential paragraph, whatever `k` is. `k` raises the bar for the
    # PREDICTION only. Both knobs are deliberately not symmetric: the ground
    # truth of "this document contains something confidential" does not
    # depend on how many flags a model needs before it speaks up.
    #
    # why: the percentages in the paragraph above assume INDEPENDENT paragraph
    # errors, which R-10 measured to be false (ICC 0.278 -- ALSO SUPERSEDED, see DECISIONS.md R-10; current is 0.026 on the matching unit with an empirical design effect of 2.23; the 0.631 once
    # quoted here is SUPERSEDED and described a constant predictor). Real
    # clustering
    # makes document-level false alarms concentrate in fewer documents than
    # the independent arithmetic predicts, so treat those figures as the
    # worst-case illustration they were written as, not as predictions.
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

    Args:
        df: Paragraph frame with the four columns named below.
        threshold: Operating point, the same one the headline row used.
        model: Model arm label, copied into every row.
        score_col: Score column.
        label_col: 0/1 label column; read as nullable ``Int8``.
        category_col: Category column, compared against
            ``CONFIDENTIAL_CATEGORIES``.
        doc_col: Document key, used only to report how many documents each
            category's positives came from.

    Returns:
        One row per category in ``CONFIDENTIAL_CATEGORIES`` -- always all six,
        including empty ones, which carry ``recall: None`` and a ``note``
        rather than being dropped. Plus a ``share_of_positives`` column.
        Despite the docstring above, **no precision column is returned**: only
        recall, the counts behind it, and the notes.

    # why: every category gets a row even with zero positives. A missing row
    # reads as an oversight; an explicit "no test paragraphs in this category"
    # row records that the test set never exercised it, which is itself a
    # finding about the slice (F-2 fixed six categories; the exhibits do not
    # populate them evenly).
    #
    # why: the n_pos >= 20 cut in the `note` column is a readability hint, not
    # a statistical rule -- it only decides whether the row prints "few
    # positives; interval will be wide". The actual interval comes from
    # `category_intervals`. UNDOCUMENTED - no source for 20 specifically; it
    # is roughly where the docstring's "12 positives -> 25 points wide"
    # illustration stops being alarming.
    """
    from safedoc.config import CONFIDENTIAL_CATEGORIES

    rows = []
    # why: these three masks are forced to plain numpy bool before any `&`.
    # `label` is nullable Int8 and `label_category` is a pyarrow string that is
    # NULL on every negative paragraph -- a negative has no category -- so the
    # comparisons below yield pd.NA, and `NA & False` raises "boolean value of
    # NA is ambiguous" rather than evaluating to False. Filling first states
    # the intended reading: a paragraph with no category is not in any
    # category.
    flagged = (df[score_col] >= threshold).fillna(False).to_numpy(dtype=bool)
    is_positive = (df[label_col].astype("Int8") == 1).fillna(False).to_numpy(dtype=bool)

    for category in CONFIDENTIAL_CATEGORIES:
        in_category = is_positive & (
            (df[category_col] == category).fillna(False).to_numpy(dtype=bool)
        )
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

    Args:
        df: Paragraph frame.
        threshold: Operating point.
        model: Model arm label, copied into every row.
        n_resamples: Bootstrap draws per category. Note this defaults to
            10,000 -- six categories times 10,000 resamples is the slowest
            call in the module.
        seed: Fixed, and the SAME seed for every category, so the six
            intervals are drawn from identical document sequences and are
            comparable to each other rather than independently noisy.
        **cols: Column-name overrides: ``score_col``, ``label_col``,
            ``category_col``, ``doc_col``.

    Returns:
        One row per category: ``n_positive``, ``n_documents``, ``recall``,
        ``ci_low``, ``ci_high``, ``ci_width``. Empty categories get a short
        row with ``recall``/``ci_low``/``ci_high`` as None and **no**
        ``n_documents`` or ``ci_width`` key, so the resulting frame has NaN in
        those cells for empty categories.

    Raises:
        KeyError: if a named column is absent.

    # why: `**cols` instead of named keyword arguments. It silently ignores a
    # misspelled column name and falls back to the default, so a typo here
    # produces a KeyError deeper in, or worse, intervals computed on the
    # wrong column. Prefer passing nothing and using the defaults.
    #
    # why: nothing in scripts/ calls this -- scripts/50_train_evaluate.py
    # reports `by_category` recall without intervals. The per-category
    # intervals have never been published, so there is no frozen number
    # depending on this function's behaviour. That is also how the nullable-
    # mask bug in the subset filter below survived undetected until it was
    # fixed; see the comment there.
    """
    from safedoc.config import CONFIDENTIAL_CATEGORIES
    from safedoc.eval.bootstrap import document_bootstrap

    score_col = cols.get("score_col", "score")
    label_col = cols.get("label_col", "label")
    category_col = cols.get("category_col", "label_category")
    doc_col = cols.get("doc_col", "doc_id")

    rows = []
    for category in CONFIDENTIAL_CATEGORIES:
        # why: same NA-ambiguity as `by_category`, and fixed the same way.
        # `label` is nullable Int8 and `label_category` is NULL on every
        # negative paragraph, so a bare `&` yields pd.NA and `df[mask]` raises
        # "boolean value of NA is ambiguous" on the pinned pandas 3.1.2.
        #
        # This fix cannot disturb the frozen R-9 headline, and the reason is
        # worth stating because an earlier note here claimed the opposite: the
        # bug made this function raise on every call, so it has never once
        # returned a number. R-9 came from `evaluate_slice` and
        # `rcps_threshold`, which this does not touch. A function that has
        # never completed cannot have produced a frozen result.
        subset = df[
            (df[label_col].astype("Int8") == 1).fillna(False).to_numpy(dtype=bool)
            & (df[category_col] == category).fillna(False).to_numpy(dtype=bool)
        ]
        if len(subset) == 0:
            rows.append({"model": model, "category": category, "n_positive": 0,
                         "recall": None, "ci_low": None, "ci_high": None})
            continue

        def _recall(d: pd.DataFrame) -> float:
            """Recall on an all-positive subset: the flagged fraction.

            Args:
                d: A document resample of `subset`. Every row is a positive
                    paragraph of one category, so the denominator is just
                    ``len(d)``.

            Returns:
                Fraction of rows at or above the threshold, or ``nan`` on an
                empty resample.
            """
            # why: this is recall only because `subset` was already filtered to
            # label == 1. It does not read `label` at all, so handing it an
            # unfiltered frame silently returns the FLAG RATE instead and the
            # number still looks like a plausible recall.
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
    delta: float = 0.025,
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

    `delta` defaults to 0.025, a one-sided 97.5% bound. The docstring
    previously argued for 0.10 on the grounds that at a few hundred validation
    paragraphs a tighter bound would drive the threshold to near zero and flag
    almost everything. That argument is withdrawn, because the code never
    implemented it: `delta` was recorded but not applied, every published
    threshold was in fact calibrated at 0.025, and the predicted collapse did
    not occur -- the best arm's threshold came out at 0.338, nowhere near
    zero. The default now matches what was actually run, and the worry is
    recorded as having been tested and not borne out rather than quietly
    dropped.

    Conformal risk control was considered and rejected: it controls only
    *expected* risk and yields a required empirical recall of
    target + 0.9/n, which is 0.45 points of margin at n=200 -- less than
    simply guessing a 3-point margin, despite sounding more rigorous.

    Learn-then-Test was also considered and rejected: its advantage is
    handling non-monotone risks, and recall in a scalar threshold is monotone
    by construction, so LTT's multiple-testing machinery buys nothing and
    costs a Bonferroni/Holm penalty. MAPIE's ``risk_control`` module
    implements both but was not used -- hand-rolling the rule was judged lower
    risk than resolving an unpinned scikit-learn dependency with four days
    left.

    Args:
        df: VALIDATION paragraphs. Must be real validation paragraphs (F-5).
        target_recall: The recall floor to certify. 0.90 is the project
            requirement; R-9 used this default.
        delta: The one-sided miss probability of the lower bound: the bound
            holds with probability ``1 - delta``. Converted to
            `document_bootstrap`'s two-sided `confidence` as
            ``1 - 2 * delta``.
        score_col: Score column; renamed to ``score`` internally.
        label_col: 0/1 label column; renamed to ``label``, rows with a null
            label are dropped first.
        doc_col: Cluster key; renamed to ``doc_id``.
        n_resamples: Bootstrap draws **per candidate threshold**.
        seed: Fixed, and reused for every candidate.

    Returns:
        A dict carrying ``threshold`` (the chosen operating point),
        ``certified`` (False on the fall-back path), the validation recall
        with its interval, the positives and documents it rested on,
        ``method``, a human-readable ``note``, and ``scan`` -- a DataFrame of
        every threshold tried with its recall and lower bound, which is what
        ``results/tables/threshold_calibration.{csv,md}`` is built from.

    Raises:
        ValueError: if the validation slice has no positives.

    # why: `certified` is computed by searching for the string "fell back" in
    # `note`. It is the field a caller must check before quoting the
    # threshold as guaranteeing anything, and it is derived from prose -- so
    # editing the wording of `note` breaks the flag. Keep them together.
    #
    # why: `delta` now drives the bound, and its DEFAULT WAS CHANGED from 0.10
    # to 0.025 to make that true without moving a published number. It was
    # previously recorded in the output and interpolated into `note` while the
    # bound actually came from `document_bootstrap`'s default
    # `confidence=0.95`, whose lower percentile is a one-sided 97.5% bound --
    # so every threshold in the repository, R-9's included, was calibrated at
    # delta = 0.025 while the note claimed 0.90. The arithmetic was the
    # stricter and more defensible of the two; only the label was wrong. So
    # the label is corrected to match the arithmetic, rather than the
    # arithmetic relaxed to match the label, which would have changed the
    # frozen thresholds.
    #
    # The conversion: `document_bootstrap` returns a two-sided interval at
    # `confidence`, so its lower end is a one-sided bound at
    # `1 - (1 - confidence) / 2`. Requiring that to equal `1 - delta` gives
    # `confidence = 1 - 2 * delta`.
    """
    from safedoc.eval.bootstrap import document_bootstrap, make_recall

    work = df[[score_col, label_col, doc_col]].dropna(subset=[label_col]).copy()
    work = work.rename(columns={score_col: "score", label_col: "label", doc_col: "doc_id"})
    work["label"] = work["label"].astype(int)
    if work["label"].sum() == 0:
        raise ValueError("cannot calibrate a threshold on a slice with no positives")

    # why: 201 points over [0, 1] = the score QUANTILES at every half
    # percentile, not an even grid over the score range. Quantiles keep the
    # candidate set dense where the scores actually are, which an even grid
    # would not for a model whose scores pile up near 0 or 1. `np.unique`
    # collapses ties, so a model with few distinct scores yields far fewer
    # than 201 candidates. UNDOCUMENTED - no source for 201; it is a
    # resolution choice, and a finer grid costs one full bootstrap per extra
    # candidate.
    candidates = np.unique(np.quantile(work["score"], np.linspace(0, 1, 201)))
    # why: DROP the q=0 quantile, which is exactly min(score). Because
    # `make_recall` thresholds with `score >= tau`, a threshold at the minimum
    # flags every paragraph, so recall and its lower bound are identically 1.0
    # and the descending scan ALWAYS stops there. That made the `chosen is
    # None` fallback below unreachable for every target <= 1.0 and
    # `certified` a constant True -- a pure-noise model on random scores was
    # certified at 90% recall. Found by an external audit, 2026-12-09; see
    # DECISIONS.md R-36. Keeping the floor out means failing to certify is
    # now expressible, which is the only way certification carries
    # information.
    if candidates.size > 1:
        candidates = candidates[candidates > candidates.min()]
    chosen, rows = None, []
    # why: descending, and it BREAKS at the first threshold that clears the
    # bound. Recall is monotone non-increasing in the threshold, so the first
    # hit scanning downwards is the largest qualifying threshold -- the RCPS
    # choice. The consequence for the artifact: `scan` holds only the
    # candidates tried UP TO the chosen one, not the whole curve, so
    # threshold_calibration.csv is a truncated scan by design.
    for tau in sorted(candidates, reverse=True):
        result = document_bootstrap(work, make_recall(tau), n_resamples=n_resamples,
                                    confidence=1 - 2 * delta, seed=seed)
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

    # why: recomputed rather than read out of `rows`, because the fall-back
    # path never bootstrapped the minimum candidate -- it was chosen precisely
    # because the scan ran out. One extra bootstrap keeps the reported
    # validation recall present on both paths.
    #
    # why: these validation figures are IN-SAMPLE for the threshold. The
    # threshold was selected on this very slice, so `validation_recall` is
    # optimistic as an estimate of the threshold's recall and is reported as
    # provenance for the operating point, not as a performance claim. The
    # performance claim comes from scoring the test slices once.
    # why: `confidence=1 - 2 * delta` matches the scan loop above. Omitting it
    # defaulted the final interval to 95% two-sided whatever `delta` was,
    # while `note` interpolated `{1 - delta:.0%}` -- so at delta=0.10 the text
    # claimed a 90% bound over a 97.5% one-sided one.
    final = document_bootstrap(work, make_recall(chosen), n_resamples=n_resamples,
                               seed=seed, confidence=1 - 2 * delta)
    return {
        "threshold": chosen,
        "certified": chosen is not None and "fell back" not in note,
        # why: CERTIFICATION WITHOUT ITS COST IS UNINFORMATIVE, and that is the
        # real defect behind the audit finding, not the dead fallback alone.
        # RCPS guarantees recall by lowering the threshold, so a model with no
        # signal at all certifies at 90% recall simply by flagging nearly
        # everything -- measured on random scores: certified=True at tau 0.0485
        # while flagging 94.0% of rows at FPR 0.936. `certified` is therefore
        # reported beside the share of rows it flags, so a reader can see what
        # the guarantee bought. The published `embed+mlp [synthetic-only]` arm
        # (tau 0.000103, FPR 0.884) is exactly this case and its caption said
        # only "calibrated by RCPS". See DECISIONS.md R-36.
        "flagged_share_at_threshold": float((work["score"] >= chosen).mean()),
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
