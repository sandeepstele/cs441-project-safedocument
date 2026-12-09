"""Agreement statistics, reported so that each number says what it is.

Three different quantities get computed here and they must not be confused:

1. **Human-human Cohen's kappa** on a sample of at least 50 paragraphs, with a
   document-level bootstrap interval. This is THE reliability coefficient and
   the only one the report may call inter-annotator agreement.
2. **Model-model agreement** on the full slice. A consistency check on the
   first pass. Two deterministic decoders have no sampling variability, so
   this is not a reliability coefficient.
3. **Model-vs-adjudicated agreement.** How good the first pass was. Not an
   accuracy ceiling.

Kappa also misleads at low prevalence: in one clinical dataset, raters who
agreed on 89% of cases still earned a kappa of 0.44. So raw agreement,
positive-specific agreement and the full 2x2 table are always printed beside
it, and the usual verbal scales for kappa ("substantial", "moderate") are
conventions with little evidence behind them and are not used.

What this module produces
-------------------------
Dicts and DataFrames. Through ``scripts/45_agreement.py``:

    results/tables/agreement_models_<slice>.{csv,md}   the consistency check
    the human adjudication queue CSV, and the blind reliability sample

What it reads
-------------
Two label columns in one frame, merged by the caller from
``data/interim/labels_<slice>_llm_a.jsonl`` and ``..._llm_b.jsonl``, plus a
document key. Nothing is read from disk here.

Who calls it
------------
``scripts/45_agreement.py`` (``agreement_report``, ``human_as_classifier``).
``disagreements`` and ``adjudication_sheet`` are used via that script's
queue-building path. Imports ``safedoc.eval.bootstrap`` for the kappa
interval and ``safedoc.eval.metrics.fbeta``.

Decisions baked in
------------------
* **``is_reliability`` is a required keyword.** The caller must say which of
  the three quantities above it is computing, and the answer is recorded in
  the output, so a model-model number cannot reach a table labelled as
  inter-annotator reliability (P-2, guideline section 5).
* **Kappa's interval is a document-level bootstrap**, the same resampling
  rule as every other interval in the project, because paragraphs within a
  document are not independent ratings.
* **Gwet's AC1 is not computed**, though the research note recommends it as
  a prevalence-robust companion and puts it at five lines of NumPy.
  # why: UNDOCUMENTED - no decision records why it was dropped. Deadline is
  # the likely reason. Its absence is why positive-specific agreement carries
  # the whole prevalence-robustness argument here.
* **Krippendorff's alpha is not computed either**, which for two annotators
  with no missing labels would land close to kappa anyway.

# why: Artstein & Poesio's "five chance agreements per category" rule puts the
# reliability sample needed for a rare class at roughly n*p^2 >= 5 -- about
# 500 items at 10% prevalence, 125 at 20%. The mandated sample is 50-60
# (``scripts/45_agreement.py:RELIABILITY_SAMPLE_SIZE`` is 60), which is far
# below that. The kappa this module computes is therefore reportable with its
# interval and is NOT a precise estimate; the interval is the honest part.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def contingency(a: np.ndarray, b: np.ndarray) -> pd.DataFrame:
    """The 2x2 table, always reported.

    Args:
        a: Annotator A's 0/1 labels.
        b: Annotator B's 0/1 labels, paired element-wise with `a`.

    Returns:
        A 2x2 frame with named axes, rows = A, columns = B. Always 2x2 even
        when one annotator used only one label.

    # why: "always reported" is the point of the function. Kappa, raw
    # agreement and positive-specific agreement are all summaries of these
    # four cells, and any of them can be misread on its own at this
    # prevalence -- the cells cannot. A reader given the table can compute
    # whichever coefficient they trust.
    """
    matrix = confusion_matrix(np.asarray(a).astype(int), np.asarray(b).astype(int),
                              labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=pd.Index(["A: not confidential", "A: confidential"], name="annotator_a"),
        columns=pd.Index(["B: not confidential", "B: confidential"], name="annotator_b"),
    )


def positive_specific_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Agreement restricted to the positive class.

    For a recall-first project with a rare positive class this is the single
    most informative agreement number: it asks how often, when one annotator
    says confidential, the other does too. Overall agreement is dominated by
    the easy negatives.

    Args:
        a: Annotator A's 0/1 labels.
        b: Annotator B's 0/1 labels, paired with `a`.

    Returns:
        ``2 * both_positive / (positives_a + positives_b)``, or ``nan`` when
        neither annotator marked anything positive.

    # why: the denominator is the two positive COUNTS summed, which is
    # algebraically the same as ``2*both + disagreements`` -- the standard
    # positive-agreement index (Cicchetti & Feinstein). The form here needs no
    # confusion matrix.
    #
    # why: this is the number that carries the low-prevalence argument. The
    # research note's worked example makes it concrete: 200 paragraphs at 92%
    # raw agreement and 11% prevalence give kappa 0.59 but positive-specific
    # agreement 0.64, while the SAME 92% raw agreement at 39% prevalence gives
    # kappa 0.83. Kappa moves with prevalence; this does not move as much, and
    # it is the quantity a recall-first reader actually wants.
    #
    # why: symmetric in its two arguments, unlike `human_as_classifier`. It
    # treats neither annotator as the truth, which is correct for a
    # reliability statistic -- there is no reference annotator.
    #
    # why: UNDOCUMENTED - the research note flags that the primary source for
    # this index (Cicchetti & Feinstein) could not be retrieved and that the
    # formula used there came from standard references rather than the paper.
    # Cite it as the positive-agreement index generally, not to that paper
    # specifically, unless someone checks it.
    """
    a = np.asarray(a).astype(int)
    b = np.asarray(b).astype(int)
    both = int(((a == 1) & (b == 1)).sum())
    denom = int((a == 1).sum() + (b == 1).sum())
    return float(2 * both / denom) if denom else float("nan")


def agreement_report(
    df: pd.DataFrame,
    *,
    col_a: str,
    col_b: str,
    doc_col: str = "doc_id",
    label_a: str = "A",
    label_b: str = "B",
    is_reliability: bool,
    n_bootstrap: int = 10_000,
    seed: int = 441,
) -> dict:
    """Full agreement report between two label columns.

    `is_reliability` must be set explicitly by the caller. It is recorded in
    the output so a downstream table cannot accidentally present a model-model
    number as an inter-annotator reliability coefficient.

    Args:
        df: Frame holding both label columns and `doc_col`.
        col_a: Annotator A's label column.
        col_b: Annotator B's label column.
        doc_col: Cluster key for the bootstrap.
        label_a: Display name for A in the ``comparison`` string.
        label_b: Display name for B.
        is_reliability: REQUIRED. True only for the blind human-human sample.
            False adds a ``caveat`` field to the output.
        n_bootstrap: Resamples for the kappa interval.
        seed: Fixed.

    Returns:
        A one-row-worth dict: ``comparison``,
        ``is_reliability_coefficient``, ``n_paragraphs``, ``n_documents``,
        ``raw_agreement``, ``cohen_kappa``, ``kappa_ci_low``,
        ``kappa_ci_high``, ``positive_specific_agreement``, both
        prevalences, ``n_disagreements``, plus ``caveat`` when
        ``is_reliability`` is False. When no paragraph has both labels, a
        two-key dict ``{"n": 0, "note": ...}`` instead -- note the key is
        ``n``, not ``n_paragraphs``, so a caller that always reads
        ``n_paragraphs`` will KeyError on an empty overlap.

    Raises:
        KeyError: if a named column is absent.

    # why: `is_reliability` is keyword-only and has no default, so the call
    # cannot compile without an answer. That is the mechanism enforcing P-2's
    # revision -- the project's most expensive available mistake is publishing
    # an LLM-LLM kappa as the inter-annotator reliability figure, and a
    # defaulted flag would let it happen silently.
    #
    # why: the two prevalences are both reported, not averaged. R-7 measured
    # them at roughly 10% and 34% for the two annotators -- they disagree
    # about the BASE RATE, not at the margin, and a single pooled prevalence
    # would conceal exactly that.
    """
    # why: drops any paragraph either annotator failed on (null label), so
    # `n_paragraphs` is the OVERLAP, not the slice size. A run with many
    # annotator errors shrinks this silently -- compare it against the slice
    # count before reading the agreement as corpus-wide.
    paired = df[[col_a, col_b, doc_col]].dropna(subset=[col_a, col_b])
    a = paired[col_a].astype(int).to_numpy()
    b = paired[col_b].astype(int).to_numpy()

    if len(a) == 0:
        return {"n": 0, "note": "no paragraphs labelled by both"}

    kappa = float(cohen_kappa_score(a, b))
    raw = float((a == b).mean())

    # Document-level bootstrap on kappa: paragraphs cluster inside documents,
    # so a paragraph-level interval would be too narrow.
    from safedoc.eval.bootstrap import document_bootstrap

    def _kappa(d: pd.DataFrame) -> float:
        """Cohen's kappa on one document resample.

        Args:
            d: A resample of `paired`.

        Returns:
            Kappa, or ``nan`` when either annotator used only one label in
            this resample, which makes the chance-agreement term degenerate.
        """
        # why: the single-class guard is not cosmetic. At roughly 10-30%
        # prevalence over 50-60 paragraphs, a document resample can easily
        # draw only negatives, and on that resample kappa is undefined
        # (scikit-learn's `replace_undefined_by` default is nan, but the
        # expected-agreement denominator also collapses). Returning nan lets
        # `document_bootstrap` drop the draw and count it in `n_valid`.
        #
        # why: so CHECK `n_valid` before quoting this interval. On a sample
        # this small with a rare positive class, a substantial share of
        # resamples can be discarded, and the percentile interval is then
        # computed over a biased-toward-mixed subset of the draws rather than
        # over all of them. The returned dict does not surface `n_valid` --
        # only `kappa_ci_low`/`high` -- so that diagnostic is currently
        # dropped on the floor here.
        x = d[col_a].astype(int).to_numpy()
        y = d[col_b].astype(int).to_numpy()
        if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
            return float("nan")
        return float(cohen_kappa_score(x, y))

    interval = document_bootstrap(paired, _kappa, doc_col=doc_col,
                                  n_resamples=n_bootstrap, seed=seed)

    out = {
        "comparison": f"{label_a} vs {label_b}",
        "is_reliability_coefficient": bool(is_reliability),
        "n_paragraphs": int(len(a)),
        "n_documents": int(paired[doc_col].nunique()),
        "raw_agreement": raw,
        "cohen_kappa": kappa,
        "kappa_ci_low": interval["low"],
        "kappa_ci_high": interval["high"],
        "positive_specific_agreement": positive_specific_agreement(a, b),
        "prevalence_a": float(a.mean()),
        "prevalence_b": float(b.mean()),
        "n_disagreements": int((a != b).sum()),
    }
    if not is_reliability:
        out["caveat"] = (
            "Consistency check between deterministic annotators. Not an "
            "inter-annotator reliability coefficient."
        )
    return out


def human_as_classifier(human_a: np.ndarray, human_b: np.ndarray) -> dict:
    """Score one annotator against the other as if they were a classifier.

    Gives a human recall and precision on the same paragraphs, which is the
    ceiling against which model numbers should be read. If a human reaches
    recall 0.85 against another human, a model at 0.80 is close to the limit
    of what the labels can show, not failing.

    Args:
        human_a: Treated as the PREDICTION.
        human_b: Treated as the ground TRUTH.

    Returns:
        ``human_precision``, ``human_recall``, ``human_f1`` and a ``note``.
        Precision and recall are ``nan`` when their denominator is zero.

    # why: NOT symmetric, unlike every other function in this module.
    # Swapping the arguments swaps precision and recall, because `a` is scored
    # against `b`. Neither annotator is actually the truth, so the choice of
    # which goes first is arbitrary and the resulting "ceiling" depends on it
    # -- R-7 measured positive rates of about 10% and 34% for the pair, so the
    # asymmetry here is large, not a rounding matter. Report which annotator
    # was placed in which role, or report both orderings.
    #
    # why: F1, not the project's F2. This is a descriptive ceiling rather than
    # a model score, and F1's symmetry suits a comparison whose precision/
    # recall split is already an artifact of argument order.
    #
    # why: this is a ceiling on what the LABELS can show, not on what the task
    # permits. A model could in principle exceed it by agreeing with the
    # adjudicated label where both annotators were wrong.
    """
    from safedoc.eval.metrics import fbeta

    a = np.asarray(human_a).astype(int)
    b = np.asarray(human_b).astype(int)
    tp = int(((a == 1) & (b == 1)).sum())
    fp = int(((a == 1) & (b == 0)).sum())
    fn = int(((a == 0) & (b == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    return {
        "human_precision": float(precision),
        "human_recall": float(recall),
        "human_f1": fbeta(precision, recall, beta=1.0),
        "note": "annotator A scored against annotator B; the ceiling for any model",
    }


def disagreements(df: pd.DataFrame, *, col_a: str, col_b: str) -> pd.DataFrame:
    """Paragraphs the two annotators split on, queued for adjudication.

    Ordered so a human works through the most informative first: cases where
    one annotator also flagged uncertainty come last, because those are
    expected to be hard and tell you less about the guideline.

    Args:
        df: Frame with both label columns. Optionally ``uncertain_a`` and
            ``uncertain_b``; the ordering is applied only when BOTH are
            present, otherwise the rows come back in input order with no
            warning.
        col_a: Annotator A's label column.
        col_b: Annotator B's label column.

    Returns:
        A copy holding only the rows where the two labels differ, with every
        original column preserved so the adjudicator sees the text and both
        reasons.

    # why: the sort is a STABLE sort on a boolean, so within each group the
    # input order survives. That matters for reproducibility of the queue: a
    # human part-way through a sheet gets the same ordering on a re-run.
    #
    # why: uncertainty-flagged cases go LAST rather than being dropped. They
    # are still real disagreements that need a label; they just teach less
    # about whether the guideline is clear, which is the secondary thing this
    # queue is being read for.
    """
    paired = df.dropna(subset=[col_a, col_b])
    out = paired[paired[col_a].astype(int) != paired[col_b].astype(int)].copy()
    if "uncertain_a" in out.columns and "uncertain_b" in out.columns:
        out["_flagged"] = out["uncertain_a"].fillna(False) | out["uncertain_b"].fillna(False)
        out = out.sort_values("_flagged").drop(columns="_flagged")
    return out


def adjudication_sheet(df: pd.DataFrame, *, col_a: str, col_b: str,
                       out_path=None) -> pd.DataFrame:
    """A CSV a human can fill in without reading any code.

    Deliberately plain: paragraph text, both labels, both reasons, and three
    empty columns to fill (``adjudicated_label``,
    ``adjudicated_category``, ``adjudicator_note``).

    No guideline text is written into the file. An earlier version of this
    docstring said "the guideline rule that settles most cases is quoted in
    the header row of the file" -- it is not, and nothing here writes it. The
    adjudicator needs ``docs/labelling_guideline.md`` open alongside.

    Args:
        df: Frame with both label columns; passed through `disagreements`.
        col_a: Annotator A's label column.
        col_b: Annotator B's label column.
        out_path: Written as CSV when given. With None the frame is returned
            and nothing is saved.

    Returns:
        The sheet. Columns are ``para_id``, ``doc_id``, ``text``, then
        whichever of the label/reason/category columns exist, then the three
        empty ones.

    Raises:
        KeyError: if ``para_id``, ``doc_id`` or ``text`` is absent -- those
            three are required, while the reason and category columns are
            included only if present.

    # why: the three fill-in columns are written as empty STRINGS, not NaN.
    # scripts/46_apply_labels.py accepts a row only when
    # ``adjudicated_label`` is both non-null and not whitespace, so an
    # untouched row is unambiguously untouched whether the human opened the
    # file in a spreadsheet or an editor.
    #
    # why: `text` goes into the sheet, which means this CSV contains real
    # internal paragraph text. It is a corpus artifact under the project's
    # privacy rule -- it stays off public repositories and is not pasted into
    # any hosted service.
    """
    sheet = disagreements(df, col_a=col_a, col_b=col_b)
    columns = ["para_id", "doc_id", "text"]
    columns += [c for c in (col_a, col_b, "reason_a", "reason_b",
                            "category_a", "category_b") if c in sheet.columns]
    sheet = sheet[columns].copy()
    sheet["adjudicated_label"] = ""
    sheet["adjudicated_category"] = ""
    sheet["adjudicator_note"] = ""
    if out_path:
        sheet.to_csv(out_path, index=False)
    return sheet
