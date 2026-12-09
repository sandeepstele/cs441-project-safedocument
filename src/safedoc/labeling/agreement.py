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
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def contingency(a: np.ndarray, b: np.ndarray) -> pd.DataFrame:
    """The 2x2 table, always reported."""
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
    """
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

    Deliberately plain: paragraph text, both labels, both reasons, one empty
    column to fill. The guideline rule that settles most cases is quoted in
    the header row of the file.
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
