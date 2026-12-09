"""Writing results so a human can use them without reformatting.

Every table lands twice: a CSV for the record and a markdown block that can be
pasted straight into the report. A table someone has to reformat by hand has
cost more time than it saved, and with a four-day deadline that cost is real.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from safedoc.config import TABLES

# Columns that are proportions and should print as percentages.
_RATE_COLUMNS = {
    "precision", "recall", "f1", "f2", "prevalence", "false_positive_rate",
    "average_precision", "roc_auc", "raw_agreement", "cohen_kappa",
    "positive_specific_agreement", "doc_sensitivity", "doc_specificity",
    "auc", "coverage", "recall_with_markers", "recall_markers_masked",
}


def _format(df: pd.DataFrame, *, decimals: int = 3) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype.kind in "fc" or col in _RATE_COLUMNS:
            out[col] = out[col].map(
                lambda v: "" if pd.isna(v) else f"{v:.{decimals}f}"
                if isinstance(v, (int, float)) else v
            )
    return out


def to_markdown(df: pd.DataFrame, *, decimals: int = 3) -> str:
    """Pipe-table markdown, with empty cells where a metric is undefined.

    `disable_numparse` keeps the fixed decimal places: without it tabulate
    re-parses "0.810" as a number and prints "0.81", so a column ends up with
    ragged precision.
    """
    return _format(df, decimals=decimals).to_markdown(
        index=False, disable_numparse=True
    )


def save_table(
    df: pd.DataFrame,
    name: str,
    *,
    caption: str = "",
    decimals: int = 3,
    directory: Path = TABLES,
) -> tuple[Path, Path]:
    """Write `name.csv` and `name.md`. Returns both paths.

    The CSV keeps full precision for any later recomputation; the markdown is
    rounded for reading.
    """
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f"{name}.csv"
    md_path = directory / f"{name}.md"

    df.to_csv(csv_path, index=False)

    lines = []
    if caption:
        lines += [f"**{caption}**", ""]
    lines.append(to_markdown(df, decimals=decimals))
    md_path.write_text("\n".join(lines) + "\n")
    return csv_path, md_path


def interval(point: float, low: float, high: float, *, decimals: int = 3) -> str:
    """Render an estimate with its interval, e.g. '0.871 [0.802, 0.928]'."""
    if pd.isna(point):
        return ""
    return f"{point:.{decimals}f} [{low:.{decimals}f}, {high:.{decimals}f}]"


def headline_table(
    metrics_df: pd.DataFrame,
    intervals: dict[tuple[str, str], dict] | None = None,
) -> pd.DataFrame:
    """The report's main results table: one row per model and slice.

    Prevalence sits next to every precision figure, because precision moves
    mechanically with the class ratio and the slices have different ones. Raw
    confusion counts are kept so a reader who prefers explicit error costs to
    F-scores can compute their own.
    """
    columns = [
        "slice_name", "model", "n_documents", "n_paragraphs", "n_positive",
        "prevalence", "threshold", "tp", "fp", "fn", "tn",
        "precision", "recall", "f2", "false_positive_rate",
        "average_precision", "roc_auc",
    ]
    out = metrics_df[[c for c in columns if c in metrics_df.columns]].copy()

    if intervals:
        for metric in ("recall", "precision", "f2"):
            rendered = []
            for row in out.itertuples():
                key = (row.slice_name, row.model)
                ci = (intervals.get(key) or {}).get(metric)
                rendered.append(
                    interval(ci["point"], ci["low"], ci["high"]) if ci else ""
                )
            out[f"{metric}_ci"] = rendered
    return out


def write_all(tables: dict[str, tuple[pd.DataFrame, str]]) -> pd.DataFrame:
    """Write a batch of tables and return an index of what was written."""
    rows = []
    for name, (df, caption) in tables.items():
        csv_path, md_path = save_table(df, name, caption=caption)
        rows.append({
            "table": name, "caption": caption, "rows": len(df),
            "csv": str(csv_path.relative_to(csv_path.parents[2])),
            "md": str(md_path.relative_to(md_path.parents[2])),
        })
    index = pd.DataFrame(rows)
    save_table(index, "00_index", caption="Tables written by the evaluation run")
    return index
