"""Writing results so a human can use them without reformatting.

Every table lands twice: a CSV for the record and a markdown block that can be
pasted straight into the report. A table someone has to reformat by hand has
cost more time than it saved, and with a four-day deadline that cost is real.

What this module produces
-------------------------
``results/tables/<name>.csv`` and ``results/tables/<name>.md`` for whatever
name the caller passes. ``safedoc.config.TABLES`` is the default directory and
it is created on import of ``config``.

Names actually written, verified against ``results/tables/``:
``training_mix_results``, ``training_mix_intervals``, ``detectable_difference``,
``significance_tests``, ``holm_correction``, ``per_category_results``,
``per_category_intervals``, ``per_source_results``, ``shortcut_battery``,
``source_probe``, ``marker_ablation``, ``strip_audit_*``,
``annotator_structure``, ``agreement_models_<slice>``, ``paragraph_corpus``,
``final_slices``, ``pdf_extractor_comparison``.

# why: SUPERSEDED. This list previously named ``headline_results``,
# ``per_category_recall``, ``document_level``, ``threshold_calibration`` and
# ``edgar_corpus`` as "the current set". None of those five has ever been
# written: `git log --all` finds no commit adding any of them. The first four
# are outputs of scripts/50_train_evaluate.py, which has never run to
# completion -- every reported number comes from scripts/55_training_mix.py
# instead. ``edgar_corpus`` belongs to scripts/12_fetch_edgar.py, which
# HAS now run (2026-12-09): SEC_IDENTITY was set, the script produced
# edgar_train.parquet and edgar_test.parquet, and edgar_corpus.csv exists.
# This clause is corrected rather than deleted because the surrounding note
# is a dead-name audit and the name is no longer dead. Two of the dead names are read at
# RUNTIME and degrade silently: scripts/60_demo.py reads
# ``threshold_calibration.csv`` for the frozen threshold and falls back to an
# uncalibrated 0.5 when it is absent, which is always.
#
# why: four tracked tables have no producer at all -- ``text_quality_by_source``,
# ``synthetic_only_results``, ``synthetic_only_intervals`` and
# ``synthetic_separability_ablation`` appear in no save_table call anywhere in
# src/ or scripts/. They were written by ad-hoc runs, which is the same gap
# scripts/57_strip_audit.py was created to close for the strip audit. Under
# rule 6 their numbers are not quotable until a script produces them.

What it reads
-------------
Nothing. DataFrames are handed in.

Who calls it
------------
``save_table`` is the one widely used entry point:
``scripts/12_fetch_edgar.py``, ``scripts/30_build_paragraphs.py``,
``scripts/45_agreement.py``, ``scripts/48_finalise_slices.py``,
``scripts/50_train_evaluate.py``, ``scripts/55_training_mix.py``,
``scripts/56_shortcut_battery.py``.

Decisions baked in
------------------
* **The CSV is the record and keeps full precision; the markdown is for
  reading and is rounded.** Never recompute from the markdown.
* **Rounding is fixed-decimal, not significant-figure**, and it is applied at
  write time only.

# why: PROVENANCE IS NOT WRITTEN HERE. CLAUDE.md rule 5 requires the git
# commit, input paths, parameters, timestamp and row count beside every
# artifact, and `save_table` writes none of them -- it emits a bare CSV and a
# bare markdown block. The scripts carry that burden themselves, into
# `results/logs/*.json` (see scripts/56_shortcut_battery.py, which writes
# shortcut_battery.json next to its two tables). A table written through this
# module with no companion log is therefore an untraceable number, and
# `write_all`'s index records only the caption and row count, not the commit.
#
# why: `headline_table` and `write_all` have no caller anywhere in scripts/,
# tests/ or src/. The published headline table is assembled by
# scripts/50_train_evaluate.py from `metrics.results_table` and written with
# `save_table` directly, so the column list and interval rendering in
# `headline_table` are NOT what produced the reported table. Do not assume a
# published column order came from here.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from safedoc.config import TABLES

# Columns that hold a proportion, so they are formatted even when the column's
# dtype is not float.
#
# why: this comment previously read "should print as percentages". They do not
# print as percentages -- `_format` emits a fixed-decimal proportion such as
# "0.810". Corrected here so nobody reads a 0-1 column as a percentage.
#
# why: this set only ever matters for a column whose dtype is NOT float or
# complex, because `_format` formats those anyway on dtype alone. It catches
# the object-dtype and nullable-dtype columns that arrive when a metric was
# None for one row -- e.g. `average_precision` on an all-negative slice, which
# makes the whole column object dtype. A rate column missing from this set
# prints unrounded in that situation, with ragged precision down the column.
_RATE_COLUMNS = {
    "precision", "recall", "f1", "f2", "prevalence", "false_positive_rate",
    "average_precision", "roc_auc", "raw_agreement", "cohen_kappa",
    "positive_specific_agreement", "doc_sensitivity", "doc_specificity",
    "auc", "coverage", "recall_with_markers", "recall_markers_masked",
}


def _format(df: pd.DataFrame, *, decimals: int = 3) -> pd.DataFrame:
    """Round every numeric cell to a fixed-width string, for display only.

    Args:
        df: Any frame. Not mutated.
        decimals: Decimal places. 3 throughout the project, which is enough
            to distinguish the reported recalls (R-9 quotes figures like
            0.928 and 0.921) without implying precision the intervals do not
            support -- the half-widths are 2-5 points wide.

    Returns:
        A copy whose formatted columns hold STRINGS. Null cells become ``""``,
        which is how an undefined metric reaches the table as an empty cell
        rather than as "nan" or "0.000". Non-numeric values pass through
        unchanged.
    """
    # why: the output is strings, so the result is for writing only. Never
    # feed a _format'ed frame back into a computation; `save_table` writes the
    # CSV from the ORIGINAL frame and only the markdown from this one, which
    # is what keeps full precision in the record.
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

    Args:
        df: Any frame.
        decimals: Passed to `_format`.

    Returns:
        A markdown pipe table, no index column.

    Raises:
        ImportError: ``to_markdown`` requires ``tabulate``; pandas raises if
            it is not installed.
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

    Args:
        df: The table.
        name: Basename, no extension. Reused as the filename, so it is the
            key a report cites a table by -- changing it orphans references.
        caption: Bolded line above the markdown table. Not written into the
            CSV, so the CSV carries no description of itself.
        decimals: Markdown rounding; the CSV is unaffected.
        directory: Output directory, created if absent. Defaults to
            ``results/tables/``.

    Returns:
        ``(csv_path, md_path)``.

    Raises:
        OSError: if the directory cannot be created or written.

    # why: OVERWRITES without warning, and that is the intended behaviour --
    # a re-run must replace its table rather than accumulate variants, so
    # that no stale figure survives beside the current one (CLAUDE.md rule 7).
    # The cost is that the previous numbers are gone unless git has them:
    # commit a table before re-running if the old values still matter.
    #
    # why: writes no provenance. See the module docstring -- the caller must
    # write the commit, inputs and timestamp itself or the number cannot be
    # quoted.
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
    """Render an estimate with its interval, e.g. '0.871 [0.802, 0.928]'.

    Args:
        point: The point estimate.
        low: Interval lower bound.
        high: Interval upper bound.
        decimals: Decimal places for all three.

    Returns:
        ``"point [low, high]"``, or ``""`` when `point` is null.
    """
    # why: only `point` is null-checked. A defined point with a nan bound --
    # which document_bootstrap returns when no resample produced a finite
    # statistic -- renders literally as "0.871 [nan, nan]". That is the
    # honest output: it says the interval is missing instead of hiding a
    # number that has none, and "nan" in a report column is a visible prompt
    # to go and check `n_valid`.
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

    Args:
        metrics_df: Usually ``metrics.results_table`` output. Columns absent
            from it are skipped rather than raising, so a partial frame
            produces a narrower table silently.
        intervals: Optional, keyed ``(slice_name, model)`` -> metric name ->
            a dict with ``point``/``low``/``high`` (i.e. a
            ``document_bootstrap`` result). Only ``recall``, ``precision`` and
            ``f2`` are rendered, into new ``<metric>_ci`` columns; a missing
            key gives an empty cell.

    Returns:
        A new frame. ``f1``, ``brier`` and ``average_precision``'s interval
        are deliberately not in the column list.

    # why: unused. See the module docstring -- the published headline table
    # was written straight from `metrics.results_table`, so this function's
    # column selection has never been exercised and should not be cited as
    # the report's schema.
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
    """Write a batch of tables and return an index of what was written.

    Args:
        tables: ``name -> (frame, caption)``. Written in dict order.

    Returns:
        The index frame: one row per table with its caption, row count and
        the two relative paths. It does NOT list itself.

    Raises:
        ValueError: from ``relative_to`` if `save_table`'s default directory
            was changed to one less than two levels deep -- see below.

    # why: unused anywhere in the repo. The scripts call `save_table`
    # per table and print their own summaries.
    """
    rows = []
    for name, (df, caption) in tables.items():
        csv_path, md_path = save_table(df, name, caption=caption)
        rows.append({
            "table": name, "caption": caption, "rows": len(df),
            # why: `parents[2]` is the repo root only because the path is
            # ROOT/results/tables/<name>.csv. It is positional, not resolved
            # against safedoc.config.ROOT, so it silently depends on
            # save_table's default directory being exactly two levels below
            # the root. The index records relative paths so the artifact is
            # readable from a checkout at any location.
            "csv": str(csv_path.relative_to(csv_path.parents[2])),
            "md": str(md_path.relative_to(md_path.parents[2])),
        })
    index = pd.DataFrame(rows)
    # why: "00_index" sorts to the top of a directory listing, which is the
    # whole reason for the numeric prefix. It is written through save_table
    # like any other table and so is absent from its own listing.
    save_table(index, "00_index", caption="Tables written by the evaluation run")
    return index
