"""What a results table must contain before it can go in the report.

These arm themselves when `results/tables/*.csv` appears. They are deliberately
tolerant about column naming and skip when a table isn't recognisably a model
comparison, because a check that fires on the wrong table gets switched off.

The one that matters is `test_a_trivial_baseline_is_reported`. In the closest
published study to ours, the all-positive baseline reached F1 79.3 and beat
every trained classifier. If that happens on our test set and we haven't
reported it, the headline is indefensible.
"""

from __future__ import annotations

import pandas as pd
import pytest

from safedoc import config

TRIVIAL = ("all_positive", "all-positive", "allpositive", "majority",
           "always_flag", "trivial", "constant", "keyword", "random")
METRIC_HINTS = ("f1", "f2", "fbeta", "recall", "precision", "ap", "auc")


def _tables() -> list:
    return sorted(config.TABLES.glob("*.csv"))


def _load() -> list[tuple[str, pd.DataFrame]]:
    out = []
    for p in _tables():
        try:
            out.append((p.name, pd.read_csv(p)))
        except Exception:
            continue
    return out


def _name_column(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if c.lower() in ("model", "name", "approach", "system", "method", "config"):
            return c
    return None


def _is_model_comparison(df: pd.DataFrame) -> bool:
    if _name_column(df) is None:
        return False
    cols = " ".join(df.columns).lower()
    return any(h in cols for h in METRIC_HINTS)


def _comparisons() -> list[tuple[str, pd.DataFrame]]:
    found = [(n, d) for n, d in _load() if _is_model_comparison(d)]
    if not found:
        pytest.skip("no model-comparison table in results/tables yet")
    return found


def test_a_trivial_baseline_is_reported():
    """An all-positive or keyword row must appear beside the trained models."""
    offenders = []
    for name, df in _comparisons():
        col = _name_column(df)
        names = " ".join(str(v).lower() for v in df[col])
        if not any(t in names for t in TRIVIAL):
            offenders.append(f"  {name}: models are {sorted(set(df[col]))}")
    assert not offenders, (
        "a model-comparison table reports no trivial baseline. In the closest "
        "published study the all-positive baseline scored F1 79.3 and beat every "
        "trained classifier; omitting it makes the result indefensible:\n"
        + "\n".join(offenders)
    )


def test_slice_level_tables_print_prevalence_beside_every_number():
    """The plan: slices are never pooled and prevalence is printed beside each."""
    offenders = []
    for name, df in _load():
        cols = [c.lower() for c in df.columns]
        if not any(c in ("slice", "split") for c in cols):
            continue
        if not any("prevalence" in c or c in ("n_positive", "n_pos", "base_rate") for c in cols):
            offenders.append(f"  {name}: columns {list(df.columns)}")
    assert not offenders, (
        "a per-slice table reports rates without prevalence or a positive count "
        "beside them; a precision is unreadable without it:\n" + "\n".join(offenders)
    )


def test_no_table_pools_the_slices_into_one_headline_number():
    pooled = {"all", "overall", "pooled", "combined", "total", "aggregate"}
    offenders = []
    for name, df in _load():
        for c in df.columns:
            if c.lower() in ("slice", "split"):
                bad = {str(v).lower() for v in df[c]} & pooled
                if bad:
                    offenders.append(f"  {name}: slice column contains {sorted(bad)}")
    assert not offenders, (
        "slices are pooled into a single number. The plan forbids this: the test "
        "slices have different prevalence and different provenance, so a pooled "
        "number means nothing:\n" + "\n".join(offenders)
    )


def test_headline_numbers_carry_an_interval():
    """A point estimate on 150 paragraphs without an interval overstates itself."""
    offenders = []
    for name, df in _comparisons():
        cols = " ".join(df.columns).lower()
        if not any(k in cols for k in ("low", "high", "ci", "interval", "se", "std")):
            offenders.append(f"  {name}: columns {list(df.columns)}")
    assert not offenders, (
        "a model-comparison table reports point estimates with no interval. At "
        "n~150 the 95% CI on F1 is about +/-5 points, so a bare point estimate "
        "invites a conclusion the data cannot support:\n" + "\n".join(offenders)
    )


def test_every_table_has_a_markdown_twin_for_the_report():
    """Agreed with the code owner: every number lands as CSV *and* pasteable markdown.

    Human hours are the binding constraint on this project; a table someone has
    to reformat by hand has cost more than it saved.
    """
    missing = [
        p.name for p in _tables()
        if not (p.with_suffix(".md").exists() or p.with_suffix(".txt").exists())
    ]
    if not _tables():
        pytest.skip("no tables yet")
    assert not missing, (
        "tables with no markdown twin beside them: " + ", ".join(missing)
    )


# --- the file-drawer rule -------------------------------------------------------

DIAGNOSTIC_LOG = config.RESULTS / "diagnostics_log.csv"


def test_every_diagnostic_run_is_logged_whether_or_not_it_was_reported():
    """A diagnostic that was run and quietly dropped is the file-drawer problem.

    The registry is the evidence that nothing was run, disliked and discarded.
    Each row: name, date, slice, outcome, and whether it reached the report.
    """
    if not DIAGNOSTIC_LOG.exists():
        pytest.skip("no diagnostics log yet — create it with the first diagnostic")
    df = pd.read_csv(DIAGNOSTIC_LOG)
    required = {"diagnostic", "date", "outcome", "reported"}
    missing = required - {c.lower() for c in df.columns}
    assert not missing, f"diagnostics log lacks columns {sorted(missing)}"
    assert len(df), "diagnostics log exists but is empty"

    cols = {c.lower(): c for c in df.columns}
    blank = df[df[cols["outcome"]].isna()]
    assert blank.empty, (
        f"{len(blank)} diagnostic(s) logged with no outcome — an unfinished row "
        "is indistinguishable from a suppressed one"
    )


def test_the_confound_diagnostics_are_all_accounted_for():
    """The five pre-declared confound diagnostics must each have a row."""
    if not DIAGNOSTIC_LOG.exists():
        pytest.skip("no diagnostics log yet")
    df = pd.read_csv(DIAGNOSTIC_LOG)
    cols = {c.lower(): c for c in df.columns}
    logged = " ".join(str(v).lower() for v in df[cols["diagnostic"]])
    expected = {
        "threshold quantile position": ("quantile", "threshold_position"),
        "text quality by slice": ("text_quality", "ocr", "quality"),
        "provenance style probe": ("provenance", "style"),
        "off-diagonal cell": ("off_diagonal", "off-diagonal", "cell"),
        "within-exhibit transfer floor": ("transfer", "shift_floor", "within"),
    }
    missing = [
        name for name, keys in expected.items() if not any(k in logged for k in keys)
    ]
    assert not missing, (
        "pre-declared confound diagnostics with no row in the log: "
        + ", ".join(missing)
        + ". Declaring them and then not logging them is the file-drawer problem."
    )
