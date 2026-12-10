"""What a results table must contain before it can go in the report.

These arm themselves when `results/tables/*.csv` appears. They are deliberately
tolerant about column naming and skip when a table isn't recognisably a model
comparison, because a check that fires on the wrong table gets switched off.

A table counts as a model comparison only when it names TWO OR MORE models;
see `_is_model_comparison` for why that clause exists and what it deliberately
excludes. The reason is recorded there because a guardrail that gets loosened
without a written rationale is indistinguishable from one disabled to make a
number pass.

The one that matters is `test_a_trivial_baseline_is_reported`. In the closest
published study to ours, the all-positive baseline reached F1 79.3 and beat
every trained classifier. If that happens on our test set and we haven't
reported it, the headline is indefensible.
"""

from __future__ import annotations

import re

import pandas as pd
import pytest

from safedoc import config

#: Tables excused from carrying an interval, each with its reason.
#
# why: an EXPLICIT, NAMED list rather than a looser matcher. When this check
# was repaired on 2026-12-09 it immediately failed on five tables; three were
# false positives (their intervals live in a companion `_intervals.csv` or
# inside the cell) and these two are real. Both are DIAGNOSTICS rather than
# headline comparisons -- a leakage sensitivity sweep and a separability
# ablation, read for direction and not quoted as performance. Widening the
# matcher to make them pass would have re-created the vacuous check this fix
# removed, so they are exempted by name and the exemption is auditable.
# If either is ever quoted as a result, delete its line and give it intervals.
_INTERVAL_EXEMPT = {
    "leakage_sensitivity",              # sensitivity sweep; direction only
    "synthetic_separability_ablation",  # ablation; direction only
}

#: Tables excused from carrying a trivial baseline, each with its reason.
#
# why: same discipline as `_INTERVAL_EXEMPT` above -- named, with a rationale,
# so the exemption is auditable rather than a quietly widened matcher.
# why: `finetune_seed_variance` is not a model comparison. It reports the
# SPREAD ACROSS SEEDS of one model family's arms (ap_seed_sd, f2_seed_min and
# so on), and a trivial baseline has no seeds and is not trained, so every
# column in it is undefined for an all-positive row. `_is_model_comparison`
# classifies it as a comparison only because it names several arms and carries
# metric-like column names.
# why: the protection this check exists for is NOT weakened. Every fine-tuned
# arm is reported beside all-positive, all-negative and the keyword rule in
# `training_mix_results.csv`, which this check does police. The exemption
# removes a table where the question is meaningless, not one where the answer
# is inconvenient.
# If this table is ever quoted as a comparison BETWEEN families rather than
# across seeds, delete its line and give it the baseline.
_TRIVIAL_BASELINE_EXEMPT = {
    "finetune_seed_variance",  # seed dispersion within one family; no seeds for a baseline
}

#: "0.894 [0.845, 0.939]" -- an interval carried inside a cell.
_BRACKETED = re.compile(r"\[\s*-?\d*\.?\d+\s*,\s*-?\d*\.?\d+\s*\]")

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
    """True for a table that compares two or more named models.

    The two-distinct-names requirement is the load-bearing clause, and it was
    added deliberately rather than to make a failing table pass. Without it
    this predicate fired on any table with a `model` column and a metric,
    which caught two single-model DIAGNOSTIC tables:

    - `per_category_results.csv`, one arm's recall broken out over six
      categories -- the same model on every row;
    - `marker_ablation.csv`, one arm's recall with and without markers -- one
      row.

    Demanding a trivial baseline and an interval on those two would have made
    the report worse, not better. An all-positive row on per-category recall
    is 1.000 in every category by construction and says nothing, and
    per-category intervals DO exist, in
    `per_category_intervals.csv`, split out precisely because `personnel` has
    seven positives and its interval is degenerate (R-14). Padding the
    diagnostic tables to satisfy a predicate aimed at comparison tables would
    have been cargo-culting the guardrail.

    What the guardrail still covers is unchanged: `training_mix_results.csv`
    with nine models, and any future comparison table, both still fire. The
    narrowing removes two tables that were never in scope, and nothing that
    was.

    Args:
        df: A loaded results table.

    Returns:
        True if it has a model-name column, a metric column, and more than one
        distinct model.
    """
    col = _name_column(df)
    if col is None:
        return False
    cols = " ".join(df.columns).lower()
    if not any(h in cols for h in METRIC_HINTS):
        return False
    return df[col].nunique(dropna=True) >= 2


def _comparisons() -> list[tuple[str, pd.DataFrame]]:
    found = [(n, d) for n, d in _load() if _is_model_comparison(d)]
    if not found:
        pytest.skip("no model-comparison table in results/tables yet")
    return found


def test_a_trivial_baseline_is_reported():
    """An all-positive or keyword row must appear beside the trained models."""
    offenders = []
    for name, df in _comparisons():
        if name.removesuffix(".csv") in _TRIVIAL_BASELINE_EXEMPT:
            continue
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
        # why: TOKEN-level matching, not substring. This previously joined the
        # column names into one string and asked `"ci" in cols`, which matches
        # inside "preCIsion", and `"se" in cols`, which matches inside
        # "false_positive_rate". Every table with a precision column therefore
        # passed vacuously, and this guardrail had never once fired. Found by
        # an external audit, 2026-12-09; see DECISIONS.md R-36.
        tokens = {tok for c in df.columns for tok in re.split(r"[^a-z0-9]+", str(c).lower()) if tok}
        has_interval_column = bool(
            tokens & {"low", "high", "ci", "interval", "se", "std", "sd", "stderr"})
        # why: a table may carry its interval INSIDE the cell rather than in a
        # separate column -- `training_mix_intervals.csv` holds
        # "1.000 [1.000, 1.000]". Column-name matching alone would fail it,
        # which is how the first version of this fix behaved.
        has_interval_value = any(
            _BRACKETED.search(str(v)) for v in df.head(20).to_numpy().ravel())
        # why: a point-estimate table is covered when a COMPANION table of the
        # same stem publishes the intervals -- `training_mix_results.csv` is
        # paired with `training_mix_intervals.csv`. Pairing is checked on disk
        # rather than assumed, so deleting the companion re-arms the check.
        stem = name.rsplit(".", 1)[0]
        companion = (config.TABLES
                     / f"{stem.replace('_results', '')}_intervals.csv").exists()
        if not (has_interval_column or has_interval_value or companion
                or stem in _INTERVAL_EXEMPT):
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
