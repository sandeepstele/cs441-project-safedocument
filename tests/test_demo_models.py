"""Check model selection and review boundaries against local fixtures.

Pytest exercises the demo catalog with dummy predictor bundles. Published
reference tables supply the expected R-49 cutoffs. No document data is read.
"""

import joblib
import numpy as np
import pytest

from safedoc.app.demo import classify_paragraphs, highlights, performance, summarize
from safedoc.app.models import KEYWORD, LEXICAL, MINILM, NAMES, load_choices


def test_selection_keeps_bundle_cutoffs_and_exact_references(tmp_path):
    """A MiniLM file sorting first must not take over the default or its metrics."""
    for file, arm, cutoff in [("a", MINILM, 0.00253), ("b", LEXICAL, 0.35)]:
        joblib.dump(dict(arm=arm, threshold=cutoff, model=object()), tmp_path / f"{file}.joblib")
    menu = load_choices(tmp_path, "minilm")
    assert list(menu) == [
        "TF-IDF + Logistic Regression",
        "MiniLM",
        "MiniLM HighRecall",
        "MiniLM · Fewer alerts",
        "Keyword rule",
    ]
    assert menu["MiniLM"].threshold == 0.0042
    assert menu["MiniLM HighRecall"].threshold == 0.00253
    assert "89.6%" in performance(menu["MiniLM"])
    assert "99.5%" in performance(menu["MiniLM HighRecall"])
    for choice in menu.values():
        row = choice.reference
        assert row.get("dataset", row.get("slice_name")) == "test_real_internal"
        assert "Test results · 1,100 paragraphs" in performance(choice)
    assert menu[NAMES[LEXICAL]].threshold == 0.35
    assert menu[NAMES[LEXICAL]].reference["model"] == LEXICAL
    assert menu[NAMES[KEYWORD]].threshold == 0.0001
    presets = [choice for choice in menu.values() if choice.model is menu[NAMES[MINILM]].model]
    assert sorted(choice.threshold for choice in presets) == [0.00253, 0.0042, 0.23]
    for choice in presets:
        assert float(choice.reference["threshold"]) == pytest.approx(choice.threshold, abs=0.00001)


@pytest.mark.parametrize(
    "threshold, scores",
    [
        (0.35, [0.30, 0.34, 0.35, 0.36, 0.40]),
        (0.0042, [0.001, 0.004, 0.0042, 0.0044, 0.006]),
        (0.0001, [0, 0.000095, 0.0001, 0.000105, 1]),
    ],
)
def test_review_is_symmetric_and_preserves_clear_at_low_cutoffs(threshold, scores):
    """Tiny thresholds still allow distinct clear, review and flagged states."""

    class Predictor:
        """Supply known scores in the same order as the sample paragraphs."""

        def predict_proba(self, paragraphs):
            """Return a two-column score matrix."""
            return np.column_stack((1 - np.array(scores), scores))

    doc = "\n\n".join(
        f"The library hosts a weekly writing workshop for local students in room {i}."
        for i in range(len(scores))
    )
    rows = classify_paragraphs(doc, Predictor(), "minilm", threshold)
    assert [row[2] for row in rows] == ["clear", "REVIEW", "REVIEW", "REVIEW", "FLAGGED"]


def test_short_paragraphs_are_visible_but_excluded_from_scoring():
    """Seven words stay grey while exactly eight enter the prediction batch."""
    blocks = [
        "Team,",
        "Our weekly staff meeting takes place on Monday",
        "please bring a paper copy with you",
        "The second meeting is on the following Friday.",
        "<Regards>",
    ]

    class Predictor:
        """Verify the batch before returning one flag and one clear result."""

        def predict_proba(self, paragraphs):
            """Reject a batch containing short text."""
            assert paragraphs == [blocks[1], blocks[3]]
            return np.array([[0.1, 0.9], [0.9, 0.1]])

    rows = classify_paragraphs("\n\n".join(blocks), Predictor(), "minilm", 0.35)
    assert [row[0] for row in rows] == blocks
    assert [row[2] for row in rows] == ["short", "FLAGGED", "short", "clear", "short"]
    html = highlights(rows)
    assert html.count("Too short for review") == 3
    assert html.count("Score ") == 2
    assert "&lt;Regards&gt;" in html
    assert (
        summarize(rows) == "1 of 2 paragraphs flagged (50%), 0 for review. 3 too short for review."
    )


def test_all_short_input_needs_no_predictor():
    """Short-only documents have visible results but no denominator."""
    rows = classify_paragraphs("Team,\n\nRegards,", None, "minilm", 0.35)
    assert highlights(rows).count("Too short for review") == 2
    assert "No paragraphs scored" in summarize(rows)
