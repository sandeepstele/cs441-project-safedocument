"""Shared fixtures for the SafeDocument test suite.

The suite is meant to be run constantly while the project is being built:

    ./.venv/bin/python -m pytest -q

It is deliberately fast and offline. Nothing here downloads a model, hits an
API, or touches the network, so there is never a reason not to run it.
"""

from __future__ import annotations

import pytest

from safedoc.schema import Paragraph, to_frame


def make_paragraph(**overrides) -> Paragraph:
    """A schema-valid paragraph; override any field."""
    base = dict(
        para_id="doc001:p0000",
        doc_id="doc001",
        para_idx=0,
        source="edgar",
        slice="train",
        company_id="ACME",
        doc_type="press_release",
        group_id="ACME",
        text="Revenue for the quarter rose 4% to $1.2B.",
    )
    base.update(overrides)
    return Paragraph(**base)


@pytest.fixture
def para():
    return make_paragraph


@pytest.fixture
def small_frame():
    """Two paragraphs, one negative and one labelled positive."""
    return to_frame(
        [
            make_paragraph(),
            make_paragraph(
                para_id="doc001:p0001",
                para_idx=1,
                text="We plan to acquire Hampton Systems in Q1 for roughly $400M.",
                label=1,
                label_category="strategy_ma",
                label_source="human_a",
            ),
        ]
    )
