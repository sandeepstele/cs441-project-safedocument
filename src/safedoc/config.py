"""Project paths, environment, and global constants.

Every module imports paths from here rather than hard-coding them, so the
layout can move without touching the rest of the codebase.

Produces the directory constants (DATA/RAW/.../EMBED_CACHE), the global SEED,
the two credential accessors, and the three controlled vocabularies that
`schema.validate` enforces: CONFIDENTIAL_CATEGORIES, SLICES and SOURCES.
Reads `.env` at the repository root.

Imported by essentially every module and script in the project, including
`schema.validate` (function-locally, to avoid pulling these import-time side
effects into a bare `import safedoc.schema`).

# why: IMPORTING THIS MODULE HAS SIDE EFFECTS. It creates eight directories
# on disk and loads `.env` into the process environment, at import time, not
# on first use. That is deliberate — every script can then assume its output
# directory exists — but it means `import safedoc.config` is not free, is not
# safe in a read-only filesystem, and will silently shadow a variable a caller
# set in their own environment only if `.env` defines it (python-dotenv does
# not override existing variables by default).
# why: ROOT is `parents[2]` of this file, i.e. src/safedoc/config.py ->
# src/safedoc -> src -> repo root. Moving this file one directory in either
# direction silently relocates every path in the project.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --- Paths -------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MANIFESTS = DATA / "manifests"

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
LOGS = RESULTS / "logs"

CACHE = ROOT / ".cache"
EMBED_CACHE = CACHE / "embeddings"

# why: created eagerly at import so no script has to mkdir before writing.
# Note what is absent from the list: DATA, RESULTS and CACHE themselves, which
# exist only as a side effect of `parents=True` on their children.
for _p in (RAW, INTERIM, PROCESSED, MANIFESTS, TABLES, FIGURES, LOGS, EMBED_CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# why: an explicit path rather than dotenv's search-upward default, so the
# same `.env` is loaded no matter which directory a script is run from —
# notebooks and `scripts/` run from different working directories.
# why: `.env` holds live API keys and is gitignored; `.env.example` is the
# committed template. Never print or log the values this loads.
load_dotenv(ROOT / ".env")


# --- Reproducibility ---------------------------------------------------------

# why: the VALUE is arbitrary (it matches the course number); what matters is
# that one constant is threaded through every splitter and estimator, so a
# rerun reproduces the same folds and the same fitted heads. Changing it
# invalidates the frozen result, because the headline arm's threshold was
# chosen under these exact splits (DECISIONS.md R-9, digest c7aa27d9b906).
# why: `SeedAveragedMLP` uses SEED + 0..4 for its five heads, so values within
# 5 of each other are not independent choices.
# why: this seeds scikit-learn only. PyTorch, Python's `random` and NumPy's
# global state are NOT seeded here, and sentence-transformers encoding is not
# bit-reproducible across CPU and GPU — hence the embedding cache in
# `models.embed_mlp`, which pins the vectors for a whole run instead.
SEED = 441
"""Global random seed. Pass to every estimator's random_state."""


# --- Credentials -------------------------------------------------------------


def sec_identity() -> str:
    """Return the SEC EDGAR User-Agent identity, or raise with instructions.

    The SEC requires a real name and working contact email on every request
    and asks clients to stay under 10 requests/second.
    https://www.sec.gov/os/accessing-edgar-data

    Returns:
        The SEC_IDENTITY string, stripped, for use as a User-Agent header.

    Raises:
        RuntimeError: If SEC_IDENTITY is unset, blank, or contains no "@",
            with instructions for setting it in `.env`.

    Note:
        DECISIONS.md O-2 tracked SEC_IDENTITY as an open item and is now
        CLOSED — the identity was set on 2026-12-09 and the pull produced
        R-19, the report's headline. The 10 requests/second rate limit is the
        SEC's, and this function does not enforce it — the caller must.
    """
    value = (os.getenv("SEC_IDENTITY") or "").strip()
    # why: "@" is the only format check, and it is deliberately weak — the
    # requirement is a REAL contact the SEC can reach, which no regex can
    # verify. The check exists to catch an unset or placeholder value before a
    # long EDGAR crawl starts, not to validate an address.
    # why: this value identifies a person to a third party. It is the one
    # place in the project where a real name and email intentionally leave the
    # machine, which is why it lives in gitignored `.env` and not in code.
    if not value or "@" not in value:
        raise RuntimeError(
            "SEC_IDENTITY is not set in .env.\n"
            'Set it to your own name and NetID address, e.g.\n'
            '  SEC_IDENTITY="Jane Doe jdoe2@illinois.edu"\n'
            "The SEC requires a real contact on every EDGAR request."
        )
    return value


def require_env(name: str) -> str:
    """Return an environment variable, or raise a readable error.

    Args:
        name: Variable to read, e.g. "ANTHROPIC_API_KEY".

    Returns:
        The value, stripped of surrounding whitespace.

    Raises:
        RuntimeError: If the variable is unset or blank. The message names the
            variable and points at `.env.example`; it never echoes the value.
    """
    # why: treats "" and whitespace as unset, because a key left blank in
    # `.env` is the common failure and would otherwise sail through to the API
    # client and fail there with an opaque auth error.
    value = (os.getenv(name) or "").strip()
    if not value:
        # why: the message deliberately contains the variable NAME only. This
        # is used for API keys and the error text reaches logs and transcripts.
        raise RuntimeError(f"{name} is not set in .env (see .env.example).")
    return value


# --- Label taxonomy ----------------------------------------------------------

# why: SIX categories, frozen as DECISIONS.md F-2 before any test paragraph
# was labelled, with the full rules in docs/labelling_guideline.md v1.0. The
# count and the names are load-bearing twice over: `schema.validate` rejects
# any other value, and the per-category precision/recall table is a reported
# result that replaced the cut twins experiment (U-4).
# why: personal data is excluded on purpose — existing PII tooling covers it,
# and mixing a privacy construct with a business-confidentiality construct
# would make the measurement uninterpretable (what would a kappa over the
# union mean?). That is a scope decision, not an oversight.
CONFIDENTIAL_CATEGORIES = (
    "unreleased_financials",
    "strategy_ma",
    "legal",
    "personnel",
    "product_ip",
    "deal_terms",
)
"""The six business categories that count as confidential under the labelling
guideline (docs/labelling_guideline.md). Personal data is deliberately excluded:
existing PII tools already cover it."""


# --- Data slices -------------------------------------------------------------

# why: test_real_internal is the HEADLINE slice — one metric (F2 at the frozen
# threshold), one slice, five pre-declared comparisons, Holm-corrected
# (DECISIONS.md F-4). The other test_* slices are reported but are not what
# the argument rests on.
# why: slices are never pooled into one headline. Precision and average
# precision both move with the class ratio, so a synthetic-slice number and an
# exhibit-slice number are not comparable and their average describes no
# population (see safedoc/eval/metrics.py).
# why: val_real is the ONLY slice a threshold or a calibrator may be fitted on
# (F-5), and test_* slices are evaluated exactly once per pre-declared
# configuration. The frozen test set and the reliability CSVs are not to be
# re-run or regenerated (CLAUDE.md hard constraints).
SLICES = (
    "train",
    "val_real",
    "test_real_internal",
    "test_real_public",
    "test_synthetic",
    "unsampled",
)
"""Frozen split names. `test_*` slices are evaluated exactly once per
pre-declared configuration.

`unsampled` holds paragraphs from test documents that the labelling budget
never reached. They are deliberately NOT part of any test slice: a test set
is the set of paragraphs that will be scored, and calling 1,570 unlabelled
paragraphs "test" would misstate what the headline number describes. They
cannot become training data either, since they come from test documents and
would leak."""

SOURCES = (
    "synthetic",
    # why: the two UCSF opioid-archive sources are TRAINING AND VALIDATION
    # ONLY, never test (DECISIONS.md F-1). That archive entered an ML
    # benchmark (OIDA-QA) in November 2025 whose paper names no collections,
    # so any McKinsey or Mallinckrodt document could be inside it —
    # harmless for training, disqualifying for a test set.
    "ucsf_mckinsey",
    "ucsf_mallinckrodt",
    # why: the exhibit_* sources are the test set, for the mirror-image
    # reason: no known ML dataset is built on these antitrust trial exhibits,
    # and they come from different companies in a different industry, which
    # makes them both benchmark-free and a harder, more informative test.
    "exhibit_ftc_microsoft",
    "exhibit_doj_google_2020",
    "exhibit_doj_google_2023",
    "edgar",
)
# Every value `schema.validate` accepts in the `source` column.
#
# why: a new source must be added here before any shard carrying it can be
# written, and its slice assignment is a decision, not a default — F-1 above
# is why UCSF and the trial exhibits sit on opposite sides of the train/test
# boundary. Adding a source without deciding its slice is how a
# benchmark-contaminated document reaches a test set.
