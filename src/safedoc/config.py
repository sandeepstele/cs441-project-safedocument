"""Project paths, environment, and global constants.

Every module imports paths from here rather than hard-coding them, so the
layout can move without touching the rest of the codebase.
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

for _p in (RAW, INTERIM, PROCESSED, MANIFESTS, TABLES, FIGURES, LOGS, EMBED_CACHE):
    _p.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT / ".env")


# --- Reproducibility ---------------------------------------------------------

SEED = 441
"""Global random seed. Pass to every estimator's random_state."""


# --- Credentials -------------------------------------------------------------


def sec_identity() -> str:
    """Return the SEC EDGAR User-Agent identity, or raise with instructions.

    The SEC requires a real name and working contact email on every request
    and asks clients to stay under 10 requests/second.
    https://www.sec.gov/os/accessing-edgar-data
    """
    value = (os.getenv("SEC_IDENTITY") or "").strip()
    if not value or "@" not in value:
        raise RuntimeError(
            "SEC_IDENTITY is not set in .env.\n"
            'Set it to your own name and NetID address, e.g.\n'
            '  SEC_IDENTITY="Jane Doe jdoe2@illinois.edu"\n'
            "The SEC requires a real contact on every EDGAR request."
        )
    return value


def require_env(name: str) -> str:
    """Return an environment variable, or raise a readable error."""
    value = (os.getenv(name) or "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set in .env (see .env.example).")
    return value


# --- Label taxonomy ----------------------------------------------------------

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
    "ucsf_mckinsey",
    "ucsf_mallinckrodt",
    "exhibit_ftc_microsoft",
    "exhibit_doj_google_2020",
    "exhibit_doj_google_2023",
    "edgar",
)
