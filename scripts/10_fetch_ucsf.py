#!/usr/bin/env python
"""Stage 10: download the real-document corpus from the UCSF Industry Documents Library.

These documents are the project's *real* training and validation material. They
are never used for a held-out test slice: the test slices come from court exhibits
and EDGAR filings so that evaluation documents pass through a different production
pipeline than the ones the models were fitted on.

Run it:

    .venv/bin/python scripts/10_fetch_ucsf.py                    # full targets
    .venv/bin/python scripts/10_fetch_ucsf.py --mckinsey-emails 10 \
        --mckinsey-docx 5 --mallinckrodt-emails 5                # smoke test

The script is idempotent. Raw text is cached under ``data/raw/ucsf/`` and the Solr
walk is cached beside it, so a second run with the same targets issues no network
requests at all, and raising a target downloads only the increment. Expect roughly
20-25 minutes for the default targets: the Mallinckrodt collection is 550k records
and the one-time metadata walk is 551 pages at one request per second.

Outputs
    data/raw/ucsf/<doc_id>.ocr              raw extracted text (gitignored)
    data/raw/ucsf/metadata.jsonl            Solr metadata for downloaded documents
    data/raw/ucsf/solr/*.jsonl.gz           cached collection walks (gitignored)
    data/raw/ucsf/_failures.json            IDs that are binary/missing, never retried
    data/manifests/ucsf_documents.jsonl     committed manifest: IDs, provenance, sha256

Paragraph segmentation and cleaning are deliberately *not* done here; they belong
to ``safedoc.text``, which consumes the manifest and the cached raw text.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:  # allow running from a checkout without installing
    sys.path.insert(0, str(_SRC))

from safedoc.config import SEED  # noqa: E402
from safedoc.data import ucsf  # noqa: E402

DEFAULT_TARGETS = {
    "mckinsey_emails": 400,
    "mckinsey_docx": 150,
    "mallinckrodt_emails": 250,
}
"""Chosen so the real corpus is email-dominated, matching the deployment setting
SafeDocument is motivated by, while keeping enough long-form memos (docx) that
document type can be reported as a slice rather than a confound."""


def _say(message: str = "") -> None:
    """Print and flush at once.

    The run takes tens of minutes and is normally redirected to a log, where
    Python's default block buffering would hide all progress until the process
    exits -- which is exactly when progress stops being useful.
    """
    print(message, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch UCSF Industry Documents Library documents (train/val only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mckinsey-emails",
        type=int,
        default=DEFAULT_TARGETS["mckinsey_emails"],
        metavar="N",
        help="McKinsey internal emails to download.",
    )
    parser.add_argument(
        "--mckinsey-docx",
        type=int,
        default=DEFAULT_TARGETS["mckinsey_docx"],
        metavar="N",
        help="McKinsey Word (.docx) memos and reports to download.",
    )
    parser.add_argument(
        "--mallinckrodt-emails",
        type=int,
        default=DEFAULT_TARGETS["mallinckrodt_emails"],
        metavar="N",
        help="Mallinckrodt litigation emails to download.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Seed for the sampling shuffle. Change it and you get a different corpus.",
    )
    parser.add_argument(
        "--throttle",
        type=float,
        default=ucsf.DEFAULT_THROTTLE_S,
        metavar="SECONDS",
        help="Minimum seconds between requests to each host.",
    )
    parser.add_argument(
        "--refresh-index",
        action="store_true",
        help="Re-walk the Solr collections even if a cached walk exists.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Clear the failure ledger and try previously unusable document IDs again.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Suppress progress bars (for log files and CI).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    targets = {
        "mckinsey_emails": args.mckinsey_emails,
        "mckinsey_docx": args.mckinsey_docx,
        "mallinckrodt_emails": args.mallinckrodt_emails,
    }

    ucsf.RAW_UCSF.mkdir(parents=True, exist_ok=True)

    # One limiter per host: the Solr walk and the S3 downloads are independently
    # rate-limited, so neither service sees more than one request per second.
    solr_limiter = ucsf.RateLimiter(args.throttle)
    s3_limiter = ucsf.RateLimiter(args.throttle)
    session = ucsf.make_session()

    manifest = ucsf.load_manifest()
    metadata_cache = ucsf.load_metadata_cache()
    failures = {} if args.retry_failed else ucsf.load_failures()

    _say(f"seed={args.seed}  throttle={args.throttle}s/request/host")
    _say(f"targets: {targets}\n")

    all_stats: list[ucsf.FetchStats] = []
    try:
        for key, target in targets.items():
            query = ucsf.QUERIES[key]
            _say(f"[{key}] q={query.solr_query!r} target={target}")
            stats = ucsf.fetch_collection(
                key,
                target,
                session=session,
                solr_limiter=solr_limiter,
                s3_limiter=s3_limiter,
                manifest=manifest,
                metadata_cache=metadata_cache,
                failures=failures,
                seed=args.seed,
                refresh_index=args.refresh_index,
                progress=not args.no_progress,
            )
            all_stats.append(stats)
            if stats.exhausted:
                _say(
                    f"[{key}] WARNING: only {stats.available} of {target} documents "
                    "could be fetched; candidate IDs were exhausted."
                )
            if stats.failed_ids:
                _say(f"[{key}] unusable IDs: {', '.join(stats.failed_ids)}")
    finally:
        # Persist whatever was fetched even if the run is interrupted: the caches
        # are the expensive artefact, and a half-finished run must still be
        # resumable without re-downloading.
        ucsf.write_metadata_cache(metadata_cache)
        ucsf.write_manifest(manifest)
        ucsf.save_failures(failures)

    _say("\n" + ucsf.format_summary(all_stats))
    _say(f"\nmanifest:  {ucsf.MANIFEST_PATH}  ({len(manifest)} documents)")
    _say(f"metadata:  {ucsf.METADATA_PATH}")
    _say(f"raw text:  {ucsf.RAW_UCSF}/<doc_id>.ocr")

    return 1 if any(s.exhausted for s in all_stats) else 0


if __name__ == "__main__":
    raise SystemExit(main())
