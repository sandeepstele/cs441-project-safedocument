#!/usr/bin/env python
"""Build the real-internal test slice from antitrust trial exhibits.

Downloads once-confidential internal corporate documents that became public
through litigation, extracts their text, and records a manifest. This is the
source of the project's headline number, so the stages are separable and every
one of them is resumable:

====================  ======================================================
stage                 what it does
====================  ======================================================
``probe``             Checks that each source serves a script, on 5 files per
                      case, before any bulk traffic. Writes nothing.
``discover``          Enumerates exhibits from the index pages; caches the
                      list to ``data/interim/exhibit_discovery.json``.
``download``          Fetches the PDFs. Skips anything already on disk.
``compare``           Runs pypdf against pdfplumber on the same 10 documents
                      and writes ``results/tables/pdf_extractor_comparison.md``.
``extract``           Extracts text for every PDF, classifies the genre, flags
                      production artifacts, writes the manifest.
====================  ======================================================

The manifest is committed; the PDFs and extracted text are not, because the
companies whose staff wrote these documents retain copyright. See the
redistribution note in the README.

Examples
--------
Verify access without downloading anything::

    .venv/bin/python scripts/11_fetch_exhibits.py probe

The whole pipeline::

    .venv/bin/python scripts/11_fetch_exhibits.py all

A single case, a few documents, for a smoke test::

    .venv/bin/python scripts/11_fetch_exhibits.py all \\
        --case ftc_microsoft --limit 5

This script does not clean text, strip production stamps, or cut paragraphs.
It stops at raw text plus the manifest; ``safedoc.text`` owns the next stage.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# Allow `python scripts/11_fetch_exhibits.py` without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safedoc.config import INTERIM, LOGS, ROOT, SEED  # noqa: E402
from safedoc.data import exhibits as ex  # noqa: E402

log = logging.getLogger("fetch_exhibits")

DISCOVERY_CACHE = INTERIM / "exhibit_discovery.json"
COMPARISON_JSON = LOGS / "pdf_extractor_comparison.json"
PROBE_JSON = LOGS / "exhibit_source_probe.json"


# --- helpers -----------------------------------------------------------------


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("pdfminer").setLevel(logging.ERROR)


def _relative(path: Path) -> str:
    """Render a path relative to the repository root, for the manifest."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _rule(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# --- stage: probe ------------------------------------------------------------


def stage_probe(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Check scripted access against every source before any bulk download.

    The DOJ ``/atr/media/<id>/dl`` links are redirect handlers rather than
    static files and it was not established in advance that they would serve a
    script, so they are probed first within each case.
    """
    _rule("STAGE 1  access pre-flight")
    session = ex.build_session()
    limiter = ex.HostRateLimiter(args.rate)
    rows = ex.probe_sources(args.probe_n, session, limiter)

    by_case: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_case[row["case"]].append(row)

    print(f"\nUser-Agent: {ex.USER_AGENT}\n")
    blocked: list[str] = []
    for case, case_rows in by_case.items():
        n_ok = sum(bool(r.get("ok") and r.get("is_pdf")) for r in case_rows)
        print(f"{case}  ({ex.CASES[case].court})")
        for row in case_rows:
            if row.get("ok"):
                print(
                    f"   OK   {row['exhibit_id']:<28} {row['link_kind']:<10} "
                    f"HTTP {row['status']}  {row['n_bytes']:>9,} B  "
                    f"{row['content_type']}  pdf={row['is_pdf']}"
                )
            else:
                print(
                    f"   FAIL {row['exhibit_id']:<28} {row['link_kind']:<10} "
                    f"{row.get('error', 'unknown error')}"
                )
        print(f"   -> {n_ok}/{len(case_rows)} served a PDF to a script\n")
        if n_ok == 0:
            blocked.append(case)

    PROBE_JSON.parent.mkdir(parents=True, exist_ok=True)
    PROBE_JSON.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"probe detail -> {_relative(PROBE_JSON)}")

    if blocked:
        print(f"\nWARNING: no file downloaded for {', '.join(blocked)}.")
        print("Investigate before running the bulk download.")
    else:
        print("\nAll sources tolerate scripted access. Safe to proceed.")
    return rows


# --- stage: discover ---------------------------------------------------------


def stage_discover(args: argparse.Namespace) -> dict[str, list[ex.ExhibitRef]]:
    """Enumerate exhibits from the index pages and cache the result."""
    _rule("STAGE 2  discovery")
    session = ex.build_session()
    limiter = ex.HostRateLimiter(args.rate)

    found: dict[str, list[ex.ExhibitRef]] = {}
    for case in args.case:
        refs = ex.discover(case, session, limiter)
        found[case] = refs
        prefixes = collections.Counter(
            "".join(c for c in r.exhibit_id[:5] if c.isalpha()) or "other" for r in refs
        )
        print(
            f"{case:<18} {len(refs):>4} exhibits on the index page   "
            f"prefixes: {dict(prefixes.most_common())}"
        )

    DISCOVERY_CACHE.parent.mkdir(parents=True, exist_ok=True)
    DISCOVERY_CACHE.write_text(
        json.dumps(
            {
                case: [
                    {
                        "exhibit_id": r.exhibit_id,
                        "case": r.case,
                        "source_url": r.source_url,
                        "index_title": r.index_title,
                        "filename_flags": list(r.filename_flags),
                    }
                    for r in refs
                ]
                for case, refs in found.items()
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"\ndiscovery cache -> {_relative(DISCOVERY_CACHE)}")
    return found


def load_discovery(cases: Sequence[str]) -> dict[str, list[ex.ExhibitRef]]:
    """Read the discovery cache, or raise a readable error if it is absent."""
    if not DISCOVERY_CACHE.exists():
        raise SystemExit(
            f"no discovery cache at {_relative(DISCOVERY_CACHE)}; run the `discover` stage first"
        )
    raw = json.loads(DISCOVERY_CACHE.read_text(encoding="utf-8"))
    out: dict[str, list[ex.ExhibitRef]] = {}
    for case in cases:
        out[case] = [
            ex.ExhibitRef(
                exhibit_id=r["exhibit_id"],
                case=r["case"],
                source_url=r["source_url"],
                index_title=r.get("index_title", ""),
                filename_flags=tuple(r.get("filename_flags", ())),
            )
            for r in raw.get(case, [])
        ]
    return out


# --- stage: download ---------------------------------------------------------


def stage_download(
    args: argparse.Namespace, found: dict[str, list[ex.ExhibitRef]]
) -> dict[str, dict[str, Any]]:
    """Fetch every discovered PDF that is not already on disk."""
    _rule("STAGE 3  download")
    session = ex.build_session()
    limiter = ex.HostRateLimiter(args.rate)
    from tqdm import tqdm

    summary: dict[str, dict[str, Any]] = {}
    for case, refs in found.items():
        if args.limit:
            refs = refs[: args.limit]
        counts = collections.Counter()
        for ref in tqdm(refs, desc=f"download {case}", unit="pdf"):
            destination = ex.exhibits_root() / case / f"{ref.exhibit_id}.pdf"
            already = destination.exists() and destination.stat().st_size > 0
            path = ex.download_pdf(ref, session, limiter, force=args.force)
            if path is None:
                counts["failed"] += 1
            elif already:
                counts["cached"] += 1
            else:
                counts["downloaded"] += 1
        summary[case] = {
            "n_found": len(refs),
            "n_downloaded": counts["downloaded"],
            "n_cached": counts["cached"],
            "n_failed": counts["failed"],
        }
        print(
            f"{case:<18} found {len(refs):>4}   new {counts['downloaded']:>4}   "
            f"cached {counts['cached']:>4}   failed {counts['failed']:>4}"
        )
    return summary


# --- stage: compare extractors ----------------------------------------------


def stage_compare(args: argparse.Namespace) -> str:
    """Compare pypdf against pdfplumber on the same sample and pick a default."""
    _rule("STAGE 4  extractor comparison")
    paths = [p for case in args.case for p in sorted((ex.exhibits_root() / case).glob("*.pdf"))]
    if not paths:
        raise SystemExit("no PDFs on disk; run the `download` stage first")

    sample = ex.sample_for_comparison(paths, n=args.compare_n)
    print(f"sampling {len(sample)} of {len(paths)} downloaded PDFs (seed {args.seed_note})\n")
    rows = ex.compare_extractors(sample)
    winner, rationale = ex.choose_default_extractor(rows)

    markdown = ex.render_comparison_table(rows, winner, rationale)
    ex.COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    ex.COMPARISON_PATH.write_text(markdown, encoding="utf-8")
    COMPARISON_JSON.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON_JSON.write_text(
        json.dumps({"winner": winner, "rationale": rationale, "rows": rows}, indent=1),
        encoding="utf-8",
    )

    print("\n" + markdown)
    print(f"table -> {_relative(ex.COMPARISON_PATH)}")
    print(f"raw   -> {_relative(COMPARISON_JSON)}")
    return winner


def resolve_extractor(requested: str) -> str:
    """Return the extractor to use, reading the comparison result for ``auto``."""
    if requested != "auto":
        return requested
    if COMPARISON_JSON.exists():
        winner = json.loads(COMPARISON_JSON.read_text(encoding="utf-8")).get("winner")
        if winner in ex.EXTRACTORS:
            log.info("using %s, the measured winner of the extractor comparison", winner)
            return winner
    log.warning("no comparison result found; defaulting to pdfplumber")
    return "pdfplumber"


# --- stage: extract ----------------------------------------------------------


def stage_extract(
    args: argparse.Namespace, found: dict[str, list[ex.ExhibitRef]], extractor: str
) -> list[ex.ExhibitRecord]:
    """Extract text for every downloaded PDF and build the manifest.

    Resumable in two ways: an existing ``.txt`` is reused unless ``--force``,
    and manifest rows for cases not in this run are carried through from the
    existing manifest so a per-case run never truncates the file.
    """
    _rule(f"STAGE 5  text extraction (extractor={extractor})")
    from tqdm import tqdm

    existing = ex.load_manifest()
    records: list[ex.ExhibitRecord] = []
    stats: dict[str, collections.Counter] = {}

    for case, refs in found.items():
        if args.limit:
            refs = refs[: args.limit]
        by_id = {r.exhibit_id: r for r in refs}
        pdfs = sorted((ex.exhibits_root() / case).glob("*.pdf"))
        if args.limit:
            pdfs = [p for p in pdfs if p.stem in by_id]
        counter: collections.Counter = collections.Counter()

        for pdf in tqdm(pdfs, desc=f"extract {case}", unit="pdf"):
            exhibit_id = pdf.stem
            ref = by_id.get(
                exhibit_id,
                ex.ExhibitRef(exhibit_id=exhibit_id, case=case, source_url=""),
            )
            txt_path = pdf.with_suffix(".txt")

            cached_row = existing.get((case, exhibit_id))
            if txt_path.exists() and cached_row and not args.force:
                # Text already extracted and already described; reuse the row
                # rather than re-parsing a 100-page scan.
                records.append(_record_from_row(cached_row))
                counter[cached_row.get("doc_type_guess", "other")] += 1
                counter["reused"] += 1
                continue

            result = ex.extract_text(pdf, extractor)
            quality = ex.text_quality(result.text, result.n_pages)
            doc_type = ex.guess_doc_type(result.text, quality)
            artifacts = ex.scan_production_artifacts(result.text)

            txt_path.write_text(result.text, encoding="utf-8")

            records.append(
                ex.ExhibitRecord(
                    exhibit_id=exhibit_id,
                    case=case,
                    source=ex.CASES[case].source,
                    source_url=ref.source_url,
                    local_pdf=_relative(pdf),
                    local_txt=_relative(txt_path),
                    n_pages=result.n_pages,
                    n_chars=quality.n_chars,
                    extractor_used=result.extractor,
                    doc_type_guess=doc_type,
                    has_bates=artifacts["has_bates"],
                    has_redaction_notice=artifacts["has_redaction_notice"],
                    has_confidentiality_stamp=artifacts["has_confidentiality_stamp"],
                    sha256=ex._sha256(pdf),
                    pdf_bytes=pdf.stat().st_size,
                    chars_per_page=quality.chars_per_page,
                    garbage_ratio=quality.garbage_ratio,
                    alpha_ratio=quality.alpha_ratio,
                    usable=quality.usable,
                    unusable_reason=quality.reason,
                    has_page_id=artifacts["has_page_id"],
                    has_exhibit_sticker=artifacts["has_exhibit_sticker"],
                    has_public_filing_notice=artifacts["has_public_filing_notice"],
                    is_native_placeholder=quality.is_native_placeholder,
                    bates_schemes=artifacts["bates_schemes"],
                    bates_examples=artifacts["bates_examples"],
                    page_id_examples=artifacts["page_id_examples"],
                    index_title=ref.index_title,
                    filename_flags=list(ref.filename_flags),
                    extractor_seconds=round(result.seconds, 2),
                    fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                )
            )
            counter[doc_type] += 1
            counter["extracted"] += 1
        stats[case] = counter

    # Carry forward rows for cases this run did not touch.
    touched = {(r.case, r.exhibit_id) for r in records}
    carried = [row for key, row in existing.items() if key not in touched]
    if carried:
        log.info("carrying forward %d manifest rows from untouched cases", len(carried))

    ex.write_manifest([*records, *carried])
    _print_extraction_summary(stats, records)
    return records


def _record_from_row(row: dict[str, Any]) -> ex.ExhibitRecord:
    """Rebuild a record from a manifest row, ignoring unknown extra keys."""
    fields = {f for f in ex.ExhibitRecord.__dataclass_fields__}
    return ex.ExhibitRecord(**{k: v for k, v in row.items() if k in fields})


def _print_extraction_summary(
    stats: dict[str, collections.Counter], records: Sequence[ex.ExhibitRecord]
) -> None:
    """Print the per-case and overall breakdown the brief asks for."""
    print("\nper case")
    print(f"{'case':<18} {'docs':>5} {'usable':>7} {'unusable':>9} {'email':>6} {'memo':>6} "
          f"{'deck':>6} {'table':>6} {'other':>6}")
    for case in sorted(stats):
        case_records = [r for r in records if r.case == case]
        types = collections.Counter(r.doc_type_guess for r in case_records)
        print(
            f"{case:<18} {len(case_records):>5} "
            f"{sum(r.usable for r in case_records):>7} "
            f"{sum(not r.usable for r in case_records):>9} "
            f"{types['email']:>6} {types['memo']:>6} {types['deck']:>6} "
            f"{types['table']:>6} {types['other']:>6}"
        )

    print("\ndoc_type_guess, all cases")
    for doc_type, n in collections.Counter(r.doc_type_guess for r in records).most_common():
        print(f"   {doc_type:<10} {n:>5}")

    print("\nproduction artifacts (flagged, not stripped)")
    total = len(records) or 1
    for label, attribute in (
        ("Bates numbers", "has_bates"),
        ("page IDs", "has_page_id"),
        ("redaction notice", "has_redaction_notice"),
        ("confidentiality stamp", "has_confidentiality_stamp"),
        ("exhibit sticker", "has_exhibit_sticker"),
    ):
        n = sum(bool(getattr(r, attribute)) for r in records)
        print(f"   {label:<24} {n:>5}  ({100 * n / total:.1f}%)")

    unusable = collections.Counter(r.unusable_reason for r in records if not r.usable)
    if unusable:
        print("\nunusable reasons")
        for reason, n in unusable.most_common():
            print(f"   {reason:<26} {n:>5}")

    print(f"\nmanifest -> {_relative(ex.MANIFEST_PATH)}  ({len(records)} rows this run)")


# --- samples -----------------------------------------------------------------


def stage_samples(records: Sequence[ex.ExhibitRecord], n: int = 3, n_chars: int = 300) -> None:
    """Print excerpts from documents classified as email, to judge text quality."""
    _rule(f"SAMPLES  {n} excerpts from documents guessed `email`")
    emails = [r for r in records if r.doc_type_guess == "email" and r.usable]
    if not emails:
        print("no usable email-classified documents in this run")
        return

    # One per case where possible, longest first, so the samples are not three
    # near-identical documents from the same production.
    chosen: list[ex.ExhibitRecord] = []
    by_case: dict[str, list[ex.ExhibitRecord]] = collections.defaultdict(list)
    for record in sorted(emails, key=lambda r: -r.n_chars):
        by_case[record.case].append(record)
    cases = sorted(by_case)
    index = 0
    while len(chosen) < n and any(by_case[c] for c in cases):
        case = cases[index % len(cases)]
        if by_case[case]:
            chosen.append(by_case[case].pop(0))
        index += 1

    for record in chosen[:n]:
        path = ROOT / record.local_txt
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        print(
            f"\n--- {record.case} / {record.exhibit_id} "
            f"({record.n_pages} pages, {record.n_chars:,} chars, "
            f"garbage={record.garbage_ratio:.3f}) ---"
        )
        if record.index_title:
            print(f"index title: {record.index_title}")
        print(f"url: {record.source_url}")
        print(f"excerpt:\n{text[:n_chars]!r}")


# --- CLI ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "stage",
        choices=["probe", "discover", "download", "compare", "extract", "samples", "all"],
        help="which stage to run; `all` runs probe -> discover -> download -> compare -> extract",
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=sorted(ex.CASES),
        help="restrict to one case; repeatable. Default: all three.",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="cap exhibits per case (0 = no cap)"
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=ex.DEFAULT_RATE_S,
        help="minimum seconds between requests to one host (default: %(default)s)",
    )
    parser.add_argument(
        "--extractor",
        choices=[*sorted(ex.EXTRACTORS), "auto"],
        default="auto",
        help="text extractor; `auto` reads the comparison result (default: %(default)s)",
    )
    parser.add_argument(
        "--compare-n", type=int, default=10, help="documents in the extractor comparison"
    )
    parser.add_argument("--probe-n", type=int, default=5, help="files to probe per source")
    parser.add_argument(
        "--force", action="store_true", help="re-download and re-extract even if cached"
    )
    parser.add_argument(
        "--skip-probe", action="store_true", help="in `all`, skip the access pre-flight"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.case = args.case or sorted(ex.CASES)
    args.seed_note = SEED
    _setup_logging(args.verbose)

    started = datetime.now(timezone.utc)
    print(f"SafeDocument exhibit fetch | stage={args.stage} | cases={', '.join(args.case)}")
    for case in args.case:
        spec = ex.CASES[case]
        print(f"   {case:<18} {spec.matter}  ({spec.court})")

    if args.stage == "probe":
        stage_probe(args)
        return 0

    if args.stage == "discover":
        stage_discover(args)
        return 0

    if args.stage == "download":
        stage_download(args, load_discovery(args.case))
        return 0

    if args.stage == "compare":
        stage_compare(args)
        return 0

    if args.stage == "extract":
        records = stage_extract(args, load_discovery(args.case), resolve_extractor(args.extractor))
        stage_samples(records)
        return 0

    if args.stage == "samples":
        rows = ex.load_manifest()
        stage_samples([_record_from_row(r) for k, r in rows.items() if k[0] in args.case])
        return 0

    # all
    if not args.skip_probe:
        probe = stage_probe(args)
        if not any(r.get("ok") for r in probe):
            print("\nABORTING: no source served a single file. Nothing downloaded.")
            return 1
    found = stage_discover(args)
    stage_download(args, found)
    winner = stage_compare(args) if args.extractor == "auto" else args.extractor
    records = stage_extract(args, found, winner)
    stage_samples(records)

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    print(f"\ndone in {elapsed / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
