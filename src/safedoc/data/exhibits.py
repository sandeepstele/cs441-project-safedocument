"""Antitrust trial exhibits: discovery, polite download, and text extraction.

These documents are the project's **real-internal test slice** and the source of
the headline number. They are genuine internal corporate records -- email, memos,
board decks -- that were confidential when written and became public only because
they were entered into evidence in antitrust litigation. That provenance is what
makes them the right test set: the confidentiality judgement is about the content,
not about a classification marker the authors happened to type.

Three cases are covered:

===========================  ============================================
case key                     matter
===========================  ============================================
``ftc_microsoft``            FTC v. Microsoft, N.D. Cal. 23-cv-02880
``doj_google_2020``          U.S. v. Google (search), D.D.C. 20-cv-03010
``doj_google_2023``          U.S. v. Google (ad tech), E.D. Va. 23-cv-00108
===========================  ============================================

Scope of this module
--------------------
It stops at **raw text plus a manifest**. It deliberately does not clean, strip
production stamps, or segment into paragraphs -- ``safedoc.text`` owns that, and
the marker ablation in the final report depends on the stamps still being there.
What this module does instead is *record* which artifacts each document carries
(:func:`scan_production_artifacts`), so the cleaning stage has a checklist and
the report can quantify how much of the corpus is affected.

Access notes (verified 2026-12-09)
----------------------------------
All three sources served scripted requests without objection: a plain
``User-Agent`` and roughly one request per second was sufficient. In particular
the Justice Department's ``/atr/media/<id>/dl`` redirect endpoints -- the only
way to reach most ad-tech exhibits -- return ``200 application/pdf`` to a script,
so no fallback to ``/d9/`` direct links was required. Run
:func:`probe_sources` to re-verify before a bulk run; the courts can change this
at any time.

Every PDF carries an OCR text layer, so no OCR step is needed. The layer is
imperfect (``google.corn`` for ``google.com``, ``nrnohan`` for ``nmohan``,
Bates numbers split by stray spaces), which is exactly why
:func:`compare_extractors` measures extractor quality rather than assuming it.

Only two of the three cases are in the corpus
---------------------------------------------
:data:`CASES` still describes all three because the FTC v. Microsoft index is
what the cut was measured on and re-measuring it should stay one function call
away. **SUPERSEDED: this said 'The paragraph corpus is DOJ Google only.' It is not -- 28 ftc_microsoft documents pass the build filter and 256 of the 1,100 frozen test paragraphs are exhibit_ftc_microsoft. Corrected 2026-12-09 after an external audit; the reports were always right, this docstring was not.** A census of the downloaded
files on 2026-12-09 (``docs/reports/triage_dec09.md``) found a text layer in
99% of ``doj_google_2023`` pages (168 files, 1,897 pages) and 97% of
``doj_google_2020`` (220 files, 1,727 pages), against **27% for a stratified
33-file sample of ``ftc_microsoft`` -- where all 23 pure internal emails
yielded zero extractable text.** See the ``# why:`` note on the
``ftc_microsoft`` entry in :data:`CASES` for the rest of the reasoning, which
includes a near-miss worth not repeating.

Inputs, outputs, caller
-----------------------
Called by ``scripts/11_fetch_exhibits.py``. Reads only the three index pages
and the PDFs they link. Writes:

* ``data/raw/exhibits/<case>/<exhibit_id>.pdf`` -- downloads (gitignored)
* ``data/raw/exhibits/<case>/<exhibit_id>.txt`` -- extracted text (gitignored)
* ``data/manifests/exhibit_documents.jsonl`` -- **committed**; see
  :data:`MANIFEST_PATH`
* ``results/tables/pdf_extractor_comparison.md`` -- the extractor evidence

``scripts/30_build_paragraphs.py`` then consumes the manifest and the ``.txt``
files and writes ``data/processed/paragraphs_exhibits.parquet``, which carries
the ``val_real`` and ``test_real_internal`` slices.

Privacy
-------
These are real internal corporate emails and memos. They name real employees
and carry their work email addresses and phone numbers, and the people who
wrote them never expected publication -- the documents are public only because
they were entered into evidence. During the 2023 trial the DOJ pulled its
posted exhibits within hours of Google objecting that employee contact details
were being exposed. Consequences, from ``CLAUDE.md``:

* the downloaded corpus stays **off public repositories**; ``data/raw/`` is
  gitignored and only the manifest is committed;
* publish exhibit IDs, paragraph offsets, labels, checksums and this download
  script -- **never bulk text**;
* hosted models may ANNOTATE these paragraphs but never SCORE them, and corpus text never enters an agent prompt (CLAUDE.md, ruled 2026-12-09 in DECISIONS.md R-20; the earlier absolute wording is superseded), and the
  test paragraphs never go to a hosted API for any baseline.

Redaction helps but does not cover this: Google's exhibit redactions replace
email addresses with a visible ``Redacted`` token, so the contact details are
gone where the producing party caught them and present where it did not.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
import urllib.parse
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import requests
from bs4 import BeautifulSoup
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from safedoc.config import MANIFESTS, RAW, SEED, SOURCES, TABLES

log = logging.getLogger(__name__)

__all__ = [
    "CASES",
    "CaseSpec",
    "ExhibitRef",
    "ExhibitRecord",
    "EXTRACTORS",
    "build_session",
    "probe_sources",
    "discover",
    "discover_all",
    "download_pdf",
    "extract_text",
    "extract_with_pypdf",
    "extract_with_pdfplumber",
    "text_quality",
    "guess_doc_type",
    "scan_production_artifacts",
    "compare_extractors",
    "render_comparison_table",
    "choose_default_extractor",
    "load_manifest",
    "write_manifest",
    "exhibits_root",
    "MANIFEST_PATH",
    "COMPARISON_PATH",
]


# --- Politeness --------------------------------------------------------------

USER_AGENT = "SafeDocument-CS441-research/0.1 (academic text-classification research)"
"""Descriptive and non-impersonating, and carries no personal contact details.

Court and DOJ file servers do not require a contact address (unlike SEC EDGAR,
see :func:`safedoc.config.sec_identity`), so none is sent.
"""

DEFAULT_RATE_S = 1.0
"""Minimum seconds between requests to the same host."""
# why: one second is a politeness choice, not a published limit -- unlike SEC
# EDGAR (10 req/s, stated), no rate limit was found for justice.gov or
# files.cand.uscourts.gov. Slowing a court file server for other users is a
# worse outcome than a slow download, and there is nothing to buy by going
# faster: the ~490 DOJ exhibits at 1 req/s is under ten minutes of wall clock,
# and the run is idempotent (see download_pdf) so it is paid once.

REQUEST_TIMEOUT_S = (15.0, 180.0)
"""``(connect, read)`` timeout. Read is generous: some exhibits exceed 50 MB."""


class HostRateLimiter:
    """Enforce a minimum interval between requests, tracked per host.

    Per-host rather than global so that work against the courts' file server is
    not throttled by work against justice.gov, while neither is ever hit faster
    than ``interval_s``.
    """

    def __init__(self, interval_s: float = DEFAULT_RATE_S) -> None:
        """Args:
            interval_s: Minimum seconds between two requests to one host.
        """
        self.interval_s = interval_s
        self._last: dict[str, float] = {}

    def wait(self, url: str) -> None:
        """Block until it is polite to request ``url``."""
        host = urllib.parse.urlparse(url).netloc
        last = self._last.get(host)
        now = time.monotonic()
        if last is not None:
            delay = self.interval_s - (now - last)
            if delay > 0:
                time.sleep(delay)
        self._last[host] = time.monotonic()


class TransientHTTPError(RuntimeError):
    """A server-side or throttling response that is worth retrying."""


def build_session() -> requests.Session:
    """Return a session with the project User-Agent and redirects enabled.

    Redirects matter: the FTC index URL answers ``301`` to its trailing-slash
    form, and every DOJ ``/dl`` link is a redirect to the stored object.
    """
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/pdf,*/*",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


@retry(
    retry=retry_if_exception_type((TransientHTTPError, requests.RequestException)),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2.0, min=2.0, max=30.0),
    reraise=True,
)
def _get(
    session: requests.Session,
    url: str,
    limiter: HostRateLimiter,
    *,
    stream: bool = False,
) -> requests.Response:
    """GET ``url`` politely, retrying transient failures with backoff.

    Raises
    ------
    TransientHTTPError
        On 429 or 5xx, after the retry budget is exhausted.
    requests.HTTPError
        On a non-retryable 4xx, immediately.
    """
    limiter.wait(url)
    response = session.get(url, timeout=REQUEST_TIMEOUT_S, stream=stream, allow_redirects=True)
    if response.status_code == 429 or response.status_code >= 500:
        raise TransientHTTPError(f"HTTP {response.status_code} for {url}")
    response.raise_for_status()
    return response


# --- Case specifications -----------------------------------------------------


@dataclass(frozen=True, slots=True)
class CaseSpec:
    """Static description of one litigation's exhibit collection."""

    key: str
    """Short identifier; also the directory name under ``data/raw/exhibits/``."""

    source: str
    """The matching :data:`safedoc.config.SOURCES` value, for downstream joins."""

    matter: str
    """Human-readable case name."""

    court: str
    """Court and docket number."""

    index_url: str
    """Page listing the exhibits."""

    discovery: Literal["cand_file_index", "doj_exhibit_table"]
    """Which parser :func:`discover` should use."""


CASES: dict[str, CaseSpec] = {
    # why: ftc_microsoft is DISCOVERABLE AND IN THE CORPUS (it was cut from an earlier plan and the cut never happened; 256 frozen test paragraphs come from it, and it is the source with the worst precision), decided
    # 2026-12-09 on a census of downloaded files (docs/reports/triage_dec09.md).
    # Text-layer coverage: doj_google_2023 99% of 1,897 pages,
    # doj_google_2020 97% of 1,727 pages, ftc_microsoft 27% of a stratified
    # 33-file sample -- and all 23 pure internal emails in that sample yielded
    # ZERO extractable text, because the production is page images.
    #
    # The near-miss is the part worth recording. The handful of Microsoft files
    # that happened to be on disk before the census were unrepresentative --
    # drawn from the low-numbered native-production block -- and reading them
    # as typical would have kept a collection that mostly cannot be read.
    # Stratify before judging a production's text quality.
    #
    # Two further reasons it is not worth an OCR pipeline four days out:
    # Microsoft's redactions black out exactly the analytical paragraphs this
    # project wants, mid-sentence, and some redaction is silent inside the text
    # layer with no marker -- so an OCR'd paragraph could read as complete
    # while missing the sentence that made it confidential.
    "ftc_microsoft": CaseSpec(
        key="ftc_microsoft",
        source="exhibit_ftc_microsoft",
        matter="FTC v. Microsoft Corp. (Activision Blizzard acquisition)",
        court="N.D. Cal. No. 23-cv-02880",
        # Answers 301 to the trailing-slash form; the session follows it.
        index_url="https://files.cand.uscourts.gov/files/23-cv-02880_FTC_v_Microsoft",
        discovery="cand_file_index",
    ),
    "doj_google_2020": CaseSpec(
        key="doj_google_2020",
        source="exhibit_doj_google_2020",
        matter="U.S. and Plaintiff States v. Google LLC (general search)",
        court="D.D.C. No. 20-cv-03010",
        index_url=(
            "https://www.justice.gov/atr/"
            "us-and-plaintiff-states-v-google-llc-2020-trial-exhibits"
        ),
        discovery="doj_exhibit_table",
    ),
    "doj_google_2023": CaseSpec(
        key="doj_google_2023",
        source="exhibit_doj_google_2023",
        matter="U.S. and Plaintiff States v. Google LLC (advertising technology)",
        court="E.D. Va. No. 23-cv-00108",
        index_url=(
            "https://www.justice.gov/atr/"
            "us-and-plaintiff-states-v-google-llc-2023-trial-exhibits"
        ),
        discovery="doj_exhibit_table",
    ),
}

# why: this check fails at IMPORT rather than at manifest-write time. A
# `source` value that drifts out of config.SOURCES would otherwise be caught
# only by schema.validate() at the end of a download run -- after an hour of
# polite, rate-limited fetching.
_unknown = {spec.source for spec in CASES.values()} - set(SOURCES)
if _unknown:  # pragma: no cover - guards a typo, not a runtime path
    raise RuntimeError(f"CASES reference sources absent from config.SOURCES: {sorted(_unknown)}")


def exhibits_root() -> Path:
    """Return ``data/raw/exhibits``, creating it if absent."""
    root = RAW / "exhibits"
    root.mkdir(parents=True, exist_ok=True)
    return root


MANIFEST_PATH: Path = MANIFESTS / "exhibit_documents.jsonl"
"""The committed manifest. The PDFs and extracted text are not redistributable;
this file plus the download scripts is what makes the corpus reproducible."""

COMPARISON_PATH: Path = TABLES / "pdf_extractor_comparison.md"
"""Where :func:`render_comparison_table` writes the extractor evidence."""


# --- Discovery ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExhibitRef:
    """One exhibit located on an index page, before anything is downloaded."""

    exhibit_id: str
    """Court exhibit number, e.g. ``PX0038``, ``UPX0072``, ``PTX0014``."""

    case: str
    """A :data:`CASES` key."""

    source_url: str
    """Absolute URL of the PDF."""

    index_title: str = ""
    """Title as printed on the index page. Empty for the FTC file index, which
    is a bare directory listing. Where present it is an independent check on
    :func:`guess_doc_type`, since DOJ titles state the genre outright
    ("Email from ...", "Slide Deck Titled ...")."""

    filename_flags: tuple[str, ...] = ()
    """Signals read off the filename, e.g. ``"redacted"`` for
    ``PX0038 (Redacted).pdf``."""


#: Exhibit-number shapes seen across the three cases. The optional trailing
#: letter is load-bearing: the FTC index holds both ``PX3103`` and ``PX3103A``,
#: and collapsing them would silently drop an exhibit.
_FTC_ID_RE = re.compile(r"^((?:PX|RX)\d+[A-Z]?)", re.IGNORECASE)
_DOJ_ID_RE = re.compile(r"^((?:UPXD|UPX|PTX|PSX|DXD|DX|JX)[\s\-]?\d+[A-Z]?)", re.IGNORECASE)

#: A DOJ media link that stops at the numeric id, with or without a trailing
#: slash. A handful of rows on the 2020 page are published this way, and such a
#: URL serves the media *landing page* as HTML rather than the document. The
#: ``/dl`` suffix is what returns the PDF, so it is appended when absent --
#: without this, four exhibits (three of them email or correspondence) are
#: silently lost as "did not return a PDF".
_DOJ_MEDIA_PATH_RE = re.compile(r"(/(?:atr/)?media/\d+)/?$")


def _normalise_doj_url(url: str) -> str:
    """Canonicalise a DOJ exhibit URL to one that serves the document.

    Drops the ``?inline`` query, which only asks the browser to render rather
    than save and does not change the bytes, and appends the ``/dl`` suffix to
    bare ``/media/<id>`` links so they return the PDF instead of a landing page.
    """
    url = url.split("?", 1)[0]
    match = _DOJ_MEDIA_PATH_RE.search(url)
    if match:
        url = url[: match.end(1)] + "/dl"
    return url


def _slugify_exhibit_id(raw: str) -> str:
    """Make an exhibit label safe to use as a filename stem.

    Most labels are already clean (``PTX0014``). Demonstratives are not
    ("Plaintiffs' Demonstrative A"), and they still belong in the corpus.
    """
    cleaned = re.sub(r"[^\w\-]+", "_", raw.strip())
    return re.sub(r"_+", "_", cleaned).strip("_") or "UNKNOWN"


def discover_ftc_microsoft(
    session: requests.Session, limiter: HostRateLimiter
) -> list[ExhibitRef]:
    """Enumerate FTC v. Microsoft exhibits from the court's IIS directory listing.

    The page is a plain file index of ``<a href>`` links, one per exhibit, with
    no titles. One entry is an ``.mp4`` deposition clip and is skipped: this
    module is a text pipeline.
    """
    spec = CASES["ftc_microsoft"]
    response = _get(session, spec.index_url, limiter)
    soup = BeautifulSoup(response.text, "lxml")

    refs: list[ExhibitRef] = []
    seen: set[str] = set()
    n_skipped_media = 0

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        if "23-cv-02880" not in href:
            continue  # the "[To Parent Directory]" link
        filename = urllib.parse.unquote(href.rsplit("/", 1)[-1])
        if not filename.lower().endswith(".pdf"):
            n_skipped_media += 1
            log.info("skipping non-PDF exhibit %s", filename)
            continue

        match = _FTC_ID_RE.match(filename)
        exhibit_id = match.group(1).upper() if match else _slugify_exhibit_id(Path(filename).stem)
        if exhibit_id in seen:
            log.warning("duplicate exhibit id %s (%s); keeping the first", exhibit_id, filename)
            continue
        seen.add(exhibit_id)

        flags: list[str] = []
        if "redacted" in filename.lower():
            flags.append("redacted")

        refs.append(
            ExhibitRef(
                exhibit_id=exhibit_id,
                case=spec.key,
                source_url=urllib.parse.urljoin(response.url, href),
                filename_flags=tuple(flags),
            )
        )

    log.info(
        "%s: discovered %d PDF exhibits (%d non-PDF skipped)",
        spec.key,
        len(refs),
        n_skipped_media,
    )
    return refs


def discover_doj_google(
    case_key: str, session: requests.Session, limiter: HostRateLimiter
) -> list[ExhibitRef]:
    """Enumerate DOJ Google exhibits from the Antitrust Division's exhibit tables.

    Both Google pages publish HTML tables of
    ``(Exhibit Number, Exhibit Title, Date Posted)`` with the PDF behind a link
    in the row. Two link shapes appear: ``/atr/media/<id>/dl`` redirect
    endpoints and ``/d9/<yyyy-mm>/<id>.pdf`` direct objects. Both are followed;
    see :func:`probe_sources` for the access check on the former.
    """
    spec = CASES[case_key]
    response = _get(session, spec.index_url, limiter)
    soup = BeautifulSoup(response.text, "lxml")

    refs: list[ExhibitRef] = []
    seen: set[str] = set()

    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
            anchor = row.find("a", href=True)
            if not cells or anchor is None:
                continue  # header row, or a row with no document attached

            raw_label = cells[0]
            title = cells[1] if len(cells) > 1 else ""
            match = _DOJ_ID_RE.match(raw_label)
            exhibit_id = (
                re.sub(r"[\s\-]", "", match.group(1)).upper()
                if match
                else _slugify_exhibit_id(raw_label)
            )
            if exhibit_id in seen:
                log.warning("duplicate exhibit id %s in %s; keeping the first", exhibit_id, case_key)
                continue
            seen.add(exhibit_id)

            url = _normalise_doj_url(urllib.parse.urljoin(response.url, anchor["href"]))

            refs.append(
                ExhibitRef(
                    exhibit_id=exhibit_id,
                    case=spec.key,
                    source_url=url,
                    index_title=title,
                )
            )

    log.info("%s: discovered %d exhibits", spec.key, len(refs))
    return refs


def discover(
    case_key: str,
    session: requests.Session | None = None,
    limiter: HostRateLimiter | None = None,
) -> list[ExhibitRef]:
    """Enumerate the exhibits of one case, dispatching on its parser."""
    if case_key not in CASES:
        raise KeyError(f"unknown case {case_key!r}; expected one of {sorted(CASES)}")
    session = session or build_session()
    limiter = limiter or HostRateLimiter()

    spec = CASES[case_key]
    if spec.discovery == "cand_file_index":
        return discover_ftc_microsoft(session, limiter)
    return discover_doj_google(case_key, session, limiter)


def discover_all(
    case_keys: Sequence[str] | None = None,
    session: requests.Session | None = None,
    limiter: HostRateLimiter | None = None,
) -> dict[str, list[ExhibitRef]]:
    """Enumerate several cases, keyed by case."""
    session = session or build_session()
    limiter = limiter or HostRateLimiter()
    return {key: discover(key, session, limiter) for key in (case_keys or list(CASES))}


# --- Access pre-flight -------------------------------------------------------


def probe_sources(
    n_per_source: int = 5,
    session: requests.Session | None = None,
    limiter: HostRateLimiter | None = None,
) -> list[dict[str, Any]]:
    """Check that each source tolerates scripted access, on a handful of files.

    This exists because the DOJ ``/dl`` endpoints are redirect handlers rather
    than static files, and it was not known in advance whether they would serve
    a script. Run it before committing to a bulk download; it fetches
    ``n_per_source`` documents per case and reports status, content type and
    size without writing anything to the corpus.

    Returns
    -------
    list of dict
        One row per probed URL, with ``ok``, ``status``, ``content_type``,
        ``n_bytes`` and ``is_pdf``.
    """
    session = session or build_session()
    limiter = limiter or HostRateLimiter()
    rows: list[dict[str, Any]] = []

    for case_key in CASES:
        refs = discover(case_key, session, limiter)
        # why: the sort puts /dl links FIRST on purpose. They are redirect
        # handlers rather than static objects and are the only route to most
        # ad-tech exhibits, so they are the unverified path; a probe sample
        # that happened to pick direct /d9/ links would prove nothing about
        # the part that could fail.
        dl_first = sorted(refs, key=lambda r: "/dl" not in r.source_url)
        for ref in dl_first[:n_per_source]:
            row: dict[str, Any] = {
                "case": case_key,
                "exhibit_id": ref.exhibit_id,
                "url": ref.source_url,
                "link_kind": "media_dl" if "/dl" in ref.source_url else "direct_pdf",
            }
            try:
                response = _get(session, ref.source_url, limiter, stream=True)
                body = response.content
                row.update(
                    ok=True,
                    status=response.status_code,
                    content_type=response.headers.get("Content-Type", ""),
                    n_bytes=len(body),
                    is_pdf=body[:5] == b"%PDF-",
                    final_url=response.url,
                )
            except Exception as exc:  # noqa: BLE001 - the point is to report any failure
                row.update(
                    ok=False,
                    status=getattr(getattr(exc, "response", None), "status_code", None),
                    error=f"{type(exc).__name__}: {exc}",
                )
            rows.append(row)
    return rows


# --- Download ----------------------------------------------------------------


def _sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_pdf(
    ref: ExhibitRef,
    session: requests.Session,
    limiter: HostRateLimiter,
    *,
    force: bool = False,
) -> Path | None:
    """Download one exhibit to ``data/raw/exhibits/<case>/<exhibit_id>.pdf``.

    Idempotent: an existing non-empty file with a ``%PDF-`` header is left
    alone and no request is made. Download is to a ``.part`` file that is
    renamed on success, so an interrupted run never leaves a truncated PDF
    that a later run would mistake for complete.

    Returns
    -------
    Path or None
        The local path, or ``None`` if the response was not a PDF or the
        request failed.
    """
    destination = exhibits_root() / ref.case / f"{ref.exhibit_id}.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0 and not force:
        with destination.open("rb") as handle:
            if handle.read(5) == b"%PDF-":
                log.debug("%s already present", destination.name)
                return destination
        log.warning("%s exists but is not a PDF; re-downloading", destination.name)

    partial = destination.with_suffix(".pdf.part")
    try:
        response = _get(session, ref.source_url, limiter, stream=True)
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                if chunk:
                    handle.write(chunk)
    except Exception as exc:  # noqa: BLE001 - one bad exhibit must not stop the run
        log.error("download failed for %s/%s: %s", ref.case, ref.exhibit_id, exc)
        partial.unlink(missing_ok=True)
        return None

    with partial.open("rb") as handle:
        if handle.read(5) != b"%PDF-":
            log.error(
                "%s/%s did not return a PDF (%s)",
                ref.case,
                ref.exhibit_id,
                response.headers.get("Content-Type", "unknown type"),
            )
            partial.unlink(missing_ok=True)
            return None

    partial.replace(destination)
    return destination


# --- Text extraction ---------------------------------------------------------


@dataclass(slots=True)
class Extraction:
    """The result of running one extractor over one PDF."""

    text: str
    n_pages: int
    extractor: str
    seconds: float
    error: str = ""

    @property
    def ok(self) -> bool:
        """True if the extractor did not raise. Says nothing about quality.

        An ``ok`` extraction can still be an empty string or OCR soup; that
        judgement belongs to :func:`text_quality`.
        """
        return not self.error


def extract_with_pypdf(path: Path) -> Extraction:
    """Extract text with ``pypdf``.

    ``pypdf`` is pure Python and fast, but it reads the content stream in its
    stored order and does not reconstruct layout, so column and table structure
    can interleave.
    """
    import pypdf

    started = time.monotonic()
    try:
        with warnings.catch_warnings():
            # why: warnings are suppressed because these PDFs are two decades
            # of mixed-provenance scans and pypdf is noisy about malformed
            # cross-reference tables it then recovers from. Left on, the
            # warnings bury the per-document progress log for ~490 files.
            # Real failures still surface: they raise, and the except below
            # records them in the returned Extraction.
            warnings.simplefilter("ignore")
            reader = pypdf.PdfReader(str(path))
            if reader.is_encrypted:
                try:
                    reader.decrypt("")  # litigation PDFs often carry an empty owner password
                except Exception as exc:  # noqa: BLE001
                    return Extraction("", 0, "pypdf", time.monotonic() - started, str(exc))
            pages = [page.extract_text() or "" for page in reader.pages]
        return Extraction("\n".join(pages), len(pages), "pypdf", time.monotonic() - started)
    except Exception as exc:  # noqa: BLE001
        return Extraction("", 0, "pypdf", time.monotonic() - started, f"{type(exc).__name__}: {exc}")


def extract_with_pdfplumber(path: Path) -> Extraction:
    """Extract text with ``pdfplumber``.

    ``pdfplumber`` positions every character and groups them into lines, which
    usually preserves reading order and keeps email headers intact. It is
    markedly slower than ``pypdf``, which matters here because some exhibits
    run past a hundred pages.
    """
    import pdfplumber

    started = time.monotonic()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pdfplumber.open(str(path)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
        return Extraction("\n".join(pages), len(pages), "pdfplumber", time.monotonic() - started)
    except Exception as exc:  # noqa: BLE001
        return Extraction(
            "", 0, "pdfplumber", time.monotonic() - started, f"{type(exc).__name__}: {exc}"
        )


EXTRACTORS: dict[str, Callable[[Path], Extraction]] = {
    "pypdf": extract_with_pypdf,
    "pdfplumber": extract_with_pdfplumber,
}

FALLBACK_EXTRACTOR_ORDER: tuple[str, ...] = ("pdfplumber", "pypdf")
"""Order in which to try extractors when the preferred one yields nothing.

Having a fallback is worth the cost: a document the default extractor fails on
would otherwise be scored "unusable" for a reason that is about our tooling
rather than about the document.
"""


def extract_text(path: Path, extractor: str = "pdfplumber", *, fallback: bool = True) -> Extraction:
    """Extract text with ``extractor``, optionally falling back to the other.

    Fallback triggers on an outright error or on empty output, and the returned
    :class:`Extraction` names whichever extractor actually produced the text,
    so the manifest's ``extractor_used`` stays truthful per document.

    Args:
        path: A downloaded exhibit PDF.
        extractor: Key into :data:`EXTRACTORS`.
        fallback: Try the other extractors in
            :data:`FALLBACK_EXTRACTOR_ORDER` when this one yields nothing.

    Returns:
        The :class:`Extraction` that produced text, or the preferred
        extractor's failed result if none did.

    Raises:
        KeyError: If ``extractor`` is not in :data:`EXTRACTORS`.
    """
    # why: this default of "pdfplumber" is NOT the project's chosen extractor
    # and does not describe the corpus on disk. The measured comparison
    # (results/tables/pdf_extractor_comparison.md) chose `pypdf` -- 2/10
    # documents unreadable against 3/10, and roughly 10x faster -- and
    # scripts/11_fetch_exhibits.py always passes an explicit value
    # (`--extractor`, where `auto` reads that comparison's winner), so this
    # default is reached only by a direct library call. Quote the manifest's
    # `extractor_used` column, never this signature, when reporting which
    # extractor produced a document's text.
    if extractor not in EXTRACTORS:
        raise KeyError(f"unknown extractor {extractor!r}; expected one of {sorted(EXTRACTORS)}")

    result = EXTRACTORS[extractor](path)
    if result.ok and result.text.strip():
        return result
    if not fallback:
        return result

    for name in FALLBACK_EXTRACTOR_ORDER:
        if name == extractor:
            continue
        alternative = EXTRACTORS[name](path)
        if alternative.ok and alternative.text.strip():
            log.info("%s: %s produced nothing, fell back to %s", path.name, extractor, name)
            return alternative
    return result


# --- Text quality ------------------------------------------------------------

# why: these four cut-offs decide `usable`, which scripts/30_build_paragraphs.py
# uses to admit a document to the corpus, so they bound the paragraph count
# every interval in the report is a function of. They are reported, not hidden:
# each threshold is printed into results/tables/pdf_extractor_comparison.md and
# every raw measure travels beside the verdict in the manifest, so a reader can
# re-apply different cut-offs without re-extracting.
# why: UNDOCUMENTED - the provenance of the four values. No sweep or
# measurement behind 400 / 60 / 0.25 / 0.45 is recorded in docs/DECISIONS.md.
# Anyone re-tuning them needs to know whether they were read off the sampled
# documents or simply chosen, and the committed comparison table (which shows
# ftc_microsoft/PX4375 at 392 characters and garbage ratio 1.000, just under
# the 400 line) is the only evidence of how close any document sits to a cut.
MIN_USABLE_CHARS = 400
"""Below this, there is not enough text to cut paragraphs from."""

MIN_CHARS_PER_PAGE = 60
"""Below this, the page is effectively an image with a stray caption."""

MAX_GARBAGE_RATIO = 0.25
"""Above this share of implausible word tokens, treat OCR as failed."""

MIN_ALPHA_RATIO = 0.45
"""Share of non-space characters that must be letters."""

_VOWELS = set("aeiouyAEIOUY")
#: Alphabetic tokens only, apostrophes and hyphens kept so "don't" and
#: "ad-tech" stay one token. Digits are excluded on purpose: these exhibits are
#: full of financial tables, and counting "2019" or "$4.5M" as a failed word
#: would condemn every readable spreadsheet page.
_WORD_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
# why: the two patterns below are shape tests for OCR wreckage, not for any
# specific observed string, and the shapes are chosen so that the OCR errors
# this project DOES keep still pass. The verified errors in these exhibits are
# single-character substitutions and splits -- "Windovvs" for "Windows",
# "goog1e.com", "google.corn", "nrnohan" for "nmohan", "Tan may Jain" for
# "Tanmay Jain". Every one of those is damaged but readable, has a vowel, and
# has neither a long repeat run nor a long consonant run, so none is counted
# as garbage. What the patterns catch is the qualitatively different failure
# where a page is an image and the text layer is character soup.
#: Four or more identical characters in a row. Three is the ceiling for real
#: English ("bookkeeper" is two pairs, not a run), so four is already outside
#: the language.
_REPEAT_RUN_RE = re.compile(r"(.)\1{3,}")
#: Five or more consecutive consonants -- outside English orthography, and the
#: shape taken by a token whose vowels were dropped or whose inter-word spaces
#: were lost. ``y`` is deliberately absent from this character class, and
#: present in :data:`_VOWELS`, so "rhythm" passes both tests.
_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{5,}", re.IGNORECASE)

#: Litigation stubs: the exhibit was produced as a native file (a spreadsheet,
#: a video) and the PDF in the record is only a placeholder sheet saying so.
#: There is no document text to classify, so these are unusable by construction
#: rather than by OCR failure, and the manifest distinguishes the two.
_NATIVE_PLACEHOLDER_RE = re.compile(
    r"(document\s+placeholder|produced\s+in\s+native\s+format"
    r"|this\s+exhibit\s+(?:is|was)\s+(?:a\s+)?(?:video|audio|native))",
    re.IGNORECASE,
)


@dataclass(slots=True)
class Quality:
    """Measured quality of one extracted text."""

    n_chars: int
    n_pages: int
    chars_per_page: float
    alpha_ratio: float
    garbage_ratio: float
    n_word_tokens: int
    is_native_placeholder: bool
    usable: bool
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return every field as a dict, for the manifest row and the tables."""
        return asdict(self)


def _is_plausible_word(token: str) -> bool:
    """Decide whether an alphabetic token looks like real language.

    Three cheap signals catch most OCR wreckage on scanned exhibits without a
    dictionary (which would mis-flag the product names and surnames that fill
    these documents):

    1. a word of three or more letters almost always contains a vowel;
    2. four or more identical letters in a row is a scanning artifact;
    3. five or more consecutive consonants is not English.

    Tokens shorter than three letters are accepted: initials and short words are
    common and carry little signal either way.
    """
    if len(token) < 3:
        return True
    if not (_VOWELS & set(token)):
        return False
    if _REPEAT_RUN_RE.search(token):
        return False
    if _CONSONANT_RUN_RE.search(token):
        return False
    return True


def text_quality(text: str, n_pages: int) -> Quality:
    """Score an extracted text and decide whether it is usable.

    ``garbage_ratio`` is the share of alphabetic tokens of three or more letters
    that fail :func:`_is_plausible_word`. It is reported alongside the verdict
    rather than hidden inside it, so the extractor comparison can be read on the
    numbers rather than on the threshold.
    """
    n_chars = len(text)
    non_space = [c for c in text if not c.isspace()]
    alpha_ratio = sum(c.isalpha() for c in non_space) / len(non_space) if non_space else 0.0

    tokens = [t for t in _WORD_TOKEN_RE.findall(text) if len(t) >= 3]
    garbage_ratio = (
        sum(not _is_plausible_word(t) for t in tokens) / len(tokens) if tokens else 1.0
    )
    chars_per_page = n_chars / n_pages if n_pages else 0.0
    # why: the placeholder phrase is searched in the first 4,000 characters
    # only, because a native-format placeholder sheet IS the first page. Over
    # the whole text the same phrase would also match a document that merely
    # quotes it, or a long exhibit with one placeholder page in the middle.
    is_placeholder = bool(_NATIVE_PLACEHOLDER_RE.search(text[:4000]))

    reason = ""
    # why: the `4 * MIN_USABLE_CHARS` (1,600-character) ceiling is what stops
    # the placeholder rule from discarding a real document. An exhibit whose
    # native original was a spreadsheet can open with a placeholder sheet and
    # then carry pages of readable covering email; only a short one is nothing
    # but the placeholder. The reason string distinguishes the two outcomes,
    # so the manifest separates "no document text exists" from "OCR failed".
    if is_placeholder and n_chars < 4 * MIN_USABLE_CHARS:
        reason = "native_format_placeholder"
    elif n_chars < MIN_USABLE_CHARS:
        reason = "too_short"
    elif n_pages and chars_per_page < MIN_CHARS_PER_PAGE:
        reason = "no_text_layer"
    elif garbage_ratio > MAX_GARBAGE_RATIO:
        reason = "ocr_garbage"
    elif alpha_ratio < MIN_ALPHA_RATIO:
        reason = "mostly_non_alphabetic"

    return Quality(
        n_chars=n_chars,
        n_pages=n_pages,
        chars_per_page=round(chars_per_page, 1),
        alpha_ratio=round(alpha_ratio, 4),
        garbage_ratio=round(garbage_ratio, 4),
        n_word_tokens=len(tokens),
        is_native_placeholder=is_placeholder,
        usable=not reason,
        reason=reason,
    )


# --- Document type heuristic -------------------------------------------------

DOC_TYPES: tuple[str, ...] = ("email", "memo", "deck", "table", "other", "unusable")
"""The guesses :func:`guess_doc_type` can return.

The test slice is to be built mostly from ``email`` and ``memo``: those read as
ordinary internal prose, where a paragraph-level confidentiality judgement is
meaningful. Slide decks fragment into noun phrases and spreadsheets into
numbers, and neither supports the paragraph as a unit of analysis.
"""

_EMAIL_HEADER_RE = re.compile(
    r"^[ \t>]*(From|To|Cc|Bcc|Sent|Subject|Date|Reply-To)[ \t]*:", re.IGNORECASE | re.MULTILINE
)
#: ``Sent:`` is the one header that is diagnostic of email rather than shared
#: with memos: Outlook writes it, a memo letterhead never does. ``From:`` is
#: deliberately *not* treated as email-only, because memos carry it too.
_SENT_HEADER_RE = re.compile(r"^[ \t>]*Sent[ \t]*:", re.IGNORECASE | re.MULTILINE)
_SUBJECT_HEADER_RE = re.compile(r"^[ \t>]*Subject[ \t]*:", re.IGNORECASE | re.MULTILINE)
_MEMO_RE = re.compile(
    r"\b(MEMORANDUM|MEMO\s+TO|INTERNAL\s+MEMO|memorandum\s+to)\b", re.IGNORECASE
)
#: Memos head their topic line ``Re:``; email clients write ``Subject:``.
_RE_HEADER_RE = re.compile(r"^[ \t]*Re[ \t]*:", re.IGNORECASE | re.MULTILINE)
_DECK_RE = re.compile(
    r"(click\s+to\s+edit|speaker\s+notes?|slide\s+\d+|agenda\b|appendix\b"
    r"|confidential\s*[|\u2013-]\s*(?:google|microsoft))",
    re.IGNORECASE,
)
_ADDRESS_RE = re.compile(r"[\w.\-]+@[\w.\-]+\.\w{2,}")


def guess_doc_type(text: str, quality: Quality | None = None) -> str:
    """Guess the genre of an extracted exhibit from its header patterns.

    Email and memo are separated by one discriminator that survives OCR: the
    ``Sent:`` header. Mail clients write it and memo letterheads do not, whereas
    ``From:``, ``To:`` and ``Date:`` appear in both and so cannot carry the
    distinction on their own. The order is therefore:

    1. an explicit ``MEMORANDUM`` caption with no ``Sent:`` header is a memo --
       checked first, because such memos otherwise look exactly like email;
    2. a ``Re:`` topic line with no ``Sent:`` and no ``Subject:`` is a memo;
    3. two or more distinct message headers, plus either ``Sent:`` or an email
       address, is email -- a header block rather than prose with a colon in it;
    4. mostly-digit text is a table, slide furniture or many sparse pages is a
       deck, and anything else is ``other`` (contracts, filings, reports).

    A forwarded presentation stays classified by its covering message, which is
    the common shape of these exhibits: step 1 requires the absence of ``Sent:``,
    so an email quoting the word "memorandum" is still email.

    ``quality`` short-circuits to ``"unusable"`` when supplied and failing, so
    an unreadable scan is never reported as a confident genre.
    """
    if quality is not None and not quality.usable:
        return "unusable"

    # why: genre is judged on the first ~6,000 characters, not the whole
    # document, because every one of the header cues below is diagnostic only
    # where it appears -- at the top. An exhibit email with a forwarded deck
    # attached contains slide furniture further down, and a long thread
    # contains dozens of quoted `Sent:` lines; reading the whole text would
    # let the attachment outvote the covering message. ~6,000 characters is
    # several pages of mail header plus opening body.
    head = text[:6000]
    header_hits = len({m.group(1).lower() for m in _EMAIL_HEADER_RE.finditer(head)})
    has_sent = bool(_SENT_HEADER_RE.search(head))
    has_subject = bool(_SUBJECT_HEADER_RE.search(head))
    has_re = bool(_RE_HEADER_RE.search(head))
    n_addresses = len(_ADDRESS_RE.findall(head))

    if _MEMO_RE.search(head) and not has_sent:
        return "memo"
    if has_re and not has_sent and not has_subject and header_hits >= 1:
        return "memo"

    if header_hits >= 2 and (has_sent or n_addresses >= 1):
        return "email"
    if header_hits >= 3:
        return "email"

    digits = sum(c.isdigit() for c in text)
    non_space = sum(not c.isspace() for c in text)
    digit_ratio = digits / non_space if non_space else 0.0
    # why: the digit-share test runs over the WHOLE text, unlike the header
    # tests above, because being a table is a property of the whole document
    # rather than of its opening. `table` matters because tables are excluded
    # from the paragraph corpus: a cell is not a paragraph and a human cannot
    # reproducibly call one confidential.
    # why: UNDOCUMENTED - 0.35, 5 pages and 900 characters/page are unrecorded
    # choices. For scale, the triage census measured median 1,477 characters
    # per page for doj_google_2023 and 815 for doj_google_2020, so the 900 cut
    # sits between the two cases' medians -- a reader should expect this rule
    # to behave differently on the two collections and check it before relying
    # on `doc_type_guess` for anything but triage.
    if digit_ratio > 0.35:
        return "table"

    if _DECK_RE.search(head):
        return "deck"
    # Many pages carrying little text each is the signature of a slide deck.
    if quality is not None and quality.n_pages >= 5 and quality.chars_per_page < 900:
        return "deck"

    return "other"


# --- Production artifacts (flagged, never stripped) -------------------------

#: Bates stamps: the per-page production numbers counsel applies to discovery.
#: Case-specific prefixes, with ``\s*`` between prefix and digits because OCR
#: regularly inserts a space ("GOOG-DOJ-0 1823990").
#
# why: every pattern here was written against a string observed in a sampled
# document, which is the part no reader can recover from the regex:
#   goog_doj     GOOG-DOJ-03515216, and ranges as GOOG-DOJ-03515216/17 (UPX0072)
#   goog_at      the ad-tech production's GOOG-AT-MDL- and GOOG-AT-IMDL- forms
#   ms_msft      Microsoft/Activision productions, e.g. MS-ACT- and MSFT- stems
#   mck_maag     MCK-MAAG-1281663, one per McKinsey email, near the end of the body
#   atvi         Activision Blizzard's own prefix
#   generic      the catch-all for a production nobody has enumerated yet
# why: the digit runs are written as [\d\s]{6,12}\d rather than \d{6,} because
# the OCR text layer breaks long digit runs at arbitrary points -- observed as
# "GOOG-DOJ-131 23050" and "GOOG-DOJ-0203 93 88". A pattern that required
# contiguous digits matched the clean form and missed every broken one, which
# is how 27 Bates numbers survived cleaning; see the matching note on
# `clean.BATES_GENERAL_PATTERN`, where the same mistake was measured as a
# label leak (88.9% of the paragraphs still carrying one were confidential,
# against 15.3% for the rest).
BATES_PATTERNS: dict[str, re.Pattern[str]] = {
    "goog_doj": re.compile(r"GOOG[\-\s]?DOJ[\-\s]?[\d\s]{6,12}\d"),
    "goog_at": re.compile(r"GOOG[\-\s]?AT[\-\s]?(?:IMDL|MDL)?[\-\s]?[\d\s]{6,12}\d"),
    "goog_other": re.compile(r"GOOG[\-\s][A-Z]{2,8}[\-\s]\d{6,10}"),
    "ms_msft": re.compile(r"(?:MS|MSFT)[\-\s](?:ACT|FTC|CAND)?[\-\s]?\d{6,10}"),
    "mck_maag": re.compile(r"MCK[\-\s]MAAG[\-\s]?\d{6,8}"),
    "atvi": re.compile(r"ATVI[\-\s][A-Z]*[\-\s]?\d{6,10}"),
    "generic": re.compile(r"\b[A-Z]{2,6}(?:[\-\s][A-Z]{2,6}){1,3}[\-\s]\d{7,10}\b"),
}

#: Page identifiers the court clerk stamps on a filed exhibit, e.g. PX0038-012.
#
# why: observed as "PX0027-001" on every page of the FTC v. Microsoft sample.
# The en-dash alternative and the optional spaces around the separator are
# there because the text layer renders the hyphen inconsistently; without
# them the stamp survives on a minority of pages, which is the worst case --
# a leak that looks absent in spot checks.
PAGE_ID_RE = re.compile(r"\b(?:PX|RX|PTX|PSX|UPX|DX|JX)\d{3,5}\s?[\-\u2013]\s?\d{2,4}\b")

#: The notice counsel adds when sealed material was blacked out before filing.
#
# why: observed as the legend "REDACTED FOR PUBLIC FILING" on U.S. v. Google
# exhibit pages (UPX0072). Element [0] is used on its own below as
# `has_public_filing_notice`, so the ORDER of this tuple is load-bearing: the
# explicit legend is a different fact from "the word redacted appears
# somewhere", and the manifest reports them separately.
REDACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"REDACTED\s+FOR\s+PUBLIC\s+FILING", re.IGNORECASE),
    re.compile(r"\bREDACTED\b(?:\s+(?:VERSION|IN\s+(?:FULL|PART)|BY\s+AGREEMENT))?", re.IGNORECASE),
    re.compile(r"MATERIAL\s+(?:OMITTED|REDACTED)", re.IGNORECASE),
)

#: Confidentiality designations applied under the protective order. These are
#: the strongest form of label leakage in the corpus: a classifier that learns
#: "the page says HIGHLY CONFIDENTIAL" has learned the stamp, not the content.
#: Recording them is what makes the marker ablation possible.
#
# why: the observed strings behind these: "Microsoft Highly Confidential" on
# every page of the FTC v. Microsoft production; "Google Confidential and
# Proprietary" and "CONFIDENTIAL AND PROPRIETARY" on Google and McKinsey
# decks; and, specific to the Google exhibits, a *graded* vocabulary --
# HIGHLY CONFIDENTIAL, "Attorney-Client Privileged and Confidential",
# INTERNAL ONLY, "NEED TO KNOW BASIS ONLY". The grading is why these are
# scanned and recorded here rather than only stripped later: the grade is
# interesting for labelling, and it is precisely what must never reach the
# model, so it belongs in `has_author_marker`/the manifest flags and never in
# `text`.
CONFIDENTIALITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:MICROSOFT|GOOGLE|APPLE|SAMSUNG)\s+HIGHLY\s+CONFIDENTIAL", re.IGNORECASE),
    re.compile(r"HIGHLY\s+CONFIDENTIAL", re.IGNORECASE),
    re.compile(r"CONFIDENTIAL\s*[\u2013\-|]*\s*ATTORNEYS?.{0,3}\s*EYES\s+ONLY", re.IGNORECASE),
    re.compile(r"OUTSIDE\s+COUNSEL\s+ONLY", re.IGNORECASE),
    re.compile(r"SUBJECT\s+TO\s+(?:A\s+)?PROTECTIVE\s+ORDER", re.IGNORECASE),
    re.compile(r"CONFIDENTIAL\s+TREATMENT\s+REQUESTED", re.IGNORECASE),
    re.compile(r"(?:GOOGLE|MICROSOFT)\s+CONFIDENTIAL(?:\s+AND\s+PROPRIETARY)?", re.IGNORECASE),
    re.compile(r"\bPRIVILEGED\s+AND\s+CONFIDENTIAL\b", re.IGNORECASE),
)

#: The sticker the court reporter affixes: an exhibit number, often beside the
#: docket number.
#
# why: observed on UPX0072 as the sticker "Ex. No. UPX0072" printed next to
# the docket number "1:20-cv-03010-APM" -- which is what the third pattern
# here matches, and why a docket number counts as production furniture at all.
# Stickers are the single most label-correlated token imaginable: only an
# exhibit has one, and only internal documents became exhibits.
STICKER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bEX(?:HIBIT)?\.?\s*(?:NO\.?)?\s*(?:PX|RX|PTX|PSX|UPXD|UPX|DX|JX)\s?\d{3,5}\b",
               re.IGNORECASE),
    re.compile(r"\bEXHIBIT\s+\d{1,4}\b", re.IGNORECASE),
    re.compile(r"\b\d:\d{2}[\-\u2013]cv[\-\u2013]\d{3,5}\b"),  # 1:23-cv-00108
    re.compile(r"\b(?:PX|RX|PTX|PSX|UPXD|UPX)\d{4}\b"),
)


def scan_production_artifacts(text: str) -> dict[str, Any]:
    """Record which litigation-production artifacts a text contains.

    This module **flags and does not strip**: the paragraph cleaner in
    ``safedoc.text`` owns removal, and the report's marker ablation needs the
    raw text to still carry the stamps. What is produced here is a per-document
    checklist, plus a few matched examples so the cleaning rules can be written
    against real strings rather than guesses.
    """
    bates_hits: dict[str, int] = {}
    bates_examples: list[str] = []
    for name, pattern in BATES_PATTERNS.items():
        found = pattern.findall(text)
        if found:
            bates_hits[name] = len(found)
            bates_examples.extend(re.sub(r"\s+", " ", f).strip() for f in found[:2])

    page_ids = PAGE_ID_RE.findall(text)
    redaction = [p.pattern for p in REDACTION_PATTERNS if p.search(text)]
    confidentiality = [p.pattern for p in CONFIDENTIALITY_PATTERNS if p.search(text)]
    stickers = [p.pattern for p in STICKER_PATTERNS if p.search(text)]

    explicit_notice = bool(REDACTION_PATTERNS[0].search(text))

    return {
        "has_bates": bool(bates_hits),
        "bates_schemes": sorted(bates_hits),
        "n_bates_matches": sum(bates_hits.values()),
        "bates_examples": sorted(set(bates_examples))[:5],
        "has_page_id": bool(page_ids),
        "n_page_id_matches": len(page_ids),
        "page_id_examples": sorted({re.sub(r"\s+", "", p) for p in page_ids})[:5],
        "has_redaction_notice": bool(redaction),
        "has_public_filing_notice": explicit_notice,
        "n_redaction_patterns": len(redaction),
        "has_confidentiality_stamp": bool(confidentiality),
        "n_confidentiality_patterns": len(confidentiality),
        "has_exhibit_sticker": bool(stickers),
        "n_sticker_patterns": len(stickers),
    }


# --- Extractor comparison ----------------------------------------------------


def sample_for_comparison(
    pdf_paths: Sequence[Path], n: int = 10, seed: int = SEED
) -> list[Path]:
    """Pick ``n`` PDFs for the extractor comparison, spread across cases.

    Sampling is seeded and stratified by parent directory so the comparison
    covers all three courts' scanning practice rather than whichever case
    happens to sort first, and so it reproduces exactly on a re-run.
    """
    by_case: dict[str, list[Path]] = {}
    for path in sorted(pdf_paths):
        by_case.setdefault(path.parent.name, []).append(path)

    rng = random.Random(seed)
    for paths in by_case.values():
        rng.shuffle(paths)

    picked: list[Path] = []
    cases = sorted(by_case)
    index = 0
    while len(picked) < n and any(by_case[c] for c in cases):
        case = cases[index % len(cases)]
        if by_case[case]:
            picked.append(by_case[case].pop())
        index += 1
    return picked


def compare_extractors(
    pdf_paths: Sequence[Path],
) -> list[dict[str, Any]]:
    """Run every extractor in :data:`EXTRACTORS` over the same PDFs.

    Returns one row per ``(document, extractor)`` pair carrying characters
    extracted, pages, wall-clock seconds and the quality measures from
    :func:`text_quality`. Nobody appears to have published such a comparison on
    litigation exhibit scans, so this is measured rather than assumed.
    """
    rows: list[dict[str, Any]] = []
    for path in pdf_paths:
        for name in EXTRACTORS:
            result = EXTRACTORS[name](path)
            quality = text_quality(result.text, result.n_pages)
            rows.append(
                {
                    "document": f"{path.parent.name}/{path.stem}",
                    "extractor": name,
                    "n_pages": result.n_pages,
                    "n_chars": quality.n_chars,
                    "chars_per_page": quality.chars_per_page,
                    "garbage_ratio": quality.garbage_ratio,
                    "alpha_ratio": quality.alpha_ratio,
                    "looks_like_garbage": not quality.usable,
                    "unusable_reason": quality.reason,
                    "seconds": round(result.seconds, 2),
                    "error": result.error,
                }
            )
            log.info(
                "%s | %-11s %7d chars  garbage=%.3f  %.1fs%s",
                path.stem,
                name,
                quality.n_chars,
                quality.garbage_ratio,
                result.seconds,
                f"  ERROR {result.error}" if result.error else "",
            )
    return rows


def choose_default_extractor(rows: Sequence[dict[str, Any]]) -> tuple[str, str]:
    """Pick a default extractor from comparison rows, with the reasoning.

    The decision rule, in order: fewest documents judged unreadable, then lower
    mean ``garbage_ratio``, then more characters recovered. Speed is reported
    but is not a tie-breaker -- extraction runs once and the text is cached,
    whereas a worse text layer contaminates every downstream result.

    Returns
    -------
    (str, str)
        The winning extractor and a one-sentence justification naming the
        numbers that decided it.
    """
    if not rows:
        raise ValueError("no comparison rows to choose from")

    stats: dict[str, dict[str, float]] = {}
    for name in {r["extractor"] for r in rows}:
        subset = [r for r in rows if r["extractor"] == name]
        n = len(subset)
        stats[name] = {
            "n_docs": n,
            "n_garbage": sum(bool(r["looks_like_garbage"]) for r in subset),
            "mean_garbage_ratio": sum(r["garbage_ratio"] for r in subset) / n,
            "total_chars": sum(r["n_chars"] for r in subset),
            "total_seconds": sum(r["seconds"] for r in subset),
            "n_errors": sum(bool(r["error"]) for r in subset),
        }

    winner = min(
        stats,
        key=lambda name: (
            stats[name]["n_errors"],
            stats[name]["n_garbage"],
            stats[name]["mean_garbage_ratio"],
            -stats[name]["total_chars"],
        ),
    )
    loser_names = [n for n in sorted(stats) if n != winner]
    win = stats[winner]
    parts = [
        f"{winner} chosen: {int(win['n_garbage'])}/{int(win['n_docs'])} documents unreadable, "
        f"mean garbage ratio {win['mean_garbage_ratio']:.3f}, "
        f"{int(win['total_chars']):,} characters recovered in {win['total_seconds']:.0f}s"
    ]
    for name in loser_names:
        other = stats[name]
        parts.append(
            f"{name} gave {int(other['n_garbage'])}/{int(other['n_docs'])} unreadable, "
            f"mean garbage ratio {other['mean_garbage_ratio']:.3f}, "
            f"{int(other['total_chars']):,} characters in {other['total_seconds']:.0f}s"
        )
    return winner, "; ".join(parts) + "."


def render_comparison_table(
    rows: Sequence[dict[str, Any]], winner: str, rationale: str
) -> str:
    """Render the extractor comparison as a Markdown report.

    Per-document rows come first so the choice can be audited, then a summary,
    then the decision. Written to :data:`COMPARISON_PATH`.
    """
    documents = sorted({r["document"] for r in rows})
    names = sorted({r["extractor"] for r in rows})
    indexed = {(r["document"], r["extractor"]): r for r in rows}

    lines = [
        "# PDF extractor comparison on antitrust trial exhibits",
        "",
        f"`pypdf` versus `pdfplumber` on the same {len(documents)} exhibit PDFs, sampled with "
        f"seed {SEED} and stratified across the three cases.",
        "",
        "These documents are scans with an OCR text layer of uneven quality, and no published",
        "evaluation of PDF extractors on litigation exhibits was found, so the default is chosen",
        "on measurement rather than on reputation.",
        "",
        "`garbage ratio` is the share of alphabetic tokens of three or more letters that fail a",
        "plausibility test (no vowel, four or more identical letters in a row, or five or more",
        "consecutive consonants). `unreadable` applies this project's usability thresholds:",
        f"at least {MIN_USABLE_CHARS} characters, at least {MIN_CHARS_PER_PAGE} characters per",
        f"page, garbage ratio at most {MAX_GARBAGE_RATIO}, and alphabetic share at least",
        f"{MIN_ALPHA_RATIO}.",
        "",
        "## Per document",
        "",
        "| Document | Pages | " + " | ".join(f"{n} chars" for n in names) + " | "
        + " | ".join(f"{n} garbage" for n in names) + " | "
        + " | ".join(f"{n} sec" for n in names) + " | Winner |",
        "|---|---:|" + "---:|" * (3 * len(names)) + "---|",
    ]

    for document in documents:
        cells: list[str] = []
        pages = 0
        for name in names:
            row = indexed.get((document, name))
            pages = max(pages, int(row["n_pages"]) if row else 0)
        for name in names:
            row = indexed.get((document, name))
            cells.append(f"{int(row['n_chars']):,}" if row else "-")
        for name in names:
            row = indexed.get((document, name))
            cells.append(
                ("**" + f"{row['garbage_ratio']:.3f}" + "**")
                if row and row["looks_like_garbage"]
                else (f"{row['garbage_ratio']:.3f}" if row else "-")
            )
        for name in names:
            row = indexed.get((document, name))
            cells.append(f"{row['seconds']:.2f}" if row else "-")

        candidates = [indexed[(document, n)] for n in names if (document, n) in indexed]
        best = min(
            candidates,
            key=lambda r: (bool(r["error"]), bool(r["looks_like_garbage"]), r["garbage_ratio"], -r["n_chars"]),
        )
        lines.append(f"| `{document}` | {pages} | " + " | ".join(cells) + f" | {best['extractor']} |")

    lines += ["", "## Summary", "", "| Extractor | Docs | Unreadable | Mean garbage ratio | Total chars | Total sec | Errors |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        subset = [r for r in rows if r["extractor"] == name]
        n = len(subset)
        lines.append(
            f"| `{name}` | {n} | {sum(bool(r['looks_like_garbage']) for r in subset)} "
            f"| {sum(r['garbage_ratio'] for r in subset) / n:.3f} "
            f"| {sum(r['n_chars'] for r in subset):,} "
            f"| {sum(r['seconds'] for r in subset):.1f} "
            f"| {sum(bool(r['error']) for r in subset)} |"
        )

    lines += [
        "",
        "## Decision",
        "",
        f"**Default extractor: `{winner}`.**",
        "",
        rationale,
        "",
        "Selection rule, applied in order: fewest extraction errors, then fewest documents judged",
        "unreadable, then lower mean garbage ratio, then more characters recovered. Wall-clock time",
        "is reported but is not a tie-breaker, because extraction runs once and its output is cached",
        "while a poorer text layer would degrade every downstream measurement.",
        "",
        "The other extractor is retained as a per-document fallback (see `FALLBACK_EXTRACTOR_ORDER`),",
        "so a document the default fails on is still recovered and the manifest's `extractor_used`",
        "records which one produced each text.",
        "",
    ]
    return "\n".join(lines)


# --- Manifest ----------------------------------------------------------------

MANIFEST_FIELDS: tuple[str, ...] = (
    "exhibit_id",
    "case",
    "source",
    "source_url",
    "local_pdf",
    "local_txt",
    "n_pages",
    "n_chars",
    "extractor_used",
    "doc_type_guess",
    "has_bates",
    "has_redaction_notice",
    "has_confidentiality_stamp",
    "sha256",
)
"""The columns the brief requires, in order. :class:`ExhibitRecord` adds
diagnostics after these; readers that only want the contract can project onto
this tuple."""


@dataclass(slots=True)
class ExhibitRecord:
    """One manifest row: everything known about a downloaded exhibit.

    Paths are stored relative to the repository root so the manifest stays
    portable, which matters because the manifest is committed while the PDFs
    and text are not.
    """

    exhibit_id: str
    case: str
    source: str
    source_url: str
    local_pdf: str
    local_txt: str
    n_pages: int
    n_chars: int
    extractor_used: str
    doc_type_guess: str
    has_bates: bool
    has_redaction_notice: bool
    has_confidentiality_stamp: bool
    sha256: str

    # --- diagnostics beyond the required contract ---
    sha256_txt: str = ""
    pdf_bytes: int = 0
    chars_per_page: float = 0.0
    garbage_ratio: float = 0.0
    alpha_ratio: float = 0.0
    usable: bool = True
    unusable_reason: str = ""
    has_page_id: bool = False
    has_exhibit_sticker: bool = False
    has_public_filing_notice: bool = False
    is_native_placeholder: bool = False
    bates_schemes: list[str] = field(default_factory=list)
    bates_examples: list[str] = field(default_factory=list)
    page_id_examples: list[str] = field(default_factory=list)
    index_title: str = ""
    filename_flags: list[str] = field(default_factory=list)
    extractor_seconds: float = 0.0
    fetched_at: str = ""

    def to_json_dict(self) -> dict[str, Any]:
        """Return a dict with the required fields first, diagnostics after."""
        full = asdict(self)
        ordered = {k: full.pop(k) for k in MANIFEST_FIELDS}
        ordered.update(full)
        return ordered


def load_manifest(path: Path | None = None) -> dict[tuple[str, str], dict[str, Any]]:
    """Read the manifest into a ``(case, exhibit_id) -> row`` mapping.

    Returns an empty mapping when the manifest does not exist yet, so callers
    can treat the first run and a resumed run identically.
    """
    path = path or MANIFEST_PATH
    if not path.exists():
        return {}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                log.warning("%s:%d is not valid JSON; skipping", path.name, line_no)
                continue
            rows[(row.get("case", ""), row.get("exhibit_id", ""))] = row
    return rows


def write_manifest(
    records: Iterable[ExhibitRecord | dict[str, Any]], path: Path | None = None
) -> Path:
    """Write the manifest as JSONL, sorted by case then exhibit id.

    Rewrites the whole file rather than appending, so re-running never leaves
    duplicate rows for the same exhibit. Sorting makes the committed file's
    diffs readable.
    """
    path = path or MANIFEST_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = [r.to_json_dict() if isinstance(r, ExhibitRecord) else dict(r) for r in records]
    rows.sort(key=lambda r: (r.get("case", ""), r.get("exhibit_id", "")))

    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n")
    log.info("wrote %d manifest rows to %s", len(rows), path)
    return path


def iter_text_paths(case_keys: Sequence[str] | None = None) -> Iterator[Path]:
    """Yield the extracted ``.txt`` files on disk, for downstream stages."""
    root = exhibits_root()
    for key in case_keys or list(CASES):
        yield from sorted((root / key).glob("*.txt"))
