"""Download real internal business documents from the UCSF Industry Documents Library.

The library publishes documents produced in litigation discovery: internal email,
Word memos and reports written by employees of McKinsey, Mallinckrodt and others
with no expectation of publication. That is exactly the register SafeDocument has
to classify, and it is the reason this source carries the project's *real* training
and validation paragraphs. These documents are never used for the held-out test
slices (see `config.SLICES`): the test slices come from court exhibits and EDGAR so
that evaluation documents are drawn from a different production pipeline than the
documents the models were fitted on.

Two public endpoints are used, neither of which requires a key:

* Metadata, a Solr core: ``https://metadata.idl.ucsf.edu/solr/ltdl3/query``.
  The handler ignores ``rows``, ``fl`` and facet parameters, so every request
  returns a full 1000-document page of roughly 1 MB whatever we ask for. Paging is
  therefore done with Solr's ``cursorMark`` and the page size is a server
  constant, not a tunable.
* Text, a public S3 bucket: ``ucsf-idl-dataset``. The 8-character document ID is
  exploded into a directory path of its first four characters, so document
  ``ffbb0256`` lives at ``f/f/b/b/ffbb0256/ffbb0256.ocr``.

No published terms of service were found for the Solr endpoint, so this module
throttles itself to roughly one request per second and retries with exponential
backoff rather than hammering a service that a university runs for researchers.

Scope: this module stops at *raw* document text plus a manifest. Paragraph
segmentation, stamp stripping and cleaning belong to ``safedoc.text``, and nothing
here imports it or emits `safedoc.schema.Paragraph` records.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from safedoc.config import MANIFESTS, RAW, SEED

# --- Endpoints ---------------------------------------------------------------

SOLR_URL = "https://metadata.idl.ucsf.edu/solr/ltdl3/query"
S3_BASE = "https://ucsf-idl-dataset.s3.amazonaws.com"

USER_AGENT = "safedoc-academic-crawler/0.1 (university coursework; polite, 1 req/s)"
"""Deliberately generic. The endpoint publishes no contact requirement, and a
User-Agent is not the place to leak the operator's identity."""

SOLR_PAGE_ROWS = 1000
"""Documents per Solr page. A server-side constant: ``rows`` is ignored."""

REQUEST_TIMEOUT = (10.0, 90.0)
"""(connect, read) seconds. Solr pages are ~1 MB and occasionally slow."""

DEFAULT_THROTTLE_S = 1.0
"""Minimum seconds between requests to one host."""


# --- Paths -------------------------------------------------------------------

RAW_UCSF = RAW / "ucsf"
"""Raw ``.ocr`` text and metadata cache. Gitignored: the documents remain under
the copyright of the companies whose staff wrote them, so the repository ships
the download scripts and the manifest instead of the corpus."""

SOLR_CACHE_DIR = RAW_UCSF / "solr"
METADATA_PATH = RAW_UCSF / "metadata.jsonl"
FAILURE_LEDGER_PATH = RAW_UCSF / "_failures.json"

MANIFEST_PATH = MANIFESTS / "ucsf_documents.jsonl"
"""Committed to git: document IDs, provenance and text checksums are publishable
even though the text itself is not."""


# --- Collection queries ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CollectionQuery:
    """One Solr query that defines a slice of the corpus we want to sample from.

    `source` is the value downstream stages must put in `schema.COLUMNS['source']`,
    so it is pinned here next to the query that produced the documents rather than
    being re-derived later from a collection string.
    """

    key: str
    source: str
    solr_query: str
    label: str
    expected_num_found: int
    """Record count observed when the endpoints were verified (2026-12-09). Used
    only as a sanity check in logs: the library keeps ingesting, so a drift is
    informational, not an error."""


QUERIES: dict[str, CollectionQuery] = {
    "mckinsey_emails": CollectionQuery(
        key="mckinsey_emails",
        source="ucsf_mckinsey",
        solr_query='collection:"McKinsey Documents" AND type:email',
        label="McKinsey email",
        expected_num_found=31_945,
    ),
    "mckinsey_docx": CollectionQuery(
        key="mckinsey_docx",
        source="ucsf_mckinsey",
        solr_query='collection:"McKinsey Documents" AND originalformat:docx',
        label="McKinsey docx memo",
        expected_num_found=1_463,
    ),
    "mallinckrodt_emails": CollectionQuery(
        key="mallinckrodt_emails",
        source="ucsf_mallinckrodt",
        solr_query='collection:"Mallinckrodt Litigation Documents" AND type:email',
        label="Mallinckrodt email",
        expected_num_found=550_673,
    ),
}


# --- Metadata fields we keep -------------------------------------------------

KEEP_FIELDS: tuple[str, ...] = (
    "id",
    "collection",
    "type",
    "originalformat",
    "title",
    "documentdate",
    "datesent",
    "datereceived",
    "bates",
    "custodian",
    "author",
    "recipient",
    "pages",
    "filename",
    "genre",
    "redacted",
    "availability",
)
"""Solr returns ~25 fields per document and `fl` is ignored, so trimming happens
client-side. This matters: the Mallinckrodt walk sees 550k records, and keeping
them whole would mean caching ~600 MB of JSON to sample 250 documents from it."""

PRESENTATION_FORMATS = frozenset(
    {"ppt", "pptx", "pps", "ppsx", "pot", "potx", "odp", "key"}
)
"""Slide decks are excluded from the corpus entirely. Their extracted text is
template debris and chart numbers detached from the axes that gave them meaning,
so a 'confidential' judgement on a deck paragraph is not reproducible by a human
annotator either. Dropping them is a labelling-validity decision, not a
convenience: see docs/labelling_guideline.md."""


# --- Errors ------------------------------------------------------------------


class UcsfFetchError(RuntimeError):
    """Base class for fetch failures from either UCSF endpoint."""


class TransientFetchError(UcsfFetchError):
    """A failure worth retrying: connection reset, timeout, 429, 5xx."""


class PermanentFetchError(UcsfFetchError):
    """A failure that retrying cannot fix: 404, 403, malformed payload."""


class UndecodableTextError(PermanentFetchError):
    """The ``.ocr`` object is not decodable text.

    A minority of objects in the bucket are raw binary (an undecoded original
    attachment rather than extracted text). Feeding those to the segmenter would
    produce garbage paragraphs, so they are skipped and their IDs logged.
    """


RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


# --- Throttling --------------------------------------------------------------


class RateLimiter:
    """Blocking minimum-interval limiter, one instance per host.

    Separate instances per host keep the Solr walk from being slowed by S3 and
    vice versa; the monotonic clock keeps it correct across system clock changes.
    """

    def __init__(self, min_interval_s: float = DEFAULT_THROTTLE_S) -> None:
        self.min_interval_s = max(0.0, min_interval_s)
        self._next_allowed = 0.0

    def acquire(self) -> None:
        now = time.monotonic()
        if now < self._next_allowed:
            time.sleep(self._next_allowed - now)
        self._next_allowed = max(now, self._next_allowed) + self.min_interval_s


def make_session() -> requests.Session:
    """A session with the project's User-Agent and connection reuse."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    return session


@retry(
    retry=retry_if_exception_type(TransientFetchError),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    stop=stop_after_attempt(5),
    reraise=True,
)
def _get(
    session: requests.Session,
    url: str,
    *,
    limiter: RateLimiter,
    params: dict[str, Any] | None = None,
) -> requests.Response:
    """GET with throttling, and a transient/permanent split for retry control.

    The limiter is acquired *inside* the retried body so that a retry storm cannot
    burst past the rate limit; tenacity's backoff then stacks on top of it.
    """
    limiter.acquire()
    try:
        response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:  # connection/timeout level
        raise TransientFetchError(f"{type(exc).__name__} for {url}") from exc

    if response.status_code in RETRY_STATUS:
        raise TransientFetchError(f"HTTP {response.status_code} for {url}")
    if response.status_code >= 400:
        raise PermanentFetchError(f"HTTP {response.status_code} for {url}")
    return response


# --- S3 text -----------------------------------------------------------------


def exploded_key(doc_id: str) -> str:
    """Return the bucket key for a document ID, e.g. ``f/f/b/b/ffbb0256``.

    The bucket shards on the first four characters of the ID to keep any one
    prefix small; the ID is repeated as the leaf directory.
    """
    doc_id = doc_id.strip().lower()
    if len(doc_id) < 4 or not doc_id.isalnum():
        raise ValueError(f"not a UCSF document id: {doc_id!r}")
    return "/".join(doc_id[:4]) + f"/{doc_id}"


def s3_text_url(doc_id: str) -> str:
    """Public URL of a document's extracted-text (``.ocr``) object."""
    doc_id = doc_id.strip().lower()
    return f"{S3_BASE}/{exploded_key(doc_id)}/{doc_id}.ocr"


def cached_text_path(doc_id: str) -> Path:
    """Local cache path for a document's raw text."""
    return RAW_UCSF / f"{doc_id.strip().lower()}.ocr"


_ALLOWED_CONTROL = frozenset("\t\n\r\f\v")


def decode_document_text(raw: bytes) -> str:
    """Decode a ``.ocr`` payload, raising `UndecodableTextError` if it is binary.

    Three checks, cheapest first. A NUL byte never appears in the library's
    extracted text but is ubiquitous in the stray binary objects; a UTF-8 failure
    is decisive (we do not fall back to cp1252, which would "succeed" on anything
    and so defeat the check); and a high density of other control characters
    catches binary that happens to be NUL-free and UTF-8-clean.
    """
    if b"\x00" in raw:
        raise UndecodableTextError("payload contains NUL bytes")
    try:
        # utf-8-sig: Mallinckrodt email exports are commonly BOM-prefixed.
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UndecodableTextError(f"not valid UTF-8: {exc}") from exc

    if text:
        control = sum(
            1 for ch in text if ch < " " and ch not in _ALLOWED_CONTROL
        )
        if control / len(text) > 0.02:
            raise UndecodableTextError("dense control characters, looks binary")
    return text


def fetch_document_text(
    doc_id: str,
    *,
    session: requests.Session,
    limiter: RateLimiter,
) -> str:
    """Return a document's raw text, reading the local cache when present.

    Caching on disk and keying on the document ID is what makes the whole fetch
    idempotent: re-running the script costs zero S3 requests for documents already
    held, so raising a target only downloads the increment.
    """
    path = cached_text_path(doc_id)
    if path.exists():
        return decode_document_text(path.read_bytes())

    response = _get(session, s3_text_url(doc_id), limiter=limiter)
    text = decode_document_text(response.content)  # raises before anything is kept

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(response.content)
    os.replace(tmp, path)  # atomic: a killed run never leaves a truncated cache
    return text


# --- Solr walk ---------------------------------------------------------------


def is_presentation(record: dict[str, Any]) -> bool:
    """True if a metadata record describes a slide deck.

    Applied client-side rather than by adding ``NOT type:presentation`` to the
    query, so that the queries stay byte-identical to the ones verified against
    the live endpoint and the exclusion stays visible in this codebase.
    """
    fmt = str(_first(record.get("originalformat")) or "").strip().lower()
    if fmt in PRESENTATION_FORMATS:
        return True
    types = record.get("type") or []
    if isinstance(types, str):
        types = [types]
    return any("presentation" in str(t).lower() for t in types)


def _first(value: Any) -> Any:
    """Solr returns most fields as single-element lists; take the scalar."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _trim(record: dict[str, Any]) -> dict[str, Any]:
    return {k: record[k] for k in KEEP_FIELDS if k in record}


def iter_solr_pages(
    solr_query: str,
    *,
    session: requests.Session,
    limiter: RateLimiter,
) -> Iterator[tuple[list[dict[str, Any]], int]]:
    """Yield ``(documents, num_found)`` for each cursor page of a Solr query.

    Deep paging uses ``cursorMark`` because Solr's ``start`` offset degrades badly
    past a few thousand rows and is not stable while the index is being written to.
    The walk ends when the server returns the cursor it was given.
    """
    cursor = "*"
    seen = 0
    while True:
        params = {
            "q": solr_query,
            "wt": "json",
            "sort": "id asc",
            "cursorMark": cursor,
        }
        payload = _get(session, SOLR_URL, limiter=limiter, params=params).json()
        try:
            block = payload["response"]
            docs = block["docs"]
            num_found = int(block["numFound"])
            next_cursor = payload["nextCursorMark"]
        except (KeyError, TypeError, ValueError) as exc:
            raise PermanentFetchError(f"unexpected Solr payload: {exc}") from exc

        if docs:
            seen += len(docs)
            yield docs, num_found

        if next_cursor == cursor or not docs:
            return
        cursor = next_cursor

        # Guard against a server that never stops advancing the cursor.
        if seen > num_found + SOLR_PAGE_ROWS:
            raise PermanentFetchError(
                f"walk exceeded numFound={num_found} after {seen} records"
            )


@dataclass(frozen=True, slots=True)
class SolrIndex:
    """A completed, cached walk of one collection query.

    Holds only document IDs in memory; the trimmed metadata stays on disk and is
    read back on demand for the handful of IDs actually sampled.
    """

    query: CollectionQuery
    doc_ids: tuple[str, ...]
    num_found: int
    n_presentations_skipped: int
    cache_path: Path
    fetched_at: str

    def metadata_for(self, wanted: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Stream the on-disk walk cache and return records for `wanted` IDs."""
        want = set(wanted)
        found: dict[str, dict[str, Any]] = {}
        with gzip.open(self.cache_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                record = json.loads(line)
                doc_id = record.get("id")
                if doc_id in want:
                    found[doc_id] = record
                    if len(found) == len(want):
                        break
        return found


def _index_paths(key: str) -> tuple[Path, Path]:
    return (
        SOLR_CACHE_DIR / f"{key}.jsonl.gz",
        SOLR_CACHE_DIR / f"{key}.index.json",
    )


def build_solr_index(
    query_key: str,
    *,
    session: requests.Session,
    limiter: RateLimiter,
    refresh: bool = False,
    progress: bool = True,
) -> SolrIndex:
    """Walk every page of a collection query once, cache it, and return the index.

    The walk must cover the *whole* result set before sampling. Document IDs sort
    into ingestion batches, and a batch is one custodian's mailbox loaded on one
    day, so the first N IDs are a handful of people's correspondence rather than a
    sample of the collection. For Mallinckrodt that is 551 pages and ~630 MB, which
    is also why the result is cached: the sidecar index file is written atomically
    and only after a complete walk, so its presence means "this walk finished" and
    re-runs cost zero metadata requests.
    """
    query = QUERIES[query_key]
    cache_path, sidecar_path = _index_paths(query_key)

    if sidecar_path.exists() and cache_path.exists() and not refresh:
        meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
        return SolrIndex(
            query=query,
            doc_ids=tuple(_read_ids(cache_path)),
            num_found=int(meta.get("num_found", 0)),
            n_presentations_skipped=int(meta.get("n_presentations_skipped", 0)),
            cache_path=cache_path,
            fetched_at=str(meta.get("fetched_at", "")),
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cache = cache_path.with_suffix(".jsonl.gz.part")

    doc_ids: list[str] = []
    num_found = 0
    n_presentations = 0
    bar = None

    try:
        with gzip.open(tmp_cache, "wt", encoding="utf-8") as fh:
            pages = iter_solr_pages(
                query.solr_query, session=session, limiter=limiter
            )
            for docs, reported in pages:
                num_found = reported
                if bar is None and progress:
                    bar = _make_bar(reported, f"solr {query_key}")
                for record in docs:
                    if is_presentation(record):
                        n_presentations += 1
                        continue
                    doc_id = record.get("id")
                    if not doc_id:
                        continue
                    doc_ids.append(doc_id)
                    fh.write(json.dumps(_trim(record), sort_keys=True) + "\n")
                if bar is not None:
                    bar.update(len(docs))
    finally:
        if bar is not None:
            bar.close()

    os.replace(tmp_cache, cache_path)
    fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
    sidecar_path.write_text(
        json.dumps(
            {
                "key": query_key,
                "solr_query": query.solr_query,
                "num_found": num_found,
                "n_records": len(doc_ids),
                "n_presentations_skipped": n_presentations,
                "fetched_at": fetched_at,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return SolrIndex(
        query=query,
        doc_ids=tuple(doc_ids),
        num_found=num_found,
        n_presentations_skipped=n_presentations,
        cache_path=cache_path,
        fetched_at=fetched_at,
    )


def _read_ids(cache_path: Path) -> Iterator[str]:
    with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            doc_id = json.loads(line).get("id")
            if doc_id:
                yield doc_id


def _make_bar(total: int, desc: str):
    from tqdm import tqdm

    return tqdm(total=total, desc=desc, unit="rec", leave=False)


# --- Sampling ----------------------------------------------------------------


def shuffled_candidates(index: SolrIndex, *, seed: int = SEED) -> list[str]:
    """Return every document ID of a collection in a seeded random order.

    Shuffle-then-take rather than `random.sample`: the prefix of a shuffled list is
    stable as the target grows, so raising `--mckinsey-emails` from 400 to 500 keeps
    the original 400 documents and downloads 100 more, instead of redrawing a
    different sample and invalidating labels already collected on the old one.
    The list is sorted first so the order depends only on the seed, never on the
    order the server happened to page records back in.
    """
    candidates = sorted(index.doc_ids)
    random.Random(seed).shuffle(candidates)
    return candidates


# --- Failure ledger ----------------------------------------------------------


def load_failures() -> dict[str, dict[str, Any]]:
    """Document IDs known to be unusable, so re-runs do not re-request them."""
    if not FAILURE_LEDGER_PATH.exists():
        return {}
    try:
        return json.loads(FAILURE_LEDGER_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_failures(failures: dict[str, dict[str, Any]]) -> None:
    FAILURE_LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    FAILURE_LEDGER_PATH.write_text(
        json.dumps(failures, indent=2, sort_keys=True), encoding="utf-8"
    )


# --- Manifest and metadata cache ---------------------------------------------

MANIFEST_FIELDS: tuple[str, ...] = (
    "doc_id",
    "source",
    "collection",
    "type",
    "originalformat",
    "title",
    "date",
    "bates",
    "s3_url",
    "n_chars",
    "sha256",
)


def manifest_row(
    doc_id: str,
    record: dict[str, Any],
    text: str,
    *,
    source: str,
) -> dict[str, Any]:
    """Build the committed manifest row for one downloaded document.

    The sha256 of the raw text is the substitute for shipping the text: a reader
    who re-downloads the corpus can prove byte-for-byte that they reconstructed the
    same documents this project's results were computed on.
    """
    collections = record.get("collection") or []
    if isinstance(collections, str):
        collections = [collections]
    types = record.get("type") or []
    if isinstance(types, str):
        types = [types]

    return {
        "doc_id": doc_id,
        "source": source,
        "collection": "; ".join(str(c) for c in collections),
        "type": "; ".join(str(t).lower() for t in types),
        "originalformat": str(_first(record.get("originalformat")) or "").lower(),
        "title": _first(record.get("title")),
        "date": _first(record.get("documentdate")) or _first(record.get("datesent")),
        "bates": _first(record.get("bates")),
        "s3_url": s3_text_url(doc_id),
        "n_chars": len(text),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def load_manifest() -> dict[str, dict[str, Any]]:
    """Existing manifest rows keyed by doc_id, for idempotent merging."""
    if not MANIFEST_PATH.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[row["doc_id"]] = row
    return rows


def write_manifest(rows: dict[str, dict[str, Any]]) -> Path:
    """Rewrite the manifest deterministically (sorted) so git diffs stay readable."""
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows.values(), key=lambda r: (r.get("source", ""), r["doc_id"]))
    tmp = MANIFEST_PATH.with_suffix(".jsonl.part")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in ordered:
            fh.write(json.dumps({k: row.get(k) for k in MANIFEST_FIELDS}) + "\n")
    os.replace(tmp, MANIFEST_PATH)
    return MANIFEST_PATH


def load_metadata_cache() -> dict[str, dict[str, Any]]:
    """Cached Solr records for documents we have downloaded, keyed by doc_id."""
    if not METADATA_PATH.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with METADATA_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("id"):
                rows[record["id"]] = record
    return rows


def write_metadata_cache(records: dict[str, dict[str, Any]]) -> Path:
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = METADATA_PATH.with_suffix(".jsonl.part")
    with tmp.open("w", encoding="utf-8") as fh:
        for doc_id in sorted(records):
            fh.write(json.dumps(records[doc_id], sort_keys=True) + "\n")
    os.replace(tmp, METADATA_PATH)
    return METADATA_PATH


# --- Orchestration -----------------------------------------------------------


@dataclass(slots=True)
class FetchStats:
    """Per-collection outcome counts, for the run summary."""

    key: str
    label: str
    requested: int = 0
    fetched: int = 0
    already_cached: int = 0
    skipped_binary: int = 0
    skipped_empty: int = 0
    failed_http: int = 0
    exhausted: bool = False
    """True if the collection ran out of candidate IDs before hitting the target."""
    n_chars: int = 0
    failed_ids: list[str] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)

    @property
    def available(self) -> int:
        """Documents on disk for this collection after the run."""
        return self.fetched + self.already_cached


def fetch_collection(
    query_key: str,
    target: int,
    *,
    session: requests.Session,
    solr_limiter: RateLimiter,
    s3_limiter: RateLimiter,
    manifest: dict[str, dict[str, Any]],
    metadata_cache: dict[str, dict[str, Any]],
    failures: dict[str, dict[str, Any]],
    seed: int = SEED,
    refresh_index: bool = False,
    progress: bool = True,
) -> FetchStats:
    """Sample and download `target` usable documents from one collection query.

    Walks down the seeded shuffle until `target` documents are in hand rather than
    taking exactly `target` IDs: binary objects and missing keys would otherwise
    silently shrink the corpus below the size the experiment was designed around.
    """
    query = QUERIES[query_key]
    stats = FetchStats(key=query_key, label=query.label, requested=target)
    if target <= 0:
        return stats

    index = build_solr_index(
        query_key,
        session=session,
        limiter=solr_limiter,
        refresh=refresh_index,
        progress=progress,
    )
    candidates = shuffled_candidates(index, seed=seed)

    # Pick the IDs first, then read their metadata back from the walk cache in one
    # streaming pass: no extra Solr requests, and no 550k records held in memory.
    chosen: list[str] = []
    for doc_id in candidates:
        if len(chosen) >= target + _slack(target):
            break
        if doc_id in failures:
            continue
        chosen.append(doc_id)
    records = index.metadata_for(chosen)

    bar = _make_bar(target, f"text {query_key}") if progress else None
    try:
        for doc_id in chosen:
            if stats.available >= target:
                break
            was_cached = cached_text_path(doc_id).exists()
            try:
                text = fetch_document_text(
                    doc_id, session=session, limiter=s3_limiter
                )
            except UndecodableTextError:
                stats.skipped_binary += 1
                stats.failed_ids.append(doc_id)
                failures[doc_id] = {"reason": "undecodable", "query": query_key}
                continue
            except PermanentFetchError as exc:
                stats.failed_http += 1
                stats.failed_ids.append(doc_id)
                failures[doc_id] = {
                    "reason": str(exc),
                    "query": query_key,
                }
                continue
            except TransientFetchError as exc:
                # Retries are exhausted by the time this escapes `_get`.
                stats.failed_http += 1
                stats.failed_ids.append(doc_id)
                failures[doc_id] = {"reason": str(exc), "query": query_key}
                continue

            if not text.strip():
                stats.skipped_empty += 1
                stats.failed_ids.append(doc_id)
                failures[doc_id] = {"reason": "empty", "query": query_key}
                continue

            record = records.get(doc_id) or {"id": doc_id}
            metadata_cache[doc_id] = record
            manifest[doc_id] = manifest_row(
                doc_id, record, text, source=query.source
            )
            stats.doc_ids.append(doc_id)
            stats.n_chars += len(text)
            if was_cached:
                stats.already_cached += 1
            else:
                stats.fetched += 1
            if bar is not None:
                bar.update(1)
    finally:
        if bar is not None:
            bar.close()

    stats.exhausted = stats.available < target
    return stats


def _slack(target: int) -> int:
    """Extra candidate IDs to pull metadata for, to absorb binary/missing objects.

    Observed loss rates are low single-digit percent; 20% plus a floor of 25 keeps
    the metadata pass single-shot without materially enlarging it.
    """
    return max(25, int(target * 0.2))


def format_summary(all_stats: Sequence[FetchStats]) -> str:
    """Render the per-collection summary table printed at the end of a run."""
    headers = (
        "collection",
        "requested",
        "fetched",
        "cached",
        "binary",
        "empty",
        "http_fail",
        "total",
        "chars",
    )
    rows = [
        (
            s.label,
            f"{s.requested:,}",
            f"{s.fetched:,}",
            f"{s.already_cached:,}",
            f"{s.skipped_binary:,}",
            f"{s.skipped_empty:,}",
            f"{s.failed_http:,}",
            f"{s.available:,}",
            f"{s.n_chars:,}",
        )
        for s in all_stats
    ]
    totals = (
        "TOTAL",
        f"{sum(s.requested for s in all_stats):,}",
        f"{sum(s.fetched for s in all_stats):,}",
        f"{sum(s.already_cached for s in all_stats):,}",
        f"{sum(s.skipped_binary for s in all_stats):,}",
        f"{sum(s.skipped_empty for s in all_stats):,}",
        f"{sum(s.failed_http for s in all_stats):,}",
        f"{sum(s.available for s in all_stats):,}",
        f"{sum(s.n_chars for s in all_stats):,}",
    )

    table = [headers, *rows, totals]
    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]

    def line(row: Sequence[str]) -> str:
        cells = [row[0].ljust(widths[0])]
        cells += [row[i].rjust(widths[i]) for i in range(1, len(headers))]
        return "  ".join(cells)

    rule = "-" * (sum(widths) + 2 * (len(widths) - 1))
    return "\n".join([line(headers), rule, *(line(r) for r in rows), rule, line(totals)])
