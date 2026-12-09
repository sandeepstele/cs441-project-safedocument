"""Paragraph segmentation and schema-conformant record construction.

The unit of prediction in SafeDocument is the paragraph, so where a paragraph
begins and ends is a modelling decision, not a formatting detail. Three things
have to be right:

**Boundaries.** Email text keeps its blank lines; Word-derived memo text comes
hard-wrapped at 75-80 characters with single newlines inside a paragraph, so
splitting on newlines shreds it. :func:`segment` therefore repairs the wrapping
first (:func:`clean.rejoin_hard_wrapped`) and only then splits on blank lines.

**Fragments.** Table debris, bare page numbers, a lone name on a line: these
are not paragraphs and carry no labellable content. They are dropped by a
minimum word count, which is a parameter because the right threshold differs
between dense memo prose and short chat-style mail.

**Grouping.** ``group_id`` is the single key that must not straddle a
train/test split. Drafts, forwards and attachments repeat the same wording
across documents in this corpus, so a paragraph-level random split would put
near-copies of the same text on both sides and inflate every metric. The
default group is the document; callers whose leakage unit is the company (all
of one company's documents must land on one side, as for the EDGAR slice and
the per-company exhibit sets) pass ``group_by="company"``.
:func:`near_duplicate_hash` exists for the same reason: it collides for
trivially different copies so repeats can be dropped before splitting.

This module never sets ``label``. Labelling lives in ``safedoc.labeling``.

Inputs, outputs, callers
------------------------
Takes raw document text in memory. Called by
``scripts/30_build_paragraphs.py`` (which writes
``data/processed/paragraphs_exhibits.parquet`` and
``data/processed/paragraphs_ucsf.parquet``), by ``safedoc.data.edgar``
(``data/processed/edgar_*.parquet``) and by ``safedoc.app.demo`` on pasted
text. Reads and writes no files itself.

Why the paragraph count this module produces is the project's load-bearing
number: the labelling budget, the width of every reported interval and the
decision to carve validation out of the exhibits rather than transfer a
threshold from UCSF all follow from it (decision U-2 in ``docs/DECISIONS.md``;
extraction yielded 3,543 exhibit paragraphs across 323 documents, and the
UCSF build 648).

Privacy
-------
The paragraphs built here are real internal correspondence and carry real
employees' names, email addresses and phone numbers in ``text`` and, in full,
in ``text_raw``. Both columns stay off public repositories and out of
hosted-API prompts; what is published is ``para_id``, ``doc_id``,
``para_idx``, labels and the download scripts -- never bulk text. Note that
``text_raw`` is the *pre-cleaning* wording, so it is the most sensitive column
in the corpus, and it exists only for the audit and the marker ablation.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

from safedoc import schema
from safedoc.schema import Paragraph
from safedoc.text.clean import (
    CleanResult,
    Removal,
    clean_block,
    looks_like_email,
    looks_like_garbage,
    rejoin_hard_wrapped,
    strip_email_structure,
)

__all__ = [
    "MIN_PARAGRAPH_WORDS",
    "drop_near_duplicates",
    "merge_orphans",
    "near_duplicate_hash",
    "segment",
    "split_blocks",
    "to_paragraphs",
]

#: Default minimum words for a block to count as a paragraph. Eight is low
#: enough to keep a terse but real sentence ("Q3 revenue will miss by $40M.")
#: and high enough to drop headings, table cells and signature remnants.
#
# why: eight, and not the 40 that appears in the corpus estimates. The
# triage census counted "usable >=40-word paragraphs" as a proxy for
# *classifier input worth labelling*, and that proxy is what the 2,455 / 1,108
# yield figures in docs/reports/triage_dec09.md are measured on. This constant
# is a different thing: the boundary below which a block is not a paragraph at
# all. Keeping it at 8 means the corpus holds the short-but-real paragraphs and
# the labelling budget decides what to spend attention on, rather than the
# segmenter silently deciding for it. `scripts/30_build_paragraphs.py` exposes
# it as `--min-words` (default 8), so do not read a paragraph count without
# checking which threshold produced it.
# why: the threshold is in WORDS rather than characters because the failure
# cases are structural, not short -- a table row or an all-caps heading can be
# long in characters and still not be prose.
MIN_PARAGRAPH_WORDS = 8

# why: the paragraph boundary is the BLANK LINE, and nothing else. The
# alternatives were available and are worse for this corpus:
#   * sentence boundaries -- too fine. The unit of annotation has to be big
#     enough for a human to judge confidentiality from, and "Thoughts?" is
#     not; it would also multiply the labelling budget by the sentence count.
#   * every newline -- shreds the McKinsey Word memos, which arrive
#     hard-wrapped at 75-80 characters with single newlines INSIDE a
#     paragraph. That is why `clean.rejoin_hard_wrapped` runs first.
#   * headings and bullets as boundaries -- tried implicitly and rejected:
#     they are treated as "do not merge" signals (_BULLET_START below) rather
#     than as cut points, because a bulleted list under one stem sentence is
#     one judgement, not five.
# The blank line survives in both of the corpus's email sources (McKinsey and
# Mallinckrodt `.ocr` text keeps it), which is the empirical reason it can
# carry this weight.
_BLANK_SPLIT = re.compile(r"\n\s*\n+")
#: Sentence-final punctuation, optionally followed by a closing quote or
#: bracket. Used to decide whether the PREVIOUS line finished a thought; a
#: colon and a semicolon count, because a line ending in one is a stem whose
#: continuation is a list item rather than a wrapped clause.
_TERMINAL_PUNCT = re.compile(r"[.!?:;…][\"'”’)\]]?\s*$")
#: Openers that mean "this block starts a new structure, do not merge it
#: backwards". The exotic characters are not decoration: this corpus's
#: extracted text renders bullets as `-` and `¦` (McKinsey Word memos) or `§`
#: (Mallinckrodt mail) depending on the source application, so a bullet list
#: is only recognisable through the union of them.
#:
#: Known gap: Mallinckrodt text also renders some bullets as a bare `?`, which
#: is NOT in this class -- it cannot be, because a line genuinely beginning
#: with a question mark is indistinguishable from it. Such a line will be
#: judged on the lower-case test instead.
_BULLET_START = re.compile(
    r"^\s*(?:[-*•·¦§–—+>]|\(?\d{1,2}[.)]|[a-z][.)]|[ivxIVX]{1,4}[.)])\s+"
)
#: A block that opens lower-case (or with an opening quote or bracket) is a
#: continuation of the sentence above, not a new paragraph.
_CONTINUES_LOWER = re.compile(r"^\s*[a-z0-9(\"'“‘]")
# why: an orphan must be SHORT to be merged backwards. A long block that
# happens to start lower-case is far more likely to be a real paragraph whose
# first word is a brand name or a continuation of an argument than a stray
# line split off by a page break, and merging two real paragraphs creates a
# text that no annotator can give one label to.
# why: UNDOCUMENTED - 25 words specifically. No measurement is recorded; it
# sits between the 8-word paragraph floor and ordinary paragraph length.
_ORPHAN_MAX_WORDS = 25


# --- Block splitting ---------------------------------------------------------


def split_blocks(text: str, *, unwrap: bool | None = None) -> list[str]:
    """Split text into raw blocks on blank lines, repairing hard wraps first.

    No filtering and no merging: this is the low-level step that
    :func:`segment` and :func:`to_paragraphs` share, so that both see exactly
    the same boundaries.

    Args:
        text: Document text.
        unwrap: Passed to :func:`clean.rejoin_hard_wrapped`; ``None``
            auto-detects.
    """
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = rejoin_hard_wrapped(text, force=unwrap)
    blocks = []
    for raw in _BLANK_SPLIT.split(text):
        block = "\n".join(line.strip() for line in raw.split("\n"))
        if block.strip():
            blocks.append(block.strip())
    return blocks


def _merge_groups(blocks: list[str], *, max_orphan_words: int = _ORPHAN_MAX_WORDS) -> list[list[int]]:
    """Group block indices that belong to one paragraph.

    A block is an orphan continuation of the one before it when the previous
    block does not end a sentence, this block does not start a new structure
    (bullet, numbered item, capitalised opener), and it is short enough to be a
    stray line rather than a paragraph in its own right. Such orphans come from
    page breaks, a stamp line landing mid-sentence, or an extraction that
    inserted a spurious blank line.

    Returns:
        A list of index groups, each to be joined into one paragraph.
    """
    groups: list[list[int]] = []
    for i, block in enumerate(blocks):
        if not groups:
            groups.append([i])
            continue
        prev = blocks[groups[-1][-1]]
        is_orphan = (
            not _TERMINAL_PUNCT.search(prev)
            and not _BULLET_START.match(block)
            and bool(_CONTINUES_LOWER.match(block))
            and len(block.split()) <= max_orphan_words
        )
        if is_orphan:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def merge_orphans(blocks: list[str], *, max_orphan_words: int = _ORPHAN_MAX_WORDS) -> list[str]:
    """Join orphan continuation blocks back onto the paragraph they belong to."""
    return [
        " ".join(" ".join(blocks[i].split()) for i in group)
        for group in _merge_groups(blocks, max_orphan_words=max_orphan_words)
    ]


def segment(
    text: str,
    *,
    min_words: int = MIN_PARAGRAPH_WORDS,
    merge: bool = True,
    unwrap: bool | None = None,
    drop_garbage: bool = False,
) -> list[str]:
    """Split already-cleaned text into paragraphs.

    Args:
        text: Cleaned text, normally ``clean(...).text``.
        min_words: Blocks with fewer words are dropped as fragments.
        merge: Join orphan continuation lines onto the previous paragraph.
        unwrap: Force or suppress hard-wrap repair; ``None`` auto-detects.
        drop_garbage: Also drop paragraphs that :func:`clean.looks_like_garbage`
            condemns. Off by default so that callers who want the raw
            segmentation get it; :func:`to_paragraphs` turns it on.

    Returns:
        Paragraph strings with internal whitespace collapsed.
    """
    blocks = split_blocks(text, unwrap=unwrap)
    if merge:
        blocks = merge_orphans(blocks)
    else:
        blocks = [" ".join(b.split()) for b in blocks]
    out = [b for b in blocks if len(b.split()) >= min_words]
    if drop_garbage:
        out = [b for b in out if not looks_like_garbage(b)]
    return out


# --- Near-duplicate detection ------------------------------------------------

_PUNCT_OR_SYMBOL = {"P", "S"}


def near_duplicate_hash(text: str) -> str:
    """Normalised hash for collapsing repeated paragraphs.

    Drafts, forwarded copies and attached versions genuinely repeat the same
    wording across documents here. Those repeats must be found *before*
    splitting, or the same sentences end up in train and test. Normalisation
    is deliberately aggressive about formatting and conservative about
    content: case, punctuation, accents and whitespace are discarded, while
    digits are kept, because "revenue of $4.5M" and "revenue of $5.5M" are
    different facts and must not collide.

    Args:
        text: A paragraph.

    Returns:
        A 16-character hex digest. Empty or punctuation-only text hashes
        consistently to the digest of the empty string.
    """
    # why: digits are KEPT while case, punctuation, accents and whitespace are
    # discarded. The asymmetry is the whole design: normalisation has to be
    # aggressive enough that a forwarded copy of a paragraph collides with the
    # original (mail clients re-wrap, re-quote and re-punctuate), and
    # conservative enough that "revenue of $4.5M" and "revenue of $5.5M" do
    # NOT collide -- those are different facts, and in this corpus the number
    # is often the confidential part. Dropping digits, as a generic text
    # fingerprint would, could silently delete the distinct positive.
    # why: NFKD then dropping combining marks, rather than a simple .lower(),
    # because the extracted text mixes accented forms and their decomposed
    # equivalents across sources, and two spellings of one name would
    # otherwise fail to collide.
    normalised = unicodedata.normalize("NFKD", text or "").lower()
    kept = [
        ch
        for ch in normalised
        if not unicodedata.combining(ch)
        and unicodedata.category(ch)[0] not in _PUNCT_OR_SYMBOL
    ]
    collapsed = " ".join("".join(kept).split())
    # why: sha1 truncated to 16 hex characters (64 bits). Not a security
    # choice -- this is a de-duplication key, never a checksum of record (the
    # manifests use sha256 of the raw text for that). 64 bits is ample against
    # accidental collision at this corpus's scale (thousands of paragraphs),
    # and the short digest is readable in a metadata column and in a diff.
    return hashlib.sha1(collapsed.encode("utf-8")).hexdigest()[:16]


def drop_near_duplicates(paragraphs: list[Paragraph]) -> list[Paragraph]:
    """Keep the first paragraph for each :func:`near_duplicate_hash`.

    Order is preserved and ``para_idx``/``para_id`` are left untouched: they
    record the position in the source document, which stays true after
    de-duplication and keeps every row traceable back to its origin.
    """
    seen: set[str] = set()
    out: list[Paragraph] = []
    for p in paragraphs:
        key = near_duplicate_hash(p.text)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


# --- Paragraph construction --------------------------------------------------


def to_paragraphs(
    text: str,
    *,
    doc_id: str,
    source: str,
    slice: str,
    company_id: str,
    doc_type: str,
    group_id: str | None = None,
    group_by: str = "doc",
    min_words: int = MIN_PARAGRAPH_WORDS,
    is_email: bool | None = None,
    unwrap: bool | None = None,
    drop_garbage: bool = True,
    meta: dict[str, Any] | None = None,
) -> list[Paragraph]:
    """Turn one document into schema-conformant :class:`Paragraph` records.

    Takes *raw* extracted text and cleans it here, rather than accepting
    pre-cleaned text, for two reasons: ``text_raw`` must hold the pre-cleaning
    wording for the audit and the marker ablation, and
    ``had_production_stamp`` can only be set by the code that did the
    stripping.

    Pipeline:

    1. Document-level email surgery (header block, reply-chain truncation,
       disclaimer, signature). Only this step is document-level, because
       reply-chain truncation needs to see the whole document.
    2. Hard-wrap repair and blank-line block splitting.
    3. :func:`clean.clean_block` per block, giving each block its own removal
       record and therefore its own ``had_production_stamp``.
    4. Orphan merging over the cleaned blocks. Doing it here, after cleaning,
       is what heals a sentence that a page stamp split in two.
    5. Fragment and garbage filtering, then contiguous ``para_idx``.

    Flags survive the filtering. A block that was nothing but a stamp cleans to
    the empty string, and an author-typed marker line ("CONFIDENTIAL -- do not
    forward") is too short to be a paragraph, so neither can carry its own
    flag. Both are carried forward to the next surviving paragraph (or back to
    the last one, at end of document), so a stripped stamp is never lost from
    the audit and the marker ablation never loses a marked message.

    Args:
        text: Raw document text.
        doc_id: Unique document identifier; also the default group.
        source: One of ``config.SOURCES``.
        slice: One of ``config.SLICES``.
        company_id: Issuer, custodian or fictional company.
        doc_type: ``email``, ``memo``, ``deck``, ``10-K item``, ...
        group_id: Explicit group key. Overrides ``group_by`` when given.
        group_by: ``"doc"`` (default) or ``"company"``. Use ``"company"``
            where the leakage unit is the company rather than the document.
        min_words: Minimum words for a block to count as a paragraph.
        is_email: Force or suppress email surgery; ``None`` auto-detects.
        unwrap: Force or suppress hard-wrap repair; ``None`` auto-detects.
        drop_garbage: Drop paragraphs condemned by
            :func:`clean.looks_like_garbage`.
        meta: Extra source-specific metadata, merged into each paragraph's
            ``meta`` alongside the per-paragraph cleaning audit.

    Returns:
        Paragraphs with ``label`` left ``None``: this module does not label.

    Raises:
        ValueError: If ``group_by`` is not ``"doc"`` or ``"company"``, or if
            the resolved group key is empty -- a null ``group_id`` would defeat
            the group-aware split, so it fails loudly here.
    """
    if group_id is None:
        if group_by == "doc":
            group_id = doc_id
        elif group_by == "company":
            group_id = company_id
        else:
            raise ValueError(f"group_by must be 'doc' or 'company', got {group_by!r}")
    # why: this fails loudly instead of defaulting, because `group_id` is the
    # anti-leakage key and a null one defeats the group-aware split silently.
    # Litigation productions contain many near-duplicate copies of the same
    # thread, so a paragraph whose group is missing could put a near-copy of
    # a test paragraph into training and inflate every reported number with
    # nothing to show that it happened. Decision F-3: `group_id` may never be
    # null, and `schema.validate()` enforces it again at every stage boundary.
    if not group_id:
        raise ValueError(
            "group_id resolved to an empty value; group-aware splits depend on it"
        )

    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n")

    # 1. Document-level email surgery.
    body = raw
    structural: list[str] = []
    if is_email is True or (is_email is None and looks_like_email(body)):
        body, removals = strip_email_structure(body)
        structural = [r.rule for r in removals]

    # why: the order here -- document-level surgery, then split, then clean
    # each block -- is not interchangeable with cleaning the whole document
    # and splitting afterwards, which is what `clean.clean` does. Cleaning per
    # block is what lets each paragraph carry its OWN
    # `had_production_stamp`/`has_author_marker` instead of inheriting a
    # document-wide flag, and those per-paragraph flags are what the marker
    # ablation and the leakage audit are computed from. Only the email surgery
    # stays document-level, because reply-chain truncation has to see the
    # whole document to tell a quoted reply from the document's own header.
    # 2-3. Split, then clean each block so flags stay per-paragraph.
    blocks = split_blocks(body, unwrap=unwrap)
    cleaned: list[CleanResult] = [clean_block(b) for b in blocks]

    # 4. Merge orphan continuations over the surviving cleaned text, dropping
    #    stamp-only blocks but carrying their flag forward.
    surviving: list[CleanResult] = []
    pending_stamp = False
    for result in cleaned:
        if not result.text.strip():
            pending_stamp = pending_stamp or result.had_production_stamp
            continue
        if pending_stamp:
            result.removals.append(
                # Attribute the orphaned page stamp to the paragraph it sat
                # against, so the audit trail stays complete.
                _carried_stamp()
            )
            pending_stamp = False
        surviving.append(result)
    if pending_stamp and surviving:
        surviving[-1].removals.append(_carried_stamp())

    groups = _merge_groups([r.text for r in surviving])

    merged: list[CleanResult] = []
    for group in groups:
        head = surviving[group[0]]
        if len(group) == 1:
            head.text = " ".join(head.text.split())
            merged.append(head)
            continue
        merged.append(
            CleanResult(
                text=" ".join(" ".join(surviving[i].text.split()) for i in group),
                text_raw="\n\n".join(surviving[i].text_raw for i in group),
                removals=[r for i in group for r in surviving[i].removals],
            )
        )

    # 5. Drop fragments and garbage, carrying the flags of anything dropped
    #    onto the next surviving paragraph.
    #
    # why: the flag-carrying in the loop below exists because of a specific
    #    observed line. An author-typed marker is often a line of its own --
    #    the Mallinckrodt sample's "CONFIDENTIAL -- do not forward" is five
    #    words -- so the minimum word count would drop it and the signal with
    #    it, and the marker ablation would silently lose exactly the cases it
    #    exists to measure. The line is
    #    not itself a labellable paragraph (it carries no business content), so
    #    it is still dropped from the text, but `has_author_marker` moves to
    #    the paragraph it governs. Without this, the marker ablation would
    #    silently lose exactly the cases it exists to measure. Page stamps are
    #    carried the same way, for the same reason.
    kept: list[tuple[CleanResult, bool, bool]] = []
    pending_stamp = False
    pending_marker = False
    for result in merged:
        too_short = len(result.text.split()) < min_words
        is_garbage = drop_garbage and looks_like_garbage(result.text)
        if too_short or is_garbage:
            pending_stamp = pending_stamp or result.had_production_stamp
            pending_marker = pending_marker or result.has_author_marker
            continue
        kept.append(
            (
                result,
                result.had_production_stamp or pending_stamp,
                result.has_author_marker or pending_marker,
            )
        )
        pending_stamp = False
        pending_marker = False
    if kept and (pending_stamp or pending_marker):
        result, stamp, marker = kept[-1]
        kept[-1] = (result, stamp or pending_stamp, marker or pending_marker)

    # 6. Number contiguously.
    paragraphs: list[Paragraph] = []
    base_meta = dict(meta or {})
    for idx, (result, had_stamp, has_marker) in enumerate(kept):
        para_meta = dict(base_meta)
        para_meta["clean_rules"] = sorted({r.rule for r in result.removals})
        para_meta["near_dup_hash"] = near_duplicate_hash(result.text)
        # Labelling guideline rule 4: annotators label 0 and flag a paragraph
        # whose confidential detail sat behind a redaction box. They can only
        # judge that if the pipeline tells them a box was there.
        para_meta["redaction_affected"] = result.redaction_affected
        if structural:
            para_meta["doc_structural_rules"] = sorted(set(structural))
        paragraphs.append(
            Paragraph(
                para_id=schema.make_para_id(doc_id, idx),
                doc_id=doc_id,
                para_idx=idx,
                source=source,
                slice=slice,
                company_id=company_id,
                doc_type=doc_type,
                group_id=group_id,
                text=result.text,
                text_raw=result.text_raw,
                has_author_marker=has_marker,
                had_production_stamp=had_stamp,
                meta=para_meta,
            )
        )
    return paragraphs


def _carried_stamp() -> Removal:
    """A stamp removal re-attached to a neighbouring paragraph.

    Named distinctly (``stamp_line_adjacent``) so the audit can tell a page
    stamp that sat beside a paragraph from one found inside its own text.
    """
    return Removal.of("stamp_line_adjacent", "stamp_line", "(stand-alone stamp line)")
