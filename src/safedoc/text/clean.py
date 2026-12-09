"""Production-artifact removal: the one cleaner every data source must use.

Why this module exists
----------------------
Every internal document in this corpus reached the public through litigation,
and litigation leaves marks: Bates numbers, exhibit stickers, page-level
confidentiality stamps, redaction legends, archive provenance footers. Those
marks correlate *perfectly* with the "internal" class, because only internal
documents were produced in discovery. A model trained on un-stripped text
learns to detect litigation production rather than confidentiality, and the
evaluation stops measuring the thing the project claims to measure. A published
before/after on a comparable corpus put inline classification codes at 99.0%
accuracy and the same task without them at 86.26% -- the markers were doing
almost all the work.

So the contract of this module is narrow and strict:

    strip production artifacts, preserve author-typed content.

The distinction is load-bearing, not cosmetic:

* A page-level stamp (a line reading only ``CONFIDENTIAL``) is furniture
  applied by a producing party. It is stripped, and the paragraph it sat
  against records ``had_production_stamp=True``.
* A sentence the author typed (``CONFIDENTIAL -- do not forward``, "please
  keep this between us") is content. Real users' documents contain exactly
  this, so it survives cleaning and records ``has_author_marker=True``. That
  flag drives the reported marker ablation (main run keeps the words, ablation
  masks them via :func:`mask_author_markers`), because the phrase is weaker
  evidence than it looks: in an IBM study of internal documents that all
  contained such a cue, the cue alone gave only 57% precision.

**The rule, in one sentence:** a line is deleted as a stamp only when its
*entire* content is drawn from the closed stamp vocabulary in
:data:`STAMP_PHRASES` (so ``Microsoft Highly Confidential`` and ``CONFIDENTIAL``
go, and set ``had_production_stamp``), whereas any word the author added
outside that vocabulary keeps the whole line (so ``CONFIDENTIAL -- DO NOT
DISTRIBUTE`` stays, and sets ``has_author_marker`` instead).

That is deliberately the conservative direction. A missed stamp shows up in the
leakage diagnostics as a top TF-IDF feature; a deleted sentence is silent
damage. The asymmetry matters most for a paragraph that merely *discusses*
confidentiality ("we should mark the deck confidential before the board sees
the revenue split") -- that is subject matter, is very likely a positive under
the six-category taxonomy, and stripping it would quietly delete the signal
the project exists to detect.

Every removal is recorded in a :class:`Removal`, so the stripping is auditable
after the fact and ``had_production_stamp`` can be populated per paragraph
rather than guessed.

Redactions are replaced by a stable :data:`REDACTION_PLACEHOLDER` rather than
deleted. Deleting the token leaves ungrammatical text ("We told about the
covenant headroom") and hides the fact that something was taken out, which
annotators need under rule 4 of ``docs/labelling_guideline.md``: a paragraph
whose confidential detail sat behind the box is labelled 0 with
``meta.redaction_affected`` set, and that judgement is impossible if the hole
is invisible. :attr:`CleanResult.redaction_affected` reports it.

**Caveat for the modelling side:** the placeholder is itself perfectly
correlated with the internal class, because only produced documents contain
redactions. It is kept for the annotators, not for the models. Feature
extraction should drop it with :func:`strip_redaction_placeholders`, and the
leakage check should confirm it is not among the baseline's top features.

All models in the project consume :attr:`Paragraph.text` produced through this
module. Identical cleaning for every model is what makes the model comparison
a comparison of models.

What this module is NOT: a PII scrubber
---------------------------------------
The text passing through here is real internal corporate correspondence and
it **contains real employees' names, work email addresses and phone numbers**.
Several rules here remove some of that incidentally -- the signature and
contact-line rules (:data:`_CONTACT_LINE`), the ``redaction_email`` rule, the
header cut -- but they do it to remove a *spurious cue*, not to protect
anybody, and they are not evaluated for recall on personal data. Masking that
is deliberate lives in ``safedoc.text.entities``, and it too is partial.

So the corpus constraints apply to everything downstream of this module: it
stays off public repositories, these paragraphs never go into a third-party or
hosted API prompt, and what gets published is document IDs, paragraph offsets,
labels and the download scripts -- never bulk text.

Public entry points
-------------------
:func:`clean`                  document-level pipeline, returns :class:`CleanResult`
:func:`clean_block`            one paragraph-sized block (used by ``segment.to_paragraphs``)
:func:`detect_author_markers`  does the author-typed confidentiality language exist
:func:`mask_author_markers`    the ablation condition
:func:`looks_like_garbage`     drop unusable OCR pages
:func:`rejoin_hard_wrapped`    undo 75-80 character Word wrapping
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

__all__ = [
    "BATES_GENERAL_PATTERN",
    "BATES_SOURCE_PATTERNS",
    "CleanResult",
    "PRODUCTION_KINDS",
    "REDACTION_PLACEHOLDER",
    "REPLY_DELIMITERS",
    "Removal",
    "STAMP_PHRASES",
    "STRIP_RULES",
    "StripRule",
    "author_marker_spans",
    "bates_pattern",
    "clean",
    "clean_block",
    "detect_author_markers",
    "looks_hard_wrapped",
    "looks_like_email",
    "looks_like_garbage",
    "mask_author_markers",
    "rejoin_hard_wrapped",
    "strip_email_structure",
    "strip_redaction_placeholders",
]


# --- Removal records ---------------------------------------------------------

#: Kinds of removal that mean "a litigation/production artifact was present".
#: Structural email surgery (headers, reply chains, signatures) is *not* in
#: this set: cutting a quoted reply says nothing about whether the document was
#: stamped, and conflating the two would make ``had_production_stamp`` true for
#: every email in the corpus and therefore useless as a diagnostic.
PRODUCTION_KINDS: frozenset[str] = frozenset(
    {
        "bates",
        "page_id",
        "stamp_line",
        "redaction",
        "redaction_hole",
        "exhibit_sticker",
        "case_number",
        "page_number",
        "provenance",
        "placeholder",
    }
)

STRUCTURAL_KINDS: frozenset[str] = frozenset(
    {"email_header", "reply_chain", "signature", "disclaimer"}
)

#: What replaces a redaction. One stable token, so that the hole is visible to
#: annotators (labelling guideline rule 4) and uniform to anything downstream.
#
# why: a placeholder rather than deletion, and the reason is the annotators,
# not the models. Deleting the token leaves ungrammatical text ("We told about
# the covenant headroom") and hides that something was taken out, which is
# exactly the judgement rule 4 asks for: a paragraph whose confidential detail
# sat behind the box is labelled 0 and flagged, and that is impossible if the
# hole is invisible.
# why: the token is a LABEL LEAK for the models -- only produced documents
# contain redactions, so it is perfectly correlated with the internal class.
# Feature extraction must drop it with strip_redaction_placeholders(), and the
# leakage diagnostic must confirm it is absent from the baseline's top
# features. Keeping one stable spelling is what makes both possible.
REDACTION_PLACEHOLDER = "[REDACTED]"

_PLACEHOLDER_RE = re.compile(re.escape(REDACTION_PLACEHOLDER))

_MATCH_PREVIEW_CHARS = 160


@dataclass(frozen=True, slots=True)
class Removal:
    """One thing the cleaner took out, kept so the stripping can be audited.

    Attributes:
        rule: Name of the rule that fired, e.g. ``"bates_mckinsey"``.
        kind: Coarse category; membership in :data:`PRODUCTION_KINDS` is what
            decides ``had_production_stamp``.
        matched: The removed text, truncated for storage in a metadata column.
    """

    rule: str
    kind: str
    matched: str

    @classmethod
    def of(cls, rule: str, kind: str, matched: str) -> Removal:
        """Build a :class:`Removal`, normalising and truncating the evidence.

        Args:
            rule: Name of the rule that fired.
            kind: Coarse category; see :data:`PRODUCTION_KINDS`.
            matched: The removed text, as matched.

        Returns:
            A frozen record whose ``matched`` has its whitespace collapsed and
            is cut to :data:`_MATCH_PREVIEW_CHARS` with an ellipsis.
        """
        # why: the removed text is whitespace-collapsed and truncated because
        # it is written into a per-paragraph metadata column, not just logged.
        # A reply-chain removal can be the entire rest of a 12,000-character
        # email; storing it whole would put a second copy of the corpus in the
        # audit trail, and a multi-line value makes the manifests unreadable.
        # It is evidence that a rule fired, not a backup of what it removed --
        # `CleanResult.text_raw` is the backup.
        text = " ".join(matched.split())
        if len(text) > _MATCH_PREVIEW_CHARS:
            text = text[:_MATCH_PREVIEW_CHARS] + "..."
        return cls(rule=rule, kind=kind, matched=text)


@dataclass(slots=True)
class CleanResult:
    """Cleaned text plus the audit trail of what was taken out and why."""

    text: str
    text_raw: str
    removals: list[Removal] = field(default_factory=list)

    @property
    def had_production_stamp(self) -> bool:
        """True if any litigation/production artifact was stripped.

        Populates the schema column of the same name. Structural email surgery
        does not count -- see :data:`PRODUCTION_KINDS`.
        """
        return any(r.kind in PRODUCTION_KINDS for r in self.removals)

    @property
    def has_author_marker(self) -> bool:
        """True if author-typed confidentiality language survived cleaning.

        Evaluated on the *cleaned* text on purpose. Evaluating the raw text
        would count page stamps and the boilerplate privilege disclaimer at the
        foot of every corporate email, neither of which the author typed as
        part of the message.
        """
        return detect_author_markers(self.text)

    @property
    def redaction_affected(self) -> bool:
        """True if a redaction removed content from this text.

        Surfaces as ``meta.redaction_affected``. Rule 4 of the labelling
        guideline turns on it: where the redaction took the very detail that
        would have made the paragraph confidential, the paragraph is labelled 0
        and flagged rather than guessed at.

        Page legends ("REDACTED FOR PUBLIC FILING") do not count -- they
        announce a redaction policy, they are not a hole in a sentence.
        """
        return any(r.kind == "redaction_hole" for r in self.removals)

    @property
    def rules_fired(self) -> tuple[str, ...]:
        """Distinct rule names, in first-fired order. Handy for diagnostics."""
        seen: dict[str, None] = {}
        for r in self.removals:
            seen.setdefault(r.rule, None)
        return tuple(seen)

    def kind_counts(self) -> dict[str, int]:
        """Removal counts per kind, for the cleaning report table."""
        counts: dict[str, int] = {}
        for r in self.removals:
            counts[r.kind] = counts.get(r.kind, 0) + 1
        return counts


# --- Strip rules -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StripRule:
    """A single regex-based removal.

    Attributes:
        name: Stable identifier recorded in :class:`Removal`.
        kind: See :data:`PRODUCTION_KINDS`.
        pattern: Compiled regex. Every match is removed.
        replacement: What to put in its place. A space by default, so that
            deleting an inline artifact does not fuse the words either side of
            it ("Redacted" between two sentences must not create "oneword").
    """

    name: str
    kind: str
    pattern: re.Pattern[str]
    replacement: str = " "


# Bates numbers ---------------------------------------------------------------
#
# Bates numbering is the sequential stamp a producing party applies to every
# page. Prefixes are per-production, so new sources arrive regularly: add one
# line to BATES_SOURCE_PATTERNS and nothing else changes.
BATES_SOURCE_PATTERNS: dict[str, str] = {
    # UCSF McKinsey Documents: one Bates near the end of each email body.
    "mckinsey": r"MCK-MAAG-\d{7}",
    # U.S. v. Google exhibits; ranges appear as GOOG-DOJ-03515216/17.
    "google_doj": r"GOOG-DOJ-\d{8}(?:/\d{1,3})?",
    # JUUL page footers pair the Bates with the word CONFIDENTIAL.
    "juul": r"JLI\d{8}",
    # Mallinckrodt litigation documents.
    "mallinckrodt": r"MNK(?:-[A-Z]{2,})*-\d{6,}",
}

#: Catch-all for productions nobody has enumerated yet: two-or-more-letter
#: segments joined by hyphens, then at least six digits. This already covers
#: every entry in :data:`BATES_SOURCE_PATTERNS`; the named patterns exist so
#: that the audit trail says *which* production a stamp came from, and so a
#: narrower rule can be added for any source the general form misses.
# why: MEASURED LABEL LEAK, and the most expensive rule in this file to
# re-derive. The obvious pattern -- prefix then `\d{6,}` -- matches the clean
# form "GOOG-DOJ-13123050" and misses every OCR-broken one:
# "GOOG-DOJ-131 23050", "GOOG-DOJ-0203 93 88". That is how 27 Bates numbers
# survived cleaning, and the surviving stamp behaved as a near-perfect label:
# paragraphs still carrying one were 88.9% confidential against 15.3% for the
# rest. `\d[\d\s]{4,}\d` is deliberately permissive about spaces inside the
# digit run for exactly that reason.
BATES_GENERAL_PATTERN = r"[A-Z]{2,}(?:-[A-Z]{2,})*-\s?\d[\d\s]{4,}\d(?:/\d{1,3})?"
"""Bates numbers, tolerating OCR-inserted spaces inside the digit run.

The exhibit text layer splits long digit runs apparently at random:
`GOOG-DOJ-131 23050`, `GOOG-DOJ-0203 93 88`. A pattern requiring
\\d{6,} matches the clean form and misses every broken one, which is
how 27 Bates numbers survived cleaning. Measured against annotator
labels, paragraphs still carrying one were 88.9% confidential against
15.3% for the rest -- a pure production artefact acting as a near
perfect label, and exactly the shortcut this module exists to remove.
"""


def bates_pattern(extra: tuple[str, ...] = ()) -> re.Pattern[str]:
    """Compile the full Bates alternation, longest-specific first.

    Args:
        extra: Additional raw patterns for a production not yet in
            :data:`BATES_SOURCE_PATTERNS`.

    The surrounding lookarounds reject partial matches inside a longer
    alphanumeric token, which a plain ``\\b`` would allow after a hyphen.
    """
    alternatives = [*BATES_SOURCE_PATTERNS.values(), *extra, BATES_GENERAL_PATTERN]
    body = "|".join(f"(?:{a})" for a in alternatives)
    return re.compile(rf"(?<![A-Za-z0-9-])(?:{body})(?![A-Za-z0-9])")


# Page / exhibit identifiers --------------------------------------------------
#
# Court exhibit numbering. Ordered longest-prefix-first for readability; the
# leading boundary already stops "PX" from matching inside "UPX0072".
PAGE_ID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:"
    r"UPXD\d{3,4}"
    r"|UPX\d{4}"
    r"|PTX\d{4}"
    r"|PSX\d{4}"
    r"|PX\d{4}-\d{3}"
    r"|PX\d{4}"
    r"|RX\d{4}"
    r"|DX\d{4}"
    r"|JX\d{4}"
    r")"
    r"(?:\.\d{3,4})?"
    r"(?![A-Za-z0-9])"
)


# Stand-alone confidentiality stamps -----------------------------------------
#
# why: a CLOSED vocabulary, and the closure is the safety property. A line is
# a stamp only if the *whole* line is built from these phrases plus
# punctuation, so any word the author added defeats the match and the line
# survives. The asymmetry is deliberate: a missed stamp shows up in the
# leakage diagnostics as a top TF-IDF feature and can be fixed, while a
# deleted sentence is silent damage -- and the sentence most at risk is one
# that merely DISCUSSES confidentiality ("we should mark the deck confidential
# before the board sees the revenue split"), which is subject matter, is very
# likely a positive under the six-category taxonomy, and is exactly what the
# project exists to detect.
_STAMP_ENTITIES = (
    "MICROSOFT",
    "GOOGLE",
    "ACTIVISION",
    "ACTIVISION BLIZZARD",
    "MCKINSEY",
    "MCKINSEY & COMPANY",
    "MALLINCKRODT",
    "JUUL LABS",
    "PURDUE",
    "COMPANY",
)
"""Entity names seen prefixing a page stamp ("Microsoft Highly Confidential").

Enumerated rather than matched as "any capitalised words" on purpose: a
permissive prefix would swallow author-typed lines such as "Please Keep This
Confidential", which must survive. Add a client name here when a new source
brings one.
"""

_STAMP_CORE = (
    # confidentiality family
    r"(?:HIGHLY|STRICTLY|EXTREMELY|COMPANY|BUSINESS|TRADE\s+SECRET)?\s*"
    r"CONFIDENTIAL"
    r"(?:\s+(?:INFORMATION|MATERIAL|TREATMENT\s+REQUESTED|BUSINESS\s+INFORMATION))?",
    # protective-order family
    r"(?:SUBJECT\s+TO\s+)?PROTECTIVE\s+ORDER",
    r"SUBJECT\s+TO\s+(?:THE\s+)?PROTECTIVE\s+ORDER",
    # counsel-only family
    r"ATTORNEYS?['’]?\s+EYES\s+ONLY",
    r"OUTSIDE\s+COUNSEL\s+(?:EYES\s+)?ONLY",
    r"ATTORNEY\s+WORK\s+PRODUCT",
    r"ATTORNEY[\s-]CLIENT\s+PRIVILEGED?",
    # miscellaneous page furniture
    r"PRIVILEGED",
    r"PROPRIETARY(?:\s+AND\s+CONFIDENTIAL)?",
    r"TRADE\s+SECRET",
    r"RESTRICTED",
    r"(?:FOR\s+)?INTERNAL\s+USE\s+ONLY",
    r"INTERNAL\s+ONLY",
    r"DO\s+NOT\s+(?:COPY|REPRODUCE)",
    r"DRAFT",
    r"FILED\s+UNDER\s+SEAL",
    r"UNDER\s+SEAL",
)

STAMP_PHRASES: tuple[str, ...] = (
    *(e.replace(" ", r"\s+") + r"\s+" + _STAMP_CORE[0] for e in _STAMP_ENTITIES),
    *_STAMP_CORE,
)
"""The closed stamp vocabulary, as raw regex fragments."""

_STAMP_ALTERNATION = "|".join(f"(?:{p})" for p in STAMP_PHRASES)

#: A whole line made only of stamp phrases joined by punctuation, e.g.
#: ``** HIGHLY CONFIDENTIAL - ATTORNEYS' EYES ONLY **``.
_STAMP_ENTITY_ALTERNATION = "|".join(re.escape(e) for e in _STAMP_ENTITIES)

STAMP_LINE_PATTERN = re.compile(
    rf"^[\s\W_]*(?:{_STAMP_ALTERNATION})"
    rf"(?:[\s\W_]+(?:{_STAMP_ALTERNATION}))*"
    rf"[\s\W_]*$",
    re.IGNORECASE,
)

# why: MEASURED LABEL LEAK. Paragraphs still carrying a welded page banner
# were 80.0% confidential against 13.7% for the rest, which is why this rule
# exists at all rather than leaving the whole-line rule to do the work.
#: A page stamp that opens a line and is followed by other content.
#:
#: STAMP_LINE_PATTERN only matches a line that is ENTIRELY stamp text, which
#: is the safe default. But PDF extraction routinely welds a page header onto
#: the first line of body text, producing
#: "Google Confidential and Proprietary Search State of the Union ...".
#: Measured against annotator labels, paragraphs still carrying such a banner
#: were 80.0% confidential against 13.7% for the rest.
#:
#: The guard that keeps this from eating prose: the stamp must start the
#: line, be followed by whitespace, and the stamp text itself must be
#: title-case or upper-case. A sentence like "we should mark the deck
#: confidential before the board sees it" does not start with the phrase, so
#: it is untouched.
INLINE_STAMP_PREFIX = re.compile(
    # The entity prefix is REQUIRED, not optional, and that is the whole
    # safety argument. "Google Confidential and Proprietary <body text>" is a
    # branded page header the extractor welded onto a line. A bare
    # "CONFIDENTIAL -- do not forward" is something a person typed, it is a
    # signal real users' documents also contain, and deleting it would remove
    # the very thing we are trying to detect. Requiring the company name
    # separates the two without needing to reason about what follows.
    rf"^[\s\W_]*(?:{_STAMP_ENTITY_ALTERNATION})\s+"
    rf"(?:{_STAMP_ALTERNATION})"
    # Stamps chain across a conjunction: "Confidential and Proprietary",
    # "Highly Confidential - Attorneys' Eyes Only".
    rf"(?:[\s\-/|]+(?:AND\s+|&\s+)?(?:{_STAMP_ALTERNATION}))*"
    rf"(?=\s+\S)",
    re.MULTILINE | re.IGNORECASE,
)

# why: MEASURED LABEL LEAK. Paragraphs carrying this residue were 63.4%
# confidential against 13.1% for the rest -- the header is not confidential,
# but having one means the paragraph came from an exhibit email, and exhibit
# emails are where the positives are.
#: Email header fields welded into body text by the extractor.
#:
#: The header cut handles a header block at the top of a document. This
#: catches the residue left when exhibit furniture (page numbers, stickers)
#: pushes the block away from position 0, leaving
#: "1: Message From: Jeff Shardell [REDACTED] Sent: 6/4/2007 ...".
#: Paragraphs carrying it were 63.4% confidential against 13.1% for the rest.
INLINE_HEADER_RESIDUE = re.compile(
    # Allow leading page furniture such as "1:" or "p. 3" before the block.
    r"(?:^|\n)[\s\W_]*(?:\d{1,4}\s*[:.\)]\s*)?(?:Message\s+)?"
    r"From\s*:[^\n]{0,160}?"
    r"(?:\n[^\n]{0,160}?)??"
    r"(?:Sent|Date)\s*:[^\n]{0,120}"
    r"(?:\n?[^\n]{0,160}?(?:To|CC|BCC)\s*:[^\n]{0,160})*"
    r"(?:\n?[^\n]{0,160}?Subject\s*:[^\n]{0,160})?",
    re.IGNORECASE,
)



# Inline artifacts ------------------------------------------------------------

STRIP_RULES: tuple[StripRule, ...] = (
    # why: THE ORDER OF THIS TUPLE IS LOAD-BEARING, because the rules are
    # applied in sequence to the same string and several overlap. Most
    # specific first: the provenance footers below contain URLs, IDs and the
    # word "Source:", so a later rule (bates, case_number, redaction_token)
    # would eat a fragment out of the middle of one and leave the rest as
    # debris in the text. Reordering this tuple changes the corpus.
    # why: observed footers, which is what the first two patterns were written
    # against: "NC-JLI-Consent Judgment Source:
    # https://www.industrydocuments.ucsf.edu/docs/lnkc0303" at the foot of
    # every JUUL page, and the same archive URL as a bare "Source:" line
    # elsewhere in the library.
    # Archive and litigation-release provenance footers. Most specific first:
    # these contain URLs and IDs that later rules would only partly eat.
    StripRule(
        "provenance_juul_consent",
        "provenance",
        re.compile(r"NC-JLI-Consent\s+Judgment\s+Source:\s*\S+", re.IGNORECASE),
    ),
    StripRule(
        "provenance_idl_source",
        "provenance",
        re.compile(
            r"Source:\s*https?://\S*industrydocuments\.ucsf\.edu\S*",
            re.IGNORECASE,
        ),
    ),
    # "REDACTED FOR PUBLIC FILING" is a page legend, not a hole in a sentence,
    # so it is deleted rather than placeheld.
    StripRule(
        "redaction_public_filing",
        "redaction",
        re.compile(r"REDACTED\s+FOR\s+PUBLIC\s+FILING", re.IGNORECASE),
    ),
    # The remaining redaction rules mark a place where content was removed, so
    # they collapse to one stable placeholder. Each is written so that it
    # cannot match inside an already-substituted placeholder, which keeps
    # `clean` idempotent.
    StripRule(
        "redaction_ucsf_office",
        "redaction_hole",
        re.compile(r"UCSF\s+Redaction[^\n]*", re.IGNORECASE),
        REDACTION_PLACEHOLDER,
    ),
    StripRule(
        "redaction_bracketed",
        "redaction_hole",
        re.compile(r"[\[\(<]\s*REDACTED[^\]\)>\n]{0,40}[\]\)>]", re.IGNORECASE),
        REDACTION_PLACEHOLDER,
    ),
    # Before the bare-token rules, so a redacted address collapses whole
    # rather than leaving "[REDACTED]@google.com".
    StripRule(
        "redaction_email",
        "redaction_hole",
        re.compile(r"\bRedacted@\S+", re.IGNORECASE),
        REDACTION_PLACEHOLDER,
    ),
    # Exhibit stickers.
    StripRule(
        "exhibit_sticker_ex_no",
        "exhibit_sticker",
        re.compile(r"Ex\.?\s*No\.?\s*[A-Z]{1,5}[-\s]?\d{3,5}", re.IGNORECASE),
    ),
    StripRule(
        "exhibit_sticker_party",
        "exhibit_sticker",
        re.compile(
            r"(?:PLAINTIFF|DEFENDANT|GOVERNMENT|JOINT|TRIAL)(?:['’]S)?\s+EXHIBIT"
            r"(?:\s+(?:NO\.?\s*)?[A-Z0-9-]{1,10})?",
            re.IGNORECASE,
        ),
    ),
    StripRule("exhibit_sticker_word", "exhibit_sticker", re.compile(r"\bSTICKER\b")),
    StripRule(
        "document_placeholder",
        "placeholder",
        re.compile(r"Document\s+Placeholder(?:\s+Page)?", re.IGNORECASE),
    ),
    # Docket numbers printed in the sticker, e.g. 1:20-cv-03010-APM.
    StripRule(
        "case_number",
        "case_number",
        re.compile(
            r"(?<![\w-])\d{1,2}:\d{2}-cv-\d{3,6}(?:-[A-Z]{2,5})?(?![\w-])"
            r"|(?<![\w-])\d{2}-cv-\d{4,6}(?:-[A-Z]{2,5})?(?![\w-])",
            re.IGNORECASE,
        ),
    ),
    # Bates numbers and exhibit page identifiers.
    StripRule("bates", "bates", bates_pattern()),
    StripRule("page_id", "page_id", PAGE_ID_PATTERN),
    # Page-number furniture.
    StripRule(
        "page_number",
        "page_number",
        re.compile(r"\bPage\s+\d{1,4}\s+of\s+\d{1,4}\b", re.IGNORECASE),
    ),
    StripRule(
        "page_number_bare_line",
        "page_number",
        re.compile(r"^[\s\-–—\[\(]*(?:Page\s+)?\d{1,4}[\s\-–—\]\)]*$", re.MULTILINE | re.IGNORECASE),
    ),
    # why: these two rules are the one place in the file that is deliberately
    # CASE-SENSITIVE, and `re.IGNORECASE` must not be added to them. The
    # producing party's token is capitalised ("REDACTED", "Redacted" standing
    # in for an address, as in the Google exhibits' "Redacted@google.com"),
    # whereas an author discussing redaction types it in lower case ("the
    # redacted version was filed on Friday") -- and that sentence is content,
    # possibly confidential content. The known false positive is a
    # sentence-initial "Redacted documents were produced.", accepted as rarer
    # than the artifact.
    # why: the `(?<!\[)` / `(?!\])` lookarounds exist so these rules cannot
    # fire again inside a "[REDACTED]" that an earlier rule already wrote.
    # Without them `clean` is not idempotent and a second pass nests
    # placeholders.
    StripRule(
        "redaction_token",
        "redaction_hole",
        re.compile(r"(?<!\[)\bREDACTED\b(?!\])"),
        REDACTION_PLACEHOLDER,
    ),
    StripRule(
        "redaction_token_title",
        "redaction_hole",
        re.compile(r"(?<!\[)\bRedacted\b(?!\])"),
        REDACTION_PLACEHOLDER,
    ),
    # why: four-or-more dots is dot-leader debris left where a redaction box
    # used to be -- observed in the McKinsey `.ocr` text, where redactions
    # arrive as a bare "Redacted" token trailed by a run of dots, sometimes
    # fused into the sentence. It is formatting, not content, so it is deleted
    # rather than becoming a second placeholder beside the one the redaction
    # rule already wrote. Four, not three, so an ellipsis ("...") survives:
    # authors type those.
    StripRule("dot_leader", "redaction", re.compile(r"\.{4,}")),
)


# --- Email structure ---------------------------------------------------------

_HEADER_FIELD = re.compile(
    r"^\s*(?:From|To|Sent|Subject|Cc|CC|Bcc|BCC|Date|Reply-To|Attachments?|"
    r"Importance|Sensitivity|Received|Message)\s*:",
    re.IGNORECASE,
)
_MESSAGE_SENTINEL = re.compile(r"^\s*Message\s*$", re.IGNORECASE)

# why: every pattern below was written against a delimiter form observed in a
# sampled document, and the collection each came from is the part the regex
# cannot say:
#   "-----Original Message-----" and "Begin forwarded message:"  Mallinckrodt
#   "On Thu, Sep 21, 2017 at 3:38 PM, ... wrote:"                JUUL, Google
#   "Jane Doe/McKinsey---05/02/2014 10:37:45 AM---From: ..."     McKinsey (Lotus Notes)
#   "----- Original Message -----" (with spaces)                 Google exhibits
# The Lotus Notes banners are the reason this is a hand-written list rather
# than a call to `talon`: talon handles the "On ... wrote:" and "Original
# Message" forms, and the Notes forms need a custom rule.
#: Reply-chain delimiters, each named so a test can assert on the form it
#: covers. Truncating at the earliest one is what keeps each paragraph labelled
#: exactly once: a forwarded thread otherwise contributes the same text to the
#: corpus several times, inflating agreement and leaking across splits.
REPLY_DELIMITERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "original_message_rule",
        re.compile(r"^[ \t>]*-{2,}\s*Original\s+Message\s*-{2,}", re.IGNORECASE | re.MULTILINE),
    ),
    (
        "forwarded_message_rule",
        re.compile(
            r"^[ \t>]*-{2,}\s*Forwarded\s+(?:message|by)\b[^\n]*",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "begin_forwarded_message",
        re.compile(r"^[ \t>]*Begin\s+forwarded\s+message\s*:", re.IGNORECASE | re.MULTILINE),
    ),
    # "On Thu, Sep 21, 2017 at 3:38 PM, Jane Doe <jane@x.com> wrote:" --
    # optionally wrapped over a second line, as mail clients often do.
    (
        "on_wrote",
        re.compile(
            r"^[ \t>]*On\b[^\n]{0,200}(?:\n[ \t>]*[^\n]{0,200})?\bwrote\s*:[ \t]*$",
            re.MULTILINE,
        ),
    ),
    # Lotus Notes banner, the McKinsey mail form:
    #   Jane Doe/McKinsey---05/02/2014 10:37:45 AM---From: ...
    (
        "lotus_notes_banner",
        re.compile(
            r"^[^\n]{0,160}?-{2,}\s*\d{1,2}/\d{1,2}/\d{2,4}\s+"
            r"\d{1,2}:\d{2}(?::\d{2})?\s*[AP]\.?M\.?\s*-{2,}",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    # Lotus Notes also emits a bare "Sender/Org" + date banner without the
    # trailing rule, followed by a Notes-style To:/Subject: block.
    (
        "notes_sender_banner",
        re.compile(
            r"^[ \t]*\"?[A-Z][^\n\"]{0,60}\"?\s*(?:<[^>\n]+>)?\s*\n"
            r"[ \t]*\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?\s*[AP]\.?M\.?[ \t]*\n",
            re.MULTILINE,
        ),
    ),
    # A From:/Sent: header block appearing mid-body is a quoted message: the
    # document's own header block was already cut before this runs.
    (
        "quoted_header_block",
        re.compile(
            r"^[ \t>]*From\s*:[ \t]*\S[^\n]*\n(?:[^\n]*\n){0,4}?[ \t>]*(?:Sent|Date|To|Subject)\s*:",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    # Outlook's horizontal rule above a quoted reply.
    (
        "outlook_separator",
        re.compile(r"^[ \t]*_{10,}[ \t]*$", re.MULTILINE),
    ),
)

_SIGNATURE_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sig_rfc_delimiter", re.compile(r"^-- ?$", re.MULTILINE)),
    (
        "sig_mobile_footer",
        re.compile(
            r"^[ \t]*(?:Sent|Get)\s+(?:from|using|via)\s+(?:my\s+)?"
            r"(?:iPhone|iPad|iPod|Android|BlackBerry|Blackberry|Windows\s+\w+|Outlook|Samsung)\b[^\n]*",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
)

_SIGNOFF_LINE = re.compile(
    r"^[ \t]*(?:Thanks|Thank\s+you|Thanks\s+(?:again|so\s+much)|Many\s+thanks|"
    r"Best|Best\s+regards|Kind\s+regards|Warm\s+regards|Regards|Sincerely|"
    r"Cheers|Best\s+wishes|Yours|All\s+the\s+best|Talk\s+soon)"
    r"[ \t]*[,.!]?[ \t]*$",
    re.IGNORECASE,
)

#: Openers of the corporate privilege/confidentiality disclaimer. These repeat
#: thousands of times across a mail corpus; left in, they are both a strong
#: spurious cue and a near-duplicate flood. The disclaimer always runs to the
#: end of the message, so matching the opener is enough.
_DISCLAIMER_OPENERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "disclaimer_this_message",
        re.compile(
            r"^[ \t>]*(?:This|The)\s+(?:e-?mail|email|message|communication|transmission|"
            r"information\s+(?:contained\s+)?in\s+this)\b[^\n]{0,300}?"
            r"\b(?:confidential|privileged|proprietary|intended\s+(?:only|solely|recipient))",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "disclaimer_notice_heading",
        re.compile(
            r"^[ \t>]*(?:CONFIDENTIALITY|PRIVACY|LEGAL)\s+(?:NOTICE|NOTE|STATEMENT|DISCLAIMER)\b",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "disclaimer_not_intended_recipient",
        re.compile(
            r"^[ \t>]*If\s+you\s+(?:are\s+not\s+the\s+intended|have\s+received\s+this)\b",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "disclaimer_any_attachments",
        re.compile(
            r"^[ \t>]*This\s+(?:e-?mail|email|message)\s+and\s+any\s+"
            r"(?:files|attachments|documents)\b",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
)

_CONTACT_LINE = re.compile(
    r"^[ \t]*(?:"
    r"(?:\+?\d[\d\s().-]{7,}\d)"                       # phone number
    r"|(?:[\w.+-]+@[\w-]+\.[\w.]+)"                    # bare email address
    r"|(?:(?:https?://|www\.)\S+)"                     # bare URL
    r"|(?:(?:Tel|Phone|Mobile|Cell|Fax|Direct|Office|Email|E-?mail|Web)\b[ \t]*[:.]?[^\n]*)"
    r"|(?:[A-Z][\w.'-]*(?:[ \t]+[A-Z][\w.'-]*){0,4})"  # a bare name line
    r"|(?:[^\n]{0,60}\|[^\n]{0,60})"                   # "Title | Company"
    r")[ \t]*$"
)


def looks_like_email(text: str) -> bool:
    """Heuristic: does this document open with a mail header block?

    Used to gate the email surgery so that a Word memo containing the word
    "From:" in its body is not decapitated.
    """
    # why: only the first 20 lines are inspected. A header block is at the top
    # by definition, and scanning further would misfire on the quoted headers
    # inside a reply chain and on exhibit text where a "To:" line appears in
    # the body -- both of which would then trigger the email surgery on a
    # document that is not mail, and `_cut_email_headers` deletes everything
    # above its last header field. 20 lines allows for exhibit furniture
    # (sticker, Bates, case caption) sitting above a genuine header block.
    for line in (text or "").splitlines()[:20]:
        if not line.strip():
            continue
        if _MESSAGE_SENTINEL.match(line) or _HEADER_FIELD.match(line):
            return True
    return False


def _cut_email_headers(text: str) -> tuple[str, list[Removal]]:
    """Drop the leading header block, up to the blank line that ends it.

    Header values wrap onto indented continuation lines (long recipient
    lists), so the block ends at the first blank line *after* the last field,
    not at the first blank line.
    """
    lines = text.splitlines()
    i = 0
    last_field = -1
    # Skip a leading "Message" sentinel and any blank lines.
    while i < len(lines) and (not lines[i].strip() or _MESSAGE_SENTINEL.match(lines[i])):
        if _MESSAGE_SENTINEL.match(lines[i]):
            last_field = i
        i += 1
    saw_field = False
    while i < len(lines):
        line = lines[i]
        if _HEADER_FIELD.match(line):
            saw_field = True
            last_field = i
            i += 1
            continue
        if saw_field and line.strip() and (line[:1].isspace() or line.lstrip().startswith(("<", ">"))):
            # Continuation of the previous header field.
            last_field = i
            i += 1
            continue
        break
    if last_field < 0:
        return text, []
    cut = lines[: last_field + 1]
    rest = lines[last_field + 1 :]
    while rest and not rest[0].strip():
        rest.pop(0)
    return "\n".join(rest), [Removal.of("email_header_block", "email_header", "\n".join(cut))]


# why: MEASURED SILENT DATA LOSS -- the worst failure this file has had, and
# the reason this constant is not just a tidy guard. Before it existed, 220 of
# 350 exhibit documents cleaned to ZERO characters, including 12,911-character
# emails full of exactly the content the project detects. Nothing raised; the
# paragraphs simply never existed to be counted. See the note below for the
# mechanism.
#: A reply delimiter must leave at least this many words of body text before
#: it to be believed.
#:
#: The rule this guards is subtle and the bug it prevents was severe. A
#: `From:/Sent:` block in the middle of a message is a quoted reply, but the
#: SAME pattern matches the document's OWN header. That was harmless while
#: the own-header cut always ran first, which is true of mail exported from a
#: mail client. It is false for court exhibits, whose text begins with
#: exhibit stickers, Bates numbers and case captions, so the own-header rule
#: does not fire at position 0 and the quoted-header rule then truncates the
#: entire document at its own header.
#:
#: Measured on the exhibit corpus before this guard: 220 of 350 documents
#: cleaned to zero characters, silently, including 12,911-character emails
#: full of exactly the content this project exists to detect. Nothing raised
#: an error, and the paragraphs simply never existed to be counted.
MIN_BODY_WORDS_BEFORE_REPLY = 10


def _truncate_at_reply(text: str) -> tuple[str, list[Removal]]:
    """Cut everything from the first *credible* reply/forward delimiter onwards.

    Credible means it leaves real body text before it. A delimiter that would
    truncate at or near the start of the document is the document's own
    header, not a quoted reply, and cutting there destroys the whole document.

    If no delimiter leaves a real body, nothing is truncated: the quoted
    thread is kept and near-duplicate deduplication removes the repetition
    later. Keeping text that may be duplicated is strictly recoverable;
    deleting a document is not.
    """
    matches: list[tuple[int, str]] = []
    for name, pattern in REPLY_DELIMITERS:
        for m in pattern.finditer(text):
            matches.append((m.start(), name))
    if not matches:
        return text, []

    for index, name in sorted(matches):
        if len(text[:index].split()) >= MIN_BODY_WORDS_BEFORE_REPLY:
            return (
                text[:index].rstrip(),
                [Removal.of(name, "reply_chain", text[index : index + 200])],
            )

    # Every delimiter sits in the document's own header region. Truncating at
    # any of them would empty the document, so keep it whole.
    return text, []


def _strip_disclaimers(text: str) -> tuple[str, list[Removal]]:
    """Cut the legal disclaimer, which always runs to the end of the message."""
    best: tuple[int, str] | None = None
    for name, pattern in _DISCLAIMER_OPENERS:
        m = pattern.search(text)
        if m is not None and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    if best is None:
        return text, []
    index, name = best
    return text[:index].rstrip(), [Removal.of(name, "disclaimer", text[index : index + 200])]


def _strip_signature(text: str) -> tuple[str, list[Removal]]:
    """Remove the signature block.

    Three cues, in decreasing confidence: an explicit marker ("-- ", "Sent
    from my iPhone"); a sign-off line ("Regards,") followed only by short
    contact-ish lines; and a trailing run of contact-ish lines. The last two
    require every following line to be short, which is what stops a real
    closing paragraph from being eaten.
    """
    removals: list[Removal] = []
    for name, pattern in _SIGNATURE_MARKERS:
        m = pattern.search(text)
        if m is not None:
            removals.append(Removal.of(name, "signature", text[m.start() : m.start() + 200]))
            text = text[: m.start()].rstrip()

    lines = text.splitlines()

    def _is_short(line: str) -> bool:
        """True if a line is short enough to be signature furniture.

        Six words or fewer. Name, title, company, phone, a department -- the
        lines a signature block is made of. Applied to the lines *after* a
        candidate boundary, and requiring *all* of them to be short is the
        guard that keeps real content out of the signature: a "Regards,"
        followed by one more substantive paragraph fails the test, so nothing
        is cut.
        """
        return len(line.split()) <= 6

    # Sign-off followed only by short lines. Page furniture caught up in the
    # block is left behind rather than deleted here, so that the Bates number
    # printed under a signature is attributed to the `bates` rule and counts
    # towards `had_production_stamp` instead of being filed as a signature.
    for i in range(len(lines) - 1, -1, -1):
        if not _SIGNOFF_LINE.match(lines[i]):
            continue
        tail = [ln for ln in lines[i + 1 :] if ln.strip()]
        if all(_is_short(ln) for ln in tail):
            removals.append(Removal.of("sig_signoff_block", "signature", "\n".join(lines[i:])))
            lines = lines[:i] + [ln for ln in lines[i:] if _is_page_furniture(ln)]
            break

    # Trailing contact-ish lines with no sign-off above them. Furniture lines
    # are transparent here for the same reason: skipped over, not consumed, so
    # the scan can still reach a signature sitting above them.
    keep_scanning = True
    dropped_idx: set[int] = set()
    i = len(lines) - 1
    while keep_scanning and i >= 0:
        line = lines[i]
        if not line.strip() or _is_page_furniture(line):
            i -= 1
            continue
        if (
            _is_short(line)
            and _CONTACT_LINE.match(line)
            and not line.rstrip().endswith((".", "?", "!"))
        ):
            dropped_idx.add(i)
            i -= 1
            continue
        keep_scanning = False
    if dropped_idx:
        dropped = "\n".join(lines[j] for j in sorted(dropped_idx)).strip()
        if dropped:
            removals.append(Removal.of("sig_contact_block", "signature", dropped))
        lines = [ln for j, ln in enumerate(lines) if j not in dropped_idx]

    return "\n".join(lines).rstrip(), removals


def strip_email_structure(text: str) -> tuple[str, list[Removal]]:
    """Run the full email surgery: headers, reply chain, disclaimer, signature.

    Order matters. Headers go first so a mid-body ``From:``/``Sent:`` block can
    be recognised as a quoted reply. The reply chain goes next so that the
    signature and disclaimer rules only ever look at the top message -- "Sent
    from my iPhone" in the middle of a thread is followed by more quoted text,
    not by the end of the document.

    Returns:
        The surviving top message, and the removals performed.
    """
    removals: list[Removal] = []
    text, rem = _cut_email_headers(text)
    removals += rem
    text, rem = _truncate_at_reply(text)
    removals += rem
    text, rem = _strip_disclaimers(text)
    removals += rem
    text, rem = _strip_signature(text)
    removals += rem
    return text, removals


# --- Hard-wrap repair --------------------------------------------------------

_TERMINAL_PUNCT = re.compile(r"[.!?:;…][\"'”’)\]]?\s*$")
_BULLET_START = re.compile(
    r"^\s*(?:[-*•·¦§–—+>]|\(?\d{1,2}[.)]|[a-z][.)]|[ivxIVX]{1,4}[.)])\s+"
)
_ALL_CAPS_HEADING = re.compile(r"^\s*[A-Z0-9][A-Z0-9 '&/,.()\-]{2,}\s*$")
_CONTINUES_LOWER = re.compile(r"^\s*[a-z0-9(\"'“‘$%]")

# why: the band 48-100 characters brackets the observed wrap column of this
# corpus's Word-derived text: McKinsey `.docx` memos arrive hard-wrapped at
# about 75-80 characters with only single newlines inside a paragraph. The
# band is wide on both sides because the measure is a MEDIAN over lines and
# the wrap column varies with indentation and bullets. The upper guard in
# `looks_hard_wrapped` (max length > _WRAP_MAX + 30) is what excludes
# born-digital email, which puts a whole paragraph on one long line -- if any
# line is much longer than the wrap column, the text was not wrapped.
_WRAP_MIN = 48
_WRAP_MAX = 100


def _is_page_furniture(line: str) -> bool:
    """True if the line holds nothing but production artifacts.

    Such a line is a page boundary printed into the text. During hard-wrap
    repair it must not be treated as prose, or it welds a page footer into the
    middle of a sentence.
    """
    stripped = line.strip()
    if not stripped:
        return False
    probe = stripped
    for rule in STRIP_RULES:
        probe = rule.pattern.sub(" ", probe)
    probe = probe.strip()
    if not probe:
        return True
    return bool(STAMP_LINE_PATTERN.match(probe))


def looks_hard_wrapped(text: str) -> bool:
    """Detect text hard-wrapped at a fixed column.

    McKinsey's Word memos arrive wrapped at roughly 75-80 characters with only
    single newlines inside a paragraph, so splitting on newlines shreds them.
    The signature of such text is that most lines cluster just under a fixed
    width and few of them end a sentence; born-digital email, by contrast, puts
    a whole paragraph on one long line.
    """
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    # why: fewer than five non-blank lines is not enough to tell a wrap column
    # from a coincidence, and guessing wrong is destructive in one direction:
    # a false positive joins lines that were separate paragraphs.
    if len(lines) < 5:
        return False
    # Ignore the last line of each block: it is legitimately short.
    lengths = [len(ln.rstrip()) for ln in lines]
    if max(lengths) > _WRAP_MAX + 30:
        return False
    median = statistics.median(lengths)
    if not _WRAP_MIN <= median <= _WRAP_MAX:
        return False
    # why: the three thresholds below (median - 15, 0.6, 0.35) are the
    # signature of fixed-column wrapping rather than of prose: most lines
    # cluster just under one width, and most lines do NOT end a sentence,
    # because the break is a column rather than a full stop. Email fails the
    # second test -- its lines are paragraphs, so they end in punctuation.
    # why: UNDOCUMENTED - the exact values. No sweep is recorded; they are
    # loose enough that the two preceding guards (max length, median band) are
    # doing most of the discrimination.
    near_width = sum(1 for n in lengths if n >= median - 15)
    if near_width / len(lengths) < 0.6:
        return False
    unterminated = sum(1 for ln in lines if not _TERMINAL_PUNCT.search(ln))
    return unterminated / len(lines) >= 0.35


def rejoin_hard_wrapped(text: str, *, force: bool | None = None) -> str:
    """Re-join hard-wrapped lines and mark real paragraph breaks.

    Within a run of consecutive non-blank lines, a line is judged a *wrap* of
    the previous one when the previous line does not end a sentence and either
    it reached the wrap column or this line starts in lower case. That is the
    documented rule for this corpus, strengthened with the column test so that
    a wrapped line continuing onto a capitalised proper noun is still joined.

    Anything judged a real break becomes a blank line, so downstream
    blank-line paragraph splitting works on memos and on email alike.

    Args:
        text: Document text.
        force: Override the auto-detection; ``None`` means auto-detect.

    Returns:
        Text with wraps joined by spaces and paragraph breaks as blank lines.
    """
    text = text or ""
    if force is False or (force is None and not looks_hard_wrapped(text)):
        return text

    lines = text.splitlines()
    widths = [len(ln.rstrip()) for ln in lines if ln.strip()]
    wrap_width = max(widths) if widths else _WRAP_MAX

    out: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        """Emit the accumulated wrapped lines as one joined paragraph."""
        if buffer:
            out.append(" ".join(buffer))
            buffer.clear()

    for raw_line in lines:
        line = raw_line.rstrip()
        if not line.strip():
            flush()
            continue
        if _is_page_furniture(line):
            # Keep it as its own block: deleting it here would lose the audit
            # trail. `segment.to_paragraphs` strips it, records the removal and
            # re-merges the two halves of any sentence it interrupted.
            flush()
            out.append(line.strip())
            continue
        if not buffer:
            buffer.append(line.strip())
            continue
        prev = buffer[-1]
        # why: the 12-character tolerance below the observed wrap column is
        # there because a wrapped line ends where the next WORD did not fit,
        # not at the column itself -- a line broken before a long word can
        # fall well short. Without the tolerance those lines are read as
        # paragraph ends and the memo fragments mid-sentence.
        wrapped_at_column = len(prev) >= wrap_width - 12
        continues = (
            not _TERMINAL_PUNCT.search(prev)
            and not _BULLET_START.match(line)
            and not _ALL_CAPS_HEADING.match(line)
            and (wrapped_at_column or bool(_CONTINUES_LOWER.match(line)))
        )
        if continues:
            buffer[-1] = prev + " " + line.strip()
        else:
            flush()
            buffer.append(line.strip())
    flush()
    return "\n\n".join(out)


# --- Author-typed confidentiality language -----------------------------------

#: Tier 1: directives aimed at a human reader. Unambiguously author-typed --
#: no producing party stamps "do not forward" on a page.
_AUTHOR_DIRECTIVES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(?:do\s+not|don'?t|please\s+do\s+not|please\s+don'?t)\s+"
        r"(?:forward|distribute|share|circulate|copy|print|re-?send|"
        r"pass\s+(?:this|it)?\s*(?:on|along)|send\s+(?:this|it)?\s*(?:on|along)|"
        r"discuss|repeat|mention|put\s+this\s+in\s+writing)\b",
        r"\bnot\s+for\s+(?:distribution|circulation|publication|external|"
        r"wider\s+distribution|further\s+distribution|the\s+file)\b",
        r"\b(?:keep|keeping|hold)\s+(?:this|it|that|these)\s+"
        r"(?:between\s+us|quiet|confidential|internal|close|tight|"
        r"to\s+your\s*self|under\s+wraps|off\s+the\s+record)\b",
        r"\bbetween\s+(?:you\s+and\s+me|us\s+only|the\s+two\s+of\s+us|you\s+and\s+i)\b",
        r"\bfor\s+your\s+eyes\s+only\b",
        r"\b(?:treat|regard)\s+(?:this|it|the\s+below|the\s+attached)\s+as\s+"
        r"(?:strictly\s+|highly\s+)?(?:confidential|sensitive|privileged|private)\b",
        r"\b(?:please\s+)?keep\s+(?:this|it)\s+(?:strictly\s+)?(?:confidential|private)\b",
        r"\bneed[\s-]to[\s-]know\b",
        r"\boff\s+the\s+record\b",
        r"\bdelete\s+(?:this|after\s+reading)\b",
        r"\binternal(?:\s+use)?\s+only\b",
        r"\bpre[\s-]?decisional\b",
        r"\bdo\s+not\s+forward\b",
    )
)

#: Tier 2: the words "confidential"/"proprietary"/"privileged" used inside a
#: sentence. Only counted when prose surrounds them, which is what separates an
#: author's "this is highly confidential" from a page stamp. Stamps and
#: disclaimers are already gone by the time this runs.
_INLINE_CONFIDENTIALITY = re.compile(
    r"\b(?:strictly\s+|highly\s+|extremely\s+|business\s+)?"
    r"(?:confidential|confidentially|proprietary|privileged)\b",
    re.IGNORECASE,
)
_PROSE_FUNCTION_WORD = re.compile(
    r"\b(?:a|an|the|this|that|is|are|was|were|be|been|please|we|i|you|our|your|"
    r"my|their|it|its|as|to|of|for|and|but|so|very|keep|treat|stay|remain)\b",
    re.IGNORECASE,
)
# why: six words is the line length that separates a sentence from a stamp,
# which is the whole job of the tier-2 test. The stamps this corpus carries are
# short by construction -- "HIGHLY CONFIDENTIAL", "Microsoft Highly
# Confidential", "CONFIDENTIAL - ATTORNEYS' EYES ONLY" are all five words or
# fewer -- while an author writing "please treat this as highly confidential
# until the announcement" is well past it. The function-word test
# (_PROSE_FUNCTION_WORD) is the second half of the same discrimination: a
# stamp contains no "the", "this" or "please".
_MIN_PROSE_WORDS = 6


def author_marker_spans(text: str, *, strict: bool = False) -> list[tuple[int, int]]:
    """Return character spans of author-typed confidentiality language.

    Spans are what the marker ablation needs: the main run keeps these words,
    the ablation masks them (:func:`mask_author_markers`) and the difference is
    the reported number.

    Args:
        text: Cleaned paragraph or document text.
        strict: Use only the tier-1 directive patterns, skipping the inline
            "confidential"-in-prose rule.

    Returns:
        Non-overlapping ``(start, end)`` spans, in order.
    """
    text = text or ""
    spans: list[tuple[int, int]] = []
    for pattern in _AUTHOR_DIRECTIVES:
        spans.extend(m.span() for m in pattern.finditer(text))

    if not strict:
        for m in _INLINE_CONFIDENTIALITY.finditer(text):
            line_start = text.rfind("\n", 0, m.start()) + 1
            line_end = text.find("\n", m.end())
            line = text[line_start : line_end if line_end != -1 else len(text)]
            # Prose test: enough words, and at least one ordinary function
            # word. A stamp line fails both.
            if len(line.split()) >= _MIN_PROSE_WORDS and _PROSE_FUNCTION_WORD.search(line):
                spans.append(m.span())

    if not spans:
        return []
    spans.sort()
    merged = [spans[0]]
    for start, end in spans[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def detect_author_markers(text: str, *, strict: bool = False) -> bool:
    """True if the author typed confidentiality language in the body.

    This populates ``has_author_marker``. It is a legitimate signal -- real
    users' documents carry these phrases -- and simultaneously a label leak,
    which is why the project reports the ablation rather than picking a side.

    Args:
        text: Cleaned text. Calling this on raw text would also count page
            stamps and the boilerplate footer disclaimer.
        strict: See :func:`author_marker_spans`.
    """
    return bool(author_marker_spans(text, strict=strict))


def mask_author_markers(text: str, *, placeholder: str = "[MARKER]", strict: bool = False) -> str:
    """Replace author-typed confidentiality language: the ablation condition.

    A placeholder rather than deletion keeps sentence length and position
    comparable between the two arms, so the ablation measures the words rather
    than the length change.
    """
    spans = author_marker_spans(text, strict=strict)
    if not spans:
        return text or ""
    out: list[str] = []
    cursor = 0
    for start, end in spans:
        out.append(text[cursor:start])
        out.append(placeholder)
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


# --- OCR garbage detection ---------------------------------------------------

_VOWELS = frozenset("aeiouyAEIOUY")
_SHORT_WORDS_OK = frozenset({"a", "i", "&", "%", "$", "no", "to", "of", "in", "on", "at"})


def _alpha_core(token: str) -> str:
    """Return a token's letters only, dropping digits and punctuation.

    So that ``$4.5M``, ``(2019)`` and ``goog1e.com`` are judged on their
    letters rather than condemned for the characters around them.
    """
    return "".join(ch for ch in token if ch.isalpha())


def _is_wordlike(token: str) -> bool:
    """Dictionary-free word plausibility.

    No dictionary on purpose: the exhibits are full of real OCR errors
    (``Windovvs``, ``goog1e.com``) that the project explicitly does not try to
    correct, and a dictionary would reject them. An English word of three or
    more letters practically always contains a vowel, so vowel presence
    separates damaged-but-readable text from character soup.
    """
    core = _alpha_core(token)
    if not core:
        # Pure number, currency amount or punctuation: not evidence either way.
        return any(ch.isdigit() for ch in token)
    if len(core) <= 2:
        return True
    if not any(ch in _VOWELS for ch in core):
        return False
    return not re.search(r"(.)\1{3,}", core)


def looks_like_garbage(
    text: str,
    *,
    min_alpha_ratio: float = 0.55,
    max_single_char_ratio: float = 0.30,
    min_wordlike_ratio: float = 0.55,
    min_tokens: int = 4,
) -> bool:
    """True if the text is OCR soup and the page should be dropped.

    Three independent heuristics, any one of which condemns the text: too few
    letters among the non-space characters, too many stray single characters,
    or too many implausible tokens. Thresholds are parameters because the right
    cut-off differs between born-digital mail and OCR'd exhibit pages.

    Correcting OCR is out of scope; the only requirement is that the cleaner
    survives the noise and that unusable pages can be identified. Text shorter
    than ``min_tokens`` returns ``False``: shortness is handled by the minimum
    word count in segmentation, and judging a three-word line as garbage would
    be guessing.

    Args:
        text: A paragraph or page of text.
        min_alpha_ratio: Minimum share of non-space characters that must be
            letters.
        max_single_char_ratio: Maximum share of tokens that may be stray
            single characters.
        min_wordlike_ratio: Minimum share of tokens that must pass
            :func:`_is_wordlike`.
        min_tokens: Below this many tokens, return ``False`` unconditionally.

    Returns:
        True if the text should be dropped as unusable.
    """
    # why: the three ratios are INDEPENDENT tests, any one of which condemns
    # the text, because the failure modes are independent: a table read as
    # prose fails on alpha ratio, a page of OCR'd charts fails on single
    # characters, and a photocopied scan fails on word plausibility. One
    # combined score would let a page pass by being only moderately bad on
    # all three.
    # why: the thresholds are PARAMETERS rather than constants because the
    # right cut-off differs between born-digital UCSF mail and OCR'd exhibit
    # pages, and because the segmenter calls this per paragraph while the
    # audit calls it per page.
    # why: UNDOCUMENTED - the specific defaults (0.55 / 0.30 / 0.55 / 4). No
    # sweep behind them is recorded. The related per-document thresholds in
    # `data.exhibits` (MIN_ALPHA_RATIO 0.45) are deliberately LOOSER than this
    # 0.55, and nothing records whether that difference was intended or is
    # drift -- check both before quoting a "usable text" rate in the report.
    text = (text or "").strip()
    if not text:
        return True
    tokens = text.split()
    if len(tokens) < min_tokens:
        return False

    non_space = [ch for ch in text if not ch.isspace()]
    if non_space:
        alpha_ratio = sum(ch.isalpha() for ch in non_space) / len(non_space)
        if alpha_ratio < min_alpha_ratio:
            return True

    singles = sum(1 for t in tokens if len(t) == 1 and t.lower() not in _SHORT_WORDS_OK)
    if singles / len(tokens) > max_single_char_ratio:
        return True

    wordlike = sum(1 for t in tokens if _is_wordlike(t))
    return wordlike / len(tokens) < min_wordlike_ratio


# --- Core cleaning -----------------------------------------------------------

_WS_RUN = re.compile(r"[ \t ]{2,}")
_BLANK_RUN = re.compile(r"\n{3,}")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _normalise_whitespace(text: str) -> str:
    """Tidy the holes left by removals without changing the words."""
    text = _CONTROL_CHARS.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WS_RUN.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _BLANK_RUN.sub("\n\n", text)
    return text.strip()


def _strip_inline_artifacts(text: str) -> tuple[str, list[Removal]]:
    """Apply every inline :data:`STRIP_RULES` rule, recording what matched."""
    removals: list[Removal] = []
    for rule in STRIP_RULES:
        found = rule.pattern.findall(text)
        if not found:
            continue
        for item in found:
            if isinstance(item, tuple):
                item = next((part for part in item if part), "")
            if str(item).strip():
                removals.append(Removal.of(rule.name, rule.kind, str(item)))
        text = rule.pattern.sub(rule.replacement, text)
    return text, removals


def _strip_inline_stamp_prefixes(text: str) -> tuple[str, list[Removal]]:
    """Remove a page stamp welded onto the start of a line of body text.

    PDF extraction routinely joins a page header to the first line of the
    body. The whole-line stamp rule cannot see those, because the line is not
    entirely stamp text.
    """
    removals: list[Removal] = []

    def _replace(match: re.Match[str]) -> str:
        """Record the stamp and delete it, leaving the body text in place."""
        removals.append(Removal.of("inline_stamp_prefix", "stamp_line", match.group(0)))
        # why: replaced with "" rather than " ". The pattern ends at a
        # lookahead on the following whitespace, so that space is still in the
        # text; returning a space as well would leave a double space at the
        # start of every de-stamped line.
        return ""

    return INLINE_STAMP_PREFIX.sub(_replace, text), removals


def _strip_inline_header_residue(text: str) -> tuple[str, list[Removal]]:
    """Remove an email header block welded into body text.

    The header cut handles a block at the top of a document. Exhibit
    furniture -- page numbers, stickers, Bates lines -- pushes the block away
    from position 0, and the residue survives into a paragraph.
    """
    removals: list[Removal] = []

    def _replace(match: re.Match[str]) -> str:
        """Record the header residue and leave a newline where it stood."""
        removals.append(Removal.of("inline_header_residue", "email_header", match.group(0)))
        # why: a newline, not an empty string. The residue sits between page
        # furniture and the message body; collapsing it to nothing would weld
        # the line before it onto the body text, and a blank-line split later
        # would then treat the two as one paragraph.
        return "\n"

    return INLINE_HEADER_RESIDUE.sub(_replace, text), removals


def _strip_stamp_lines(text: str) -> tuple[str, list[Removal]]:
    """Remove lines made only of stamp vocabulary.

    Runs *after* the inline pass so that a footer reading
    ``CONFIDENTIAL MCK-MAAG-1281663`` has already lost its Bates number and is
    recognisable as a stamp-only line. The line is replaced by an empty line,
    never deleted outright, because a stamp sits on a page boundary and
    deleting the line would fuse the paragraphs either side of it.
    """
    removals: list[Removal] = []
    out: list[str] = []
    for line in text.split("\n"):
        if line.strip() and STAMP_LINE_PATTERN.match(line):
            removals.append(Removal.of("stamp_line", "stamp_line", line))
            out.append("")
        else:
            out.append(line)
    return "\n".join(out), removals


def strip_redaction_placeholders(text: str) -> str:
    """Remove :data:`REDACTION_PLACEHOLDER` tokens, for model input.

    The placeholder exists for human annotators. Only produced documents carry
    redactions, so the token correlates perfectly with the internal class --
    precisely the kind of shortcut this module exists to remove. Feature
    extraction should call this, and the leakage diagnostic should confirm the
    token is absent from the baseline's top features.
    """
    return _normalise_whitespace(_PLACEHOLDER_RE.sub(" ", text or ""))


def clean_block(text: str) -> CleanResult:
    """Clean one paragraph-sized block: inline artifacts and stamp lines only.

    No email surgery and no hard-wrap repair -- both are document-level and
    have already run by the time ``segment.to_paragraphs`` calls this. Keeping
    them apart is what lets each paragraph carry its own
    ``had_production_stamp`` instead of inheriting a document-wide flag.
    """
    raw = text or ""
    body, removals = _strip_inline_artifacts(raw)
    body, stamp_removals = _strip_stamp_lines(body)
    removals += stamp_removals
    # Welded page headers and header residue survive document-level cleaning,
    # because segmentation joins lines and only then is a block recognisable
    # as a paragraph that opens with a branded stamp. Running these here as
    # well is what actually removes them from the corpus: measured against
    # annotator labels, a surviving banner made a paragraph 80% likely to be
    # positive against 14% without one.
    body, inline_stamps = _strip_inline_stamp_prefixes(body)
    removals += inline_stamps
    body, header_residue = _strip_inline_header_residue(body)
    removals += header_residue
    return CleanResult(text=_normalise_whitespace(body), text_raw=raw, removals=removals)


def clean(text: str, *, is_email: bool | None = None, unwrap: bool | None = None) -> CleanResult:
    """Clean a whole document: the single entry point for every data source.

    Pipeline, in the order the steps must run:

    1. Email surgery -- header block, reply-chain truncation, disclaimer,
       signature (only when the document looks like mail).
    2. Inline artifact removal -- Bates numbers, exhibit stickers, page
       identifiers, redaction tokens, provenance footers, page numbers.
    3. Stand-alone stamp lines, now that step 2 has taken the Bates numbers
       off them.
    4. Hard-wrap repair, on prose that no longer has page furniture in it.
    5. Whitespace normalisation.

    Args:
        text: Raw extracted document text. ``None`` is tolerated: OCR loaders
            hand back nulls and this module must not be the thing that crashes.
        is_email: Force or suppress the email surgery. ``None`` auto-detects
            with :func:`looks_like_email`.
        unwrap: Force or suppress hard-wrap repair. ``None`` auto-detects with
            :func:`looks_hard_wrapped`.

    Returns:
        A :class:`CleanResult` carrying the cleaned text, the original, and
        every :class:`Removal` performed.
    """
    raw = text or ""
    body = raw.replace("\r\n", "\n").replace("\r", "\n")
    removals: list[Removal] = []

    if is_email is True or (is_email is None and looks_like_email(body)):
        body, rem = strip_email_structure(body)
        removals += rem

    body, rem = _strip_inline_artifacts(body)
    removals += rem
    body, rem = _strip_stamp_lines(body)
    removals.extend(rem)
    body, rem = _strip_inline_stamp_prefixes(body)
    removals.extend(rem)
    body, rem = _strip_inline_header_residue(body)
    removals += rem

    body = rejoin_hard_wrapped(body, force=unwrap)
    return CleanResult(text=_normalise_whitespace(body), text_raw=raw, removals=removals)
