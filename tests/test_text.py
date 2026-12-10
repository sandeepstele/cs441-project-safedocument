"""Tests for `safedoc.text`: production-artifact removal and segmentation.

The fixtures below reproduce the artifact forms observed in real sample files
from the project's sources (documented in
``docs/research_notes/real_document_sources.md``): McKinsey email and Word
memos from the UCSF archive, a Mallinckrodt thread, a U.S. v. Google exhibit
page and a JUUL page footer. The real ``.ocr`` files are not committed -- they
are downloaded by another module and the corpus is kept private -- so the text
is reconstructed to match the recorded formats rather than quoted at length.

These are correctness tests, not smoke tests: each asserts both that the
artifact is gone *and* that the authored sentence around it survived intact.
The second half is the point. A cleaner that deletes everything passes the
first half, and silent over-deletion is the failure mode that would be hardest
to notice downstream.
"""

from __future__ import annotations

import pytest

from safedoc import schema
from safedoc.text import clean as C
from safedoc.text import segment as S

# A sentence with no artifacts in it, used as the canary in nearly every test:
# whatever else happens, this must come out word for word.
AUTHORED = (
    "The board asked us to model a downside case in which third-quarter "
    "revenue misses the plan by forty million dollars."
)

DOC_KWARGS = {
    "doc_id": "mck-0001",
    "source": "ucsf_mckinsey",
    "slice": "train",
    "company_id": "mckinsey",
    "doc_type": "email",
}


# --- Strip patterns ----------------------------------------------------------


@pytest.mark.parametrize(
    ("artifact", "kind"),
    [
        # Bates numbers: the two named productions plus the general form.
        ("MCK-MAAG-1281663", "bates"),
        ("GOOG-DOJ-03515216", "bates"),
        ("GOOG-DOJ-03515216/17", "bates"),
        ("JLI51867813", "bates"),
        ("ACME-LEGAL-0004321", "bates"),
        ("NEWCO-9876543", "bates"),
        # Exhibit page identifiers.
        ("PX1234-005", "page_id"),
        ("UPX0072", "page_id"),
        ("PTX0431", "page_id"),
        ("DX0015", "page_id"),
        ("JX0003", "page_id"),
        # The redaction page legend is deleted outright. Content holes are
        # placeheld instead, and are covered separately below.
        ("REDACTED FOR PUBLIC FILING", "redaction"),
        # Exhibit stickers and docket furniture.
        ("Ex. No. UPX0072", "exhibit_sticker"),
        ("PLAINTIFF'S EXHIBIT 12", "exhibit_sticker"),
        ("1:20-cv-03010-APM", "case_number"),
        # Placeholder pages and page-number furniture.
        ("Document Placeholder", "placeholder"),
        ("Page 3 of 17", "page_number"),
        # Archive provenance footers.
        ("Source: https://www.industrydocuments.ucsf.edu/docs/lnkc0303", "provenance"),
        ("NC-JLI-Consent Judgment Source: https://example.org/x", "provenance"),
    ],
)
def test_strip_pattern_removes_artifact_and_keeps_authored_text(artifact: str, kind: str) -> None:
    """Each artifact disappears, the authored sentence around it does not."""
    result = C.clean(f"{AUTHORED} {artifact}")

    assert artifact not in result.text, f"{artifact!r} survived cleaning"
    assert result.text.startswith("The board asked us to model")
    assert "forty million dollars." in result.text
    assert result.had_production_stamp is True
    assert kind in result.kind_counts(), f"expected a {kind!r} removal, got {result.kind_counts()}"


def test_general_bates_pattern_covers_unseen_productions() -> None:
    """A production nobody enumerated is still caught by the general form.

    This is the property that matters for new sources: adding a source should
    not be a precondition for its Bates numbers being stripped.
    """
    pattern = C.bates_pattern()
    for candidate in ("ABCD-1234567", "XY-ZW-QRS-998877", "FOO-BAR-123456/2"):
        assert pattern.search(candidate), f"general Bates pattern missed {candidate!r}"


def test_bates_pattern_leaves_ordinary_text_alone() -> None:
    """The general Bates form must not eat prose, dates or short codes."""
    pattern = C.bates_pattern()
    for safe in ("Q3-2024", "EBITDA", "ISO 9001", "revenue of 1234567", "SKU-42"):
        assert not pattern.search(safe), f"Bates pattern wrongly matched {safe!r}"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Redacted has already briefed the audit committee chair informally.",
            "[REDACTED] has already briefed the audit committee chair informally.",
        ),
        (
            "We told Redacted about the covenant headroom last week.",
            "We told [REDACTED] about the covenant headroom last week.",
        ),
        (
            "We told [REDACTED BY ORDER] about the covenant headroom last week.",
            "We told [REDACTED] about the covenant headroom last week.",
        ),
        (
            "Contact Redacted@google.com about the covenant headroom last week.",
            "Contact [REDACTED] about the covenant headroom last week.",
        ),
        (
            "Redacted ........ briefed the audit committee chair informally today.",
            "[REDACTED] briefed the audit committee chair informally today.",
        ),
    ],
)
def test_redaction_becomes_a_placeholder_not_a_hole(raw: str, expected: str) -> None:
    """A redaction is placeheld, never deleted.

    Deleting it leaves ungrammatical text ("We told about the covenant
    headroom") and, worse, hides the fact that something was removed.
    Annotators need to see the hole to apply rule 4 of the labelling
    guideline, and the models benefit from a consistent token over a silent
    gap.
    """
    result = C.clean(raw)
    assert result.text == expected
    assert result.redaction_affected is True
    assert result.had_production_stamp is True


def test_redaction_page_legend_is_deleted_not_placeheld() -> None:
    """"REDACTED FOR PUBLIC FILING" announces a policy; it is not a hole."""
    result = C.clean(f"REDACTED FOR PUBLIC FILING\n\n{AUTHORED}\n")
    assert C.REDACTION_PLACEHOLDER not in result.text
    assert AUTHORED in result.text
    assert result.redaction_affected is False
    assert result.had_production_stamp is True


def test_redaction_affected_is_false_for_clean_text() -> None:
    assert C.clean(AUTHORED).redaction_affected is False


def test_redaction_affected_reaches_paragraph_meta() -> None:
    """Rule 4 needs the flag on the row the annotator looks at."""
    doc = f"We told Redacted about the covenant headroom and the {AUTHORED}"
    paragraphs = S.to_paragraphs(doc, **{**DOC_KWARGS, "doc_type": "memo"})
    assert len(paragraphs) == 1
    assert paragraphs[0].meta["redaction_affected"] is True
    assert C.REDACTION_PLACEHOLDER in paragraphs[0].text

    clean_paragraphs = S.to_paragraphs(AUTHORED, **{**DOC_KWARGS, "doc_type": "memo"})
    assert clean_paragraphs[0].meta["redaction_affected"] is False


def test_strip_redaction_placeholders_for_model_input() -> None:
    """The placeholder is for annotators; models must not see it.

    Only produced documents carry redactions, so the token correlates
    perfectly with the internal class -- the exact shortcut this module
    exists to remove.
    """
    text = C.clean("We told Redacted about the covenant headroom last week.").text
    assert C.REDACTION_PLACEHOLDER in text
    stripped = C.strip_redaction_placeholders(text)
    assert stripped == "We told about the covenant headroom last week."


def test_lowercase_redacted_in_prose_survives() -> None:
    """"redacted" written in lower case is an author discussing redaction.

    The cleaner matches the capitalised production token only, which is the
    documented trade-off: losing a sentence is worse than keeping a token.
    """
    text = "We will file the redacted version with the court on Monday morning."
    result = C.clean(text)
    assert "redacted version" in result.text
    assert result.had_production_stamp is False


def test_page_number_only_line_is_stripped() -> None:
    """A bare page number on its own line is furniture, not content."""
    result = C.clean(f"{AUTHORED}\n\n17\n\nThat scenario assumes no pricing response.")
    assert "\n17\n" not in result.text
    assert "pricing response" in result.text


# --- Stamps versus author-typed markers --------------------------------------


@pytest.mark.parametrize(
    "stamp",
    [
        "CONFIDENTIAL",
        "HIGHLY CONFIDENTIAL",
        "Microsoft Highly Confidential",
        "ATTORNEYS' EYES ONLY",
        "HIGHLY CONFIDENTIAL - ATTORNEYS' EYES ONLY",
        "CONFIDENTIAL -- SUBJECT TO PROTECTIVE ORDER",
        "**  CONFIDENTIAL  **",
        "[ HIGHLY CONFIDENTIAL ]",
        "OUTSIDE COUNSEL ONLY",
        "CONFIDENTIAL BUSINESS INFORMATION",
    ],
)
def test_stand_alone_stamp_line_is_stripped(stamp: str) -> None:
    """A line that is *only* stamp vocabulary is page furniture."""
    result = C.clean(f"{stamp}\n\n{AUTHORED}\n")
    assert "CONFIDENTIAL" not in result.text.upper()
    assert "EYES ONLY" not in result.text.upper()
    assert AUTHORED in result.text
    assert result.had_production_stamp is True
    assert "stamp_line" in result.kind_counts()


def test_stamp_line_with_trailing_bates_is_stripped() -> None:
    """JUUL page footers pair the stamp with a Bates number on one line."""
    page = f"{AUTHORED}\n\nCONFIDENTIAL JLI51867813\n"
    result = C.clean(page)
    assert "CONFIDENTIAL" not in result.text.upper()
    assert "JLI51867813" not in result.text
    assert AUTHORED in result.text


def test_stamp_versus_marker_boundary_is_pinned() -> None:
    """The exact rule, pinned so neither side drifts.

    A line goes only when its *whole* content is stamp vocabulary. One word
    the author added outside that vocabulary keeps the line. The two cases
    below sit either side of that boundary and look inconsistent unless the
    rule is stated, so they are asserted together.
    """
    # Whole line is stamp vocabulary -> production artifact.
    branded = C.clean(f"Microsoft Highly Confidential\n\n{AUTHORED}\n")
    assert "Confidential" not in branded.text
    assert branded.had_production_stamp is True
    assert branded.has_author_marker is False

    # "DO NOT DISTRIBUTE" is outside the vocabulary -> authored content.
    authored = C.clean(f"CONFIDENTIAL -- DO NOT DISTRIBUTE\n\n{AUTHORED}\n")
    assert "CONFIDENTIAL -- DO NOT DISTRIBUTE" in authored.text
    assert authored.had_production_stamp is False
    assert authored.has_author_marker is True

    # Both keep the authored paragraph itself untouched.
    assert AUTHORED in branded.text
    assert AUTHORED in authored.text


@pytest.mark.parametrize(
    "sentence",
    [
        "We should mark the deck confidential before the board sees the revenue split.",
        "Legal advised that we add a do not distribute footer to every page.",
        "The confidentiality stamp on page four was applied by outside counsel.",
        "We need to decide whether the pricing annex is confidential or not.",
    ],
)
def test_confidentiality_as_subject_matter_is_never_stripped(sentence: str) -> None:
    """A paragraph *about* confidentiality is content, and probably a positive.

    Under the six-category taxonomy these paragraphs are likely label 1, so
    stripping them would delete the signal the project is trying to detect --
    and the damage would be invisible, because it removes positives rather
    than raising an error. The flag may still fire (the ablation masking a few
    extra phrases is harmless); losing the words is not.
    """
    result = C.clean(sentence)
    assert result.text == sentence, "authored prose was altered"
    assert result.had_production_stamp is False


def test_author_typed_confidential_line_survives() -> None:
    """The Mallinckrodt case: "CONFIDENTIAL -- do not forward" is content.

    This is the single most important assertion in the module. A stand-alone
    stamp and this line differ by four words, and getting the two confused in
    either direction breaks the project: strip it and a real-world signal is
    gone, keep the stamp and the models learn litigation production.
    """
    body = f"CONFIDENTIAL -- do not forward\n\n{AUTHORED}\n"
    result = C.clean(body)

    assert "CONFIDENTIAL -- do not forward" in result.text
    assert result.has_author_marker is True
    assert result.had_production_stamp is False


@pytest.mark.parametrize(
    "line",
    [
        "CONFIDENTIAL -- do not forward",
        "Please keep this between us until the announcement next Tuesday.",
        "Do not distribute this outside the deal team, it is not yet public.",
        "Treat this as confidential; we have not told the regional offices.",
        "This is highly confidential and should stay inside the working group.",
        "Internal use only, please do not circulate the attached model.",
        "For your eyes only -- the numbers are still moving.",
    ],
)
def test_detect_author_markers_flags_authored_language(line: str) -> None:
    assert C.detect_author_markers(line) is True


@pytest.mark.parametrize(
    "line",
    [
        "CONFIDENTIAL",
        "HIGHLY CONFIDENTIAL",
        "ATTORNEYS' EYES ONLY",
        AUTHORED,
        "We expect to close the acquisition in the second quarter of next year.",
        "Attached is the staffing plan for the Denver engagement team.",
    ],
)
def test_detect_author_markers_does_not_flag_stamps_or_plain_prose(line: str) -> None:
    """Stamps fail the prose test; ordinary business prose has no marker."""
    assert C.detect_author_markers(line) is False


def test_author_marker_not_triggered_by_footer_disclaimer() -> None:
    """The boilerplate privilege footer is not something the author typed.

    It is cut before marker detection runs; were it not, every email in the
    corpus would be flagged and the ablation would measure nothing.
    """
    email = (
        "From: a@example.com\n"
        "To: b@example.com\n"
        "Subject: Q3 model\n"
        "\n"
        f"{AUTHORED}\n"
        "\n"
        "This e-mail and any attachments are confidential and may be legally "
        "privileged. If you are not the intended recipient, please delete it.\n"
    )
    result = C.clean(email)
    assert "legally privileged" not in result.text
    assert result.has_author_marker is False
    assert AUTHORED in result.text


def test_mask_author_markers_is_the_ablation_condition() -> None:
    """Masking replaces the marker and leaves the rest of the sentence."""
    line = "CONFIDENTIAL -- do not forward the attached board deck."
    masked = C.mask_author_markers(line)
    assert "do not forward" not in masked
    assert "[MARKER]" in masked
    assert "the attached board deck." in masked
    assert C.detect_author_markers(masked) is False


# --- Email handling ----------------------------------------------------------

REPLY_FIXTURES: dict[str, str] = {
    # Mallinckrodt / Google exhibit form.
    "original_message": (
        f"{AUTHORED}\n"
        "\n"
        "-----Original Message-----\n"
        "From: Someone Else <else@example.com>\n"
        "Sent: Tuesday, May 02, 2014 10:34 AM\n"
        "To: Me\n"
        "Subject: RE: Q3 model\n"
        "\n"
        "QUOTED CONTENT THAT MUST NOT SURVIVE.\n"
    ),
    # Spaced variant seen in the Google exhibits.
    "original_message_spaced": (
        f"{AUTHORED}\n\n----- Original Message -----\nQUOTED CONTENT THAT MUST NOT SURVIVE.\n"
    ),
    "begin_forwarded": (
        f"{AUTHORED}\n\nBegin forwarded message:\n\nQUOTED CONTENT THAT MUST NOT SURVIVE.\n"
    ),
    "forwarded_rule": (
        f"{AUTHORED}\n\n---------- Forwarded message ----------\n"
        "QUOTED CONTENT THAT MUST NOT SURVIVE.\n"
    ),
    # JUUL form.
    "on_wrote": (
        f"{AUTHORED}\n\nOn Thu, Sep 21, 2017 at 3:38 PM, Jane Doe <jane@example.com> wrote:\n"
        "QUOTED CONTENT THAT MUST NOT SURVIVE.\n"
    ),
    # McKinsey form, wrapped over two lines as mail clients emit it.
    "on_wrote_wrapped": (
        f"{AUTHORED}\n\nOn May 2, 2014, at 10:34 AM, \"Doe, Jane\"\n"
        "<jane.doe@example.com> wrote:\n"
        "QUOTED CONTENT THAT MUST NOT SURVIVE.\n"
    ),
    # Lotus Notes banner: the McKinsey mail form.
    "lotus_notes_banner": (
        f"{AUTHORED}\n\nJane Doe/McKinsey---05/02/2014 10:37:45 AM---From: John Smith\n"
        "To: Jane Doe\n"
        "Subject: RE: Q3 model\n"
        "\n"
        "QUOTED CONTENT THAT MUST NOT SURVIVE.\n"
    ),
    # Lotus Notes quoted-address variant.
    "lotus_notes_quoted_sender": (
        f"{AUTHORED}\n\n\"Jane Doe\" <jane.doe@mckinsey.com>---05/02/2014 10:37 AM---\n"
        "QUOTED CONTENT THAT MUST NOT SURVIVE.\n"
    ),
    # A bare From:/Sent: block appearing mid-body.
    "quoted_header_block": (
        f"{AUTHORED}\n\nFrom: Jane Doe\nSent: Friday, May 02, 2014 10:34 AM\n"
        "To: John Smith\n"
        "\n"
        "QUOTED CONTENT THAT MUST NOT SURVIVE.\n"
    ),
    "outlook_separator": (
        f"{AUTHORED}\n\n____________________________________\n"
        "QUOTED CONTENT THAT MUST NOT SURVIVE.\n"
    ),
}


@pytest.mark.parametrize("name", sorted(REPLY_FIXTURES))
def test_reply_chain_is_truncated_at_first_delimiter(name: str) -> None:
    """Every documented delimiter form truncates, keeping only the top message.

    Truncation is what makes each paragraph labelled exactly once: a thread
    forwarded five times otherwise contributes the same paragraph five times,
    which both inflates agreement statistics and leaks across splits.
    """
    body = REPLY_FIXTURES[name]
    result = C.clean(body, is_email=True)

    assert "MUST NOT SURVIVE" not in result.text, f"{name}: quoted text survived"
    assert AUTHORED in result.text, f"{name}: top message was damaged"
    assert any(
        r.kind == "reply_chain" for r in result.removals
    ), f"{name}: no reply_chain removal recorded"


def test_reply_truncation_does_not_set_production_stamp() -> None:
    """Structural surgery is not a production artifact.

    If it counted, `had_production_stamp` would be true for every email in the
    corpus and would stop being a usable diagnostic.
    """
    result = C.clean(REPLY_FIXTURES["original_message"], is_email=True)
    assert result.had_production_stamp is False


def test_email_header_block_is_cut() -> None:
    """The header block goes, including wrapped recipient lists."""
    email = (
        "Message\n"
        "From: Jane Doe <jane.doe@mckinsey.com>\n"
        "Sent: Friday, May 02, 2014 10:37 AM\n"
        "To: John Smith <john.smith@example.com>,\n"
        "    Someone Else <else@example.com>\n"
        "Cc: Team Distribution List\n"
        "Subject: RE: Q3 model\n"
        "Attachments: model_v4.xlsx\n"
        "\n"
        f"{AUTHORED}\n"
    )
    result = C.clean(email)
    for field in ("From:", "Sent:", "Subject:", "Attachments:", "jane.doe@mckinsey.com"):
        assert field not in result.text, f"{field!r} survived header cutting"
    assert AUTHORED in result.text


def test_body_text_containing_from_is_not_decapitated() -> None:
    """A memo that merely mentions "From:" must not lose its first paragraph."""
    memo = f"{AUTHORED}\n\nThe table below is reproduced From: the 2013 pricing study.\n"
    result = C.clean(memo)
    assert AUTHORED in result.text
    assert "2013 pricing study" in result.text


def test_signature_and_mobile_footer_are_dropped() -> None:
    """Signature blocks repeat thousands of times; they are not content."""
    email = (
        "From: jane@example.com\n"
        "Subject: Q3 model\n"
        "\n"
        f"{AUTHORED}\n"
        "\n"
        "Thanks,\n"
        "Jane\n"
        "Jane Doe | Associate Partner\n"
        "Tel: +1 212 555 0147\n"
        "jane.doe@example.com\n"
        "\n"
        "Sent from my iPhone\n"
    )
    result = C.clean(email)
    assert AUTHORED in result.text
    for junk in ("Associate Partner", "555 0147", "Sent from my iPhone", "Thanks,"):
        assert junk not in result.text, f"{junk!r} survived signature stripping"


def test_signature_stripping_keeps_a_real_closing_paragraph() -> None:
    """A closing sentence is not a signature just because it is near the end."""
    email = (
        "From: jane@example.com\n"
        "Subject: Q3 model\n"
        "\n"
        f"{AUTHORED}\n"
        "\n"
        "Let me know by Thursday whether you want the downside case in the deck.\n"
        "\n"
        "Thanks,\n"
        "Jane\n"
    )
    result = C.clean(email)
    assert "Let me know by Thursday" in result.text
    assert "Jane" not in result.text


# --- Hard-wrap re-joining ----------------------------------------------------

# A McKinsey-style Word memo: hard-wrapped at ~75 characters with single
# newlines inside each paragraph, which is what makes a naive newline split
# destroy it.
WRAPPED_MEMO = """\
The board has asked management to prepare a view on the three acquisition
candidates identified in the October screen, with particular attention to
the implications for the specialty generics portfolio and for the existing
distribution agreements in the Midwest region.
Our preliminary read is that only the second candidate clears the return
threshold under the base case, and that it does so by a narrow margin that
depends heavily on the pricing assumptions carried over from last year.
- The first candidate fails on both growth and margin.
- The third candidate would require divesting two product lines.
We recommend that the committee defer a decision until the revised pricing
study is available in January.
"""


def test_hard_wrapping_is_detected() -> None:
    assert C.looks_hard_wrapped(WRAPPED_MEMO) is True


def test_born_digital_email_is_not_treated_as_hard_wrapped() -> None:
    """Email paragraphs sit on one long line; rejoining must not fire."""
    email_body = (
        AUTHORED * 3
        + "\n\n"
        + "We will circulate the revised deck once the pricing study lands. " * 3
    )
    assert C.looks_hard_wrapped(email_body) is False


def test_hard_wrap_rejoining_reconstructs_paragraphs() -> None:
    """Wrapped lines become whole sentences; real breaks become paragraphs."""
    rejoined = C.rejoin_hard_wrapped(WRAPPED_MEMO)

    assert (
        "the three acquisition candidates identified in the October screen" in rejoined
    ), "a wrapped line was not re-joined"
    assert "distribution agreements in the Midwest region." in rejoined

    # Three prose paragraphs, each reconstructed from four or three wrapped
    # lines, plus the two bullets which stay separate blocks.
    paragraphs = S.segment(rejoined, min_words=8)
    assert len(paragraphs) == 5, paragraphs
    assert paragraphs[0].startswith("The board has asked management")
    assert paragraphs[0].endswith("Midwest region.")
    assert "\n" not in paragraphs[0]
    assert paragraphs[1].startswith("Our preliminary read")
    assert paragraphs[1].endswith("carried over from last year.")
    assert paragraphs[2].startswith("- The first candidate")
    assert paragraphs[3].startswith("- The third candidate")
    assert paragraphs[4].startswith("We recommend that the committee defer")

    # Raising the threshold drops the bullets and keeps the prose.
    assert len(S.segment(rejoined, min_words=12)) == 3


def test_hard_wrap_rejoining_does_not_merge_across_a_bullet() -> None:
    """A bullet starts a new block even when the line above is unterminated."""
    rejoined = C.rejoin_hard_wrapped(WRAPPED_MEMO)
    assert "narrow margin that depends heavily on the pricing assumptions" in rejoined
    assert "last year. - The first candidate" not in rejoined


def test_page_stamp_inside_a_wrapped_paragraph_is_healed() -> None:
    """A page stamp splitting a sentence is stripped and the halves re-merged.

    Page furniture lands mid-paragraph in page-image extractions. The stamp is
    removed and recorded, and the orphan merge in `to_paragraphs` puts the
    sentence back together, so the paragraph is not lost to the word-count
    filter as two fragments.
    """
    page = (
        "The board has asked management to prepare a view on the three acquisition\n"
        "candidates identified in the October screen, with particular attention to\n"
        "HIGHLY CONFIDENTIAL\n"
        "MCK-MAAG-1281663\n"
        "the implications for the specialty generics portfolio and for the existing\n"
        "distribution agreements in the Midwest region of the United States today.\n"
    )
    paragraphs = S.to_paragraphs(page, **{**DOC_KWARGS, "doc_type": "memo"})

    assert len(paragraphs) == 1, [p.text for p in paragraphs]
    para = paragraphs[0]
    assert "CONFIDENTIAL" not in para.text.upper()
    assert "MCK-MAAG" not in para.text
    assert "October screen, with particular attention to the implications" in para.text
    assert para.had_production_stamp is True


# --- Segmentation ------------------------------------------------------------


def test_segment_splits_on_blank_lines() -> None:
    text = f"{AUTHORED}\n\nWe will circulate the revised model to the committee on Monday.\n"
    assert S.segment(text) == [
        AUTHORED,
        "We will circulate the revised model to the committee on Monday.",
    ]


def test_segment_drops_short_fragments_and_table_debris() -> None:
    """Headings, lone words and table cells are not paragraphs."""
    text = (
        "SUMMARY\n"
        "\n"
        f"{AUTHORED}\n"
        "\n"
        "Jane\n"
        "\n"
        "2014\t1,204\t8.3%\n"
        "\n"
        "Revenue\n"
    )
    paragraphs = S.segment(text, min_words=8)
    assert paragraphs == [AUTHORED]


def test_segment_min_words_is_a_parameter() -> None:
    text = "Deal terms are final.\n\nWe signed yesterday.\n"
    assert S.segment(text, min_words=8) == []
    assert len(S.segment(text, min_words=3)) == 2


def test_segment_merges_orphan_continuations() -> None:
    """A stray blank line mid-sentence must not create two fragments."""
    text = (
        "The committee reviewed the revised pricing study and concluded that the\n"
        "\n"
        "assumptions carried over from last year are no longer defensible.\n"
    )
    paragraphs = S.segment(text, min_words=8)
    assert len(paragraphs) == 1
    assert paragraphs[0].endswith("no longer defensible.")
    assert "concluded that the assumptions carried over" in paragraphs[0]


def test_segment_does_not_merge_two_complete_paragraphs() -> None:
    """Merging is for orphans only; a finished sentence ends a paragraph."""
    text = f"{AUTHORED}\n\nThe committee will revisit the question in January next year.\n"
    assert len(S.segment(text, min_words=8)) == 2


def test_segment_does_not_merge_a_new_sentence_onto_an_orphan() -> None:
    """A capitalised opener is a new paragraph, not a continuation."""
    text = (
        "The committee reviewed the revised pricing study and concluded that\n"
        "\n"
        "Management will present a downside case at the January meeting instead.\n"
    )
    assert len(S.segment(text, min_words=8)) == 2


# --- OCR noise ---------------------------------------------------------------


def test_cleaner_survives_ocr_noise_without_correcting_it() -> None:
    """OCR errors are left alone; the cleaner must not crash on them.

    Correcting OCR is explicitly out of scope, and a spell-fixer would mangle
    product names. The requirement is only that the pipeline survives.
    """
    ocr = (
        "Ex. No. UPX0072                       1:20-cv-03010-APM\n"
        "REDACTED FOR PUBLIC FILING\n"
        "\n"
        "The Windovvs team confirmed that the default placement on goog1e.com "
        "drives roughly half of the query volume in that market segment.\n"
        "\n"
        "GOOG-DOJ-03515216\n"
    )
    result = C.clean(ocr)
    assert "Windovvs" in result.text, "OCR errors must not be corrected or dropped"
    assert "goog1e.com" in result.text
    assert "UPX0072" not in result.text
    assert "GOOG-DOJ" not in result.text
    assert "REDACTED" not in result.text.upper()
    assert result.had_production_stamp is True


@pytest.mark.parametrize(
    "text",
    [
        "l 1 I ; ~ ' | { } \\ / ^ ` l 1 I",
        "frgh mkln zxcv bqpd tkrs wvln mnbv ghjk",
        "a b c d e f g h i j k l m n o p",
        "%%%% ### @@@ $$$ &&& *** ((( ))) +++ ===",
    ],
)
def test_looks_like_garbage_condemns_character_soup(text: str) -> None:
    assert C.looks_like_garbage(text) is True


@pytest.mark.parametrize(
    "text",
    [
        AUTHORED,
        "The Windovvs team confirmed the default placement on goog1e.com this week.",
        "Q3 revenue of $4.5 million was up 12% against a plan of $4.0 million.",
        "Please review the attached model before the committee meets on Thursday.",
    ],
)
def test_looks_like_garbage_keeps_usable_text_including_ocr_errors(text: str) -> None:
    assert C.looks_like_garbage(text) is False


def test_cleaner_tolerates_empty_and_null_input() -> None:
    """Loaders hand back nulls; the shared cleaner must not be the crash site."""
    for value in ("", "   \n\n  ", None):
        result = C.clean(value)  # type: ignore[arg-type]
        assert result.text == ""
        assert result.had_production_stamp is False
    assert S.segment(None) == []  # type: ignore[arg-type]
    assert S.to_paragraphs("", **DOC_KWARGS) == []


# --- Near-duplicate hashing --------------------------------------------------


def test_near_duplicate_hash_collides_for_trivially_different_copies() -> None:
    """Drafts and forwards repeat the same wording with cosmetic differences."""
    base = "We expect to close the Hollister acquisition in the second quarter."
    variants = [
        base,
        base.upper(),
        "we expect to close the hollister acquisition in the second quarter",
        "We  expect   to close the Hollister\nacquisition in the second quarter.",
        "  We expect to close the Hollister acquisition in the second quarter!  ",
        "> We expect to close the Hollister acquisition in the second quarter.",
    ]
    hashes = {S.near_duplicate_hash(v) for v in variants}
    assert len(hashes) == 1, hashes


def test_near_duplicate_hash_differs_for_genuinely_different_text() -> None:
    """Numbers are kept: different figures are different facts, not formatting."""
    a = "We expect to close the Hollister acquisition in the second quarter."
    b = "We expect to close the Hollister acquisition in the third quarter."
    c = "Q3 revenue will miss the plan by $40 million."
    d = "Q3 revenue will miss the plan by $50 million."
    assert S.near_duplicate_hash(a) != S.near_duplicate_hash(b)
    assert S.near_duplicate_hash(c) != S.near_duplicate_hash(d)
    assert S.near_duplicate_hash(a) != S.near_duplicate_hash(c)


def test_drop_near_duplicates_keeps_the_first_copy() -> None:
    forwarded = f"From: a@example.com\nSubject: x\n\n{AUTHORED}\n"
    first = S.to_paragraphs(forwarded, **DOC_KWARGS)
    second = S.to_paragraphs(forwarded, **{**DOC_KWARGS, "doc_id": "mck-0002"})
    deduped = S.drop_near_duplicates(first + second)
    assert len(first) == 1
    assert len(deduped) == 1
    assert deduped[0].doc_id == "mck-0001"


# --- Paragraph construction --------------------------------------------------

MESSY_EMAIL = """\
Message
From: Jane Doe <jane.doe@mckinsey.com>
Sent: Friday, May 02, 2014 10:37 AM
To: John Smith <john.smith@example.com>
Cc: Engagement Team
Subject: RE: Q3 board materials

CONFIDENTIAL -- do not forward

The board asked us to model a downside case in which third-quarter revenue
misses the plan by forty million dollars, and to show the effect on the
covenant headroom under the revolving credit facility.

HIGHLY CONFIDENTIAL

Redacted has already briefed the audit committee chair informally, so the
number will not come as a surprise when the deck goes out on Thursday.

Thanks,
Jane
Jane Doe | Associate Partner
Tel: +1 212 555 0147

Sent from my iPhone

Jane Doe/McKinsey---05/02/2014 10:34:12 AM---From: John Smith
To: Jane Doe
Subject: Q3 board materials

Can you pull the covenant model before Thursday?

MCK-MAAG-1281663
"""


def test_to_paragraphs_on_a_messy_email_end_to_end() -> None:
    """The worked example: header, thread, signature and stamps all handled."""
    paragraphs = S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS)

    assert len(paragraphs) == 2, [p.text for p in paragraphs]

    body, briefing = paragraphs

    # The author-typed "CONFIDENTIAL -- do not forward" line is five words, so
    # it is not a paragraph in its own right, but its flag moves to the
    # paragraph it governs rather than being lost.
    assert body.has_author_marker is True

    # The body paragraph is re-joined from its wrapped lines.
    assert body.text.startswith("The board asked us to model a downside case")
    assert "covenant headroom under the revolving credit facility." in body.text
    assert "\n" not in body.text

    # The stand-alone HIGHLY CONFIDENTIAL stamp was stripped and recorded
    # against the paragraph it sat above.
    assert "CONFIDENTIAL" not in briefing.text.upper()
    assert briefing.had_production_stamp is True

    # The inline production token is gone; the sentence is not.
    assert "Redacted" not in briefing.text
    assert "briefed the audit committee chair informally" in briefing.text

    # Quoted thread, signature and Bates number are all absent.
    whole = " ".join(p.text for p in paragraphs)
    assert "Can you pull the covenant model" not in whole
    assert "MCK-MAAG" not in whole
    assert "Associate Partner" not in whole
    assert "Sent from my iPhone" not in whole


def test_to_paragraphs_fields_and_identity() -> None:
    paragraphs = S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS)

    for idx, p in enumerate(paragraphs):
        assert p.para_idx == idx, "para_idx must be contiguous after filtering"
        assert p.para_id == schema.make_para_id("mck-0001", idx)
        assert p.doc_id == "mck-0001"
        assert p.source == "ucsf_mckinsey"
        assert p.slice == "train"
        assert p.doc_type == "email"
        assert p.text_raw, "text_raw must be populated for the audit"
        assert p.label is None, "this module does not label"
        assert p.label_category is None
        assert p.label_source is None

    # text_raw keeps what text lost: that is what makes stripping auditable.
    briefing = paragraphs[-1]
    assert "Redacted" in briefing.text_raw
    assert "Redacted" not in briefing.text


def test_to_paragraphs_records_the_audit_trail_in_meta() -> None:
    paragraphs = S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS)
    briefing = paragraphs[-1]
    assert "redaction_token_title" in briefing.meta["clean_rules"]
    assert briefing.meta["near_dup_hash"] == S.near_duplicate_hash(briefing.text)
    assert "email_header_block" in briefing.meta["doc_structural_rules"]
    assert "lotus_notes_banner" in briefing.meta["doc_structural_rules"]


def test_stand_alone_marker_line_flags_the_paragraph_it_governs() -> None:
    """A marker line too short to be a paragraph still records its signal.

    Dropping the line without carrying the flag would lose exactly the cases
    the marker ablation exists to measure.
    """
    doc = f"CONFIDENTIAL -- do not forward\n\n{AUTHORED}\n"
    paragraphs = S.to_paragraphs(doc, **{**DOC_KWARGS, "doc_type": "memo"})
    assert len(paragraphs) == 1
    assert paragraphs[0].text == AUTHORED
    assert paragraphs[0].has_author_marker is True
    assert paragraphs[0].had_production_stamp is False


def test_stand_alone_stamp_line_flags_the_paragraph_it_governs() -> None:
    """The mirror case: a stripped page stamp is attributed, not discarded."""
    doc = f"HIGHLY CONFIDENTIAL\n\n{AUTHORED}\n"
    paragraphs = S.to_paragraphs(doc, **{**DOC_KWARGS, "doc_type": "memo"})
    assert len(paragraphs) == 1
    assert paragraphs[0].text == AUTHORED
    assert paragraphs[0].had_production_stamp is True
    assert paragraphs[0].has_author_marker is False
    assert "stamp_line_adjacent" in paragraphs[0].meta["clean_rules"]


def test_trailing_stamp_is_attributed_to_the_last_paragraph() -> None:
    """A footer stamp has no following paragraph, so it falls back to the last."""
    doc = f"{AUTHORED}\n\nCONFIDENTIAL\n"
    paragraphs = S.to_paragraphs(doc, **{**DOC_KWARGS, "doc_type": "memo"})
    assert len(paragraphs) == 1
    assert paragraphs[0].had_production_stamp is True


def test_cleaning_is_idempotent() -> None:
    """Re-cleaning changes nothing.

    Every model consumes the same cleaned text, and loaders may clean at more
    than one stage; a cleaner that keeps eating its own output would make the
    model comparison depend on how many times it ran.
    """
    once = C.clean(MESSY_EMAIL)
    twice = C.clean(once.text)
    assert twice.text == once.text
    assert C.clean(twice.text).text == once.text

    # Nothing is left to strip except the redaction placeholder, which the
    # bracketed rule re-recognises and rewrites to itself. That is correct --
    # the placeholder really does mark a production artifact -- and it is why
    # the text is stable rather than being eaten a layer at a time.
    assert {r.rule for r in twice.removals} <= {"redaction_bracketed"}


def test_to_paragraphs_merges_extra_meta() -> None:
    paragraphs = S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS, meta={"bates": "MCK-MAAG-1281663"})
    assert paragraphs[0].meta["bates"] == "MCK-MAAG-1281663"


# --- group_id ----------------------------------------------------------------


def test_group_id_defaults_to_the_document() -> None:
    """The document is the default leakage unit for real documents."""
    paragraphs = S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS)
    assert paragraphs
    assert all(p.group_id == "mck-0001" for p in paragraphs)


def test_group_id_can_be_the_company() -> None:
    """Where the leakage unit is the company, callers say so."""
    paragraphs = S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS, group_by="company")
    assert all(p.group_id == "mckinsey" for p in paragraphs)


def test_explicit_group_id_wins() -> None:
    paragraphs = S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS, group_id="template-17")
    assert all(p.group_id == "template-17" for p in paragraphs)


def test_group_id_is_never_silently_empty() -> None:
    """A null group_id would defeat the group-aware split, so it fails loudly."""
    with pytest.raises(ValueError, match="group_id"):
        S.to_paragraphs(MESSY_EMAIL, **{**DOC_KWARGS, "company_id": ""}, group_by="company")
    with pytest.raises(ValueError, match="group_by"):
        S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS, group_by="slide")


# --- Schema conformance ------------------------------------------------------


def test_to_paragraphs_output_passes_schema_validate() -> None:
    """The whole point of the schema: this must hold for every source."""
    paragraphs = S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS)
    paragraphs += S.to_paragraphs(
        WRAPPED_MEMO,
        **{**DOC_KWARGS, "doc_id": "mck-0002", "doc_type": "memo"},
    )
    paragraphs += S.to_paragraphs(
        f"Ex. No. UPX0072\nREDACTED FOR PUBLIC FILING\n\n{AUTHORED}\n",
        doc_id="upx-0072",
        source="exhibit_doj_google_2020",
        slice="test_real_internal",
        company_id="google",
        doc_type="email",
    )

    frame = schema.to_frame(paragraphs)
    schema.validate(frame)

    assert len(frame) == len(paragraphs)
    assert frame["group_id"].notna().all()
    assert frame["label"].isna().all(), "this module must not label"
    assert (frame["n_words"] >= S.MIN_PARAGRAPH_WORDS).all()
    assert frame["n_chars"].gt(0).all()


def test_schema_validate_catches_a_duplicate_para_id() -> None:
    """Guards the contiguous-index logic: two documents must not collide."""
    paragraphs = S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS)
    paragraphs += S.to_paragraphs(MESSY_EMAIL, **DOC_KWARGS)
    with pytest.raises(ValueError, match="duplicate para_id"):
        schema.validate(schema.to_frame(paragraphs))


def test_feature_extraction_actually_strips_the_placeholder() -> None:
    """The contract in this module is WIRED UP, not merely documented.

    `clean.py` states in three places that feature extraction must drop
    `[REDACTED]`, because only produced documents carry redactions. For most
    of the project's life nothing called the stripper: the token reached the
    vectoriser and `word__redacted` ranked 30 of 40,149 features at +0.4717
    (DECISIONS.md R-39). Testing `strip_redaction_placeholders` in isolation
    did not catch that -- the function worked, it just had no callers. This
    test asserts the wiring instead of the helper.
    """
    from safedoc.models.tfidf_lr import build_vectorizer

    texts = [
        f"We told {C.REDACTION_PLACEHOLDER} about the covenant headroom.",
        "The company reported revenue growth in the public filing.",
        f"{C.REDACTION_PLACEHOLDER} signed the agreement before the deadline.",
        "Ordinary public prose about the quarterly results and outlook.",
    ]
    names = build_vectorizer(min_df=1).fit(texts).get_feature_names_out()
    assert not [n for n in names if "redact" in n.lower()], (
        "the redaction placeholder reached the vectoriser; R-39 has regressed"
    )


def test_model_preprocessor_still_lowercases() -> None:
    """Supplying `preprocessor=` must not silently disable `lowercase=True`.

    scikit-learn's `build_preprocessor()` returns a supplied `preprocessor`
    unchanged, so wiring the placeholder strip in as one would have dropped
    the lowercasing that `tfidf_lr` documents as load-bearing ("CONFIDENTIAL"
    in a header and "confidential" mid-sentence must be one feature). That
    would have been a second, invisible change riding along with R-39.
    """
    from safedoc.models.tfidf_lr import build_vectorizer, model_preprocessor

    assert model_preprocessor("CONFIDENTIAL Memo") == "confidential memo"

    names = build_vectorizer(
        use_char_ngrams=False, min_df=1
    ).fit(["CONFIDENTIAL memo", "confidential note"]).get_feature_names_out()
    assert "confidential" in names
    assert "CONFIDENTIAL" not in names
