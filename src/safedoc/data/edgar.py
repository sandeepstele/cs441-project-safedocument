"""SEC EDGAR: the real public negative class.

Two distinct roles, separated BY COMPANY.

# why: SUPERSEDED (2026-12-09). This said the two slices were "deliberately
# drawn from different years so they cannot overlap". That is false in the
# data: every edgar_train filing is 2026, and edgar_test spans 2025 AND 2026,
# so the years overlap almost completely. `year_from=None` does not mean "an
# earlier period" -- it means no year filter, and EDGAR returns the newest
# filings, so both pulls landed in the same window. The claim was never
# implemented; nothing enforced a year split.
# why: the separation that DOES hold is by ticker, and it is sufficient on its
# own. Verified disjoint on the shards: train is AAPL, CVX, JNJ, KO, MRK,
# MSFT, PFE, PG, T, VZ, WMT, XOM; test is ADM, CL, COST, DE, FDX, KMB, LMT,
# LOW, RTX, SBUX, TGT, UPS. No ticker appears on both sides, so no company is
# scored by a model trained on its own filings. Checked independently by two
# sessions.
# why: the "outside any existing ML dataset" argument survives but rests on
# the DATES rather than on a split -- these are 2025-2026 filings and
# EDGAR-CORPUS stops earlier, so the test text postdates that corpus. That is
# a claim about the public record, not about how the two slices relate.

Training negatives and the real-public TEST slice both come from 2025-2026
filings; the test slice's companies are absent from training.

A caution that shapes the sampling. Risk-factor prose repeats across issuers
and years, so a naive pull produces hundreds of near-identical paragraphs
that would dominate the negative class and teach the model to recognise
filing boilerplate. Sample many companies and several section types, then
deduplicate.

A second caution shapes what else must be in the negative class. If every
negative is polished filing prose while every positive is terse internal
mail, both models learn register rather than confidentiality. EDGAR negatives
are therefore mixed with hand-labelled innocuous paragraphs from the internal
sources, not used alone.

The SEC asks clients to identify themselves with a real name and contact
email and to stay under ten requests per second.
https://www.sec.gov/os/accessing-edgar-data

Inputs, outputs, caller
-----------------------
Reads nothing on disk: it pulls from EDGAR over the network through
``edgartools``, with the identity taken from ``SEC_IDENTITY`` in ``.env``
(see :func:`safedoc.config.sec_identity`). Called by
``scripts/12_fetch_edgar.py``, which writes the paragraph records to
``data/processed/edgar_<slice>.parquet``. No manifest: unlike the UCSF and
exhibit corpora, this text is redistributable, so the parquet *is* the record.

Privacy and reuse posture, which differs from every other source here
---------------------------------------------------------------------
EDGAR filings were written to be published, and the SEC states that EDGAR
public filing content is free to access and reuse, so these paragraphs carry
no privacy constraint. **The rest of the corpus does.** The UCSF and exhibit
documents this slice is mixed with are real internal correspondence containing
real employees' names, emails and phone numbers; they stay off public
repositories, and only document IDs, offsets, labels and download scripts are
published. Any frame that joins EDGAR rows to internal rows inherits the
stricter rule.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from safedoc.config import sec_identity

#: Large, well-known issuers across sectors. Training and test draw from
#: DISJOINT halves of this list, so no company appears on both sides.
#
# why: the two lists are hand-split rather than randomly partitioned, and the
# split is what makes the real-public test slice honest. Risk-factor and MD&A
# prose repeats almost verbatim across a single issuer's filings and years, so
# a company appearing on both sides would put near-identical paragraphs in
# train and test. Keeping the halves disjoint is cheaper and more auditable
# than deduplicating after the fact.
# why: UNDOCUMENTED - why these forty tickers specifically (large caps across
# sectors is evident; the sector balance and the train/test assignment are
# not recorded anywhere).
TRAIN_TICKERS: tuple[str, ...] = (
    "AAPL", "MSFT", "JNJ", "PG", "KO", "WMT", "XOM", "CVX", "PFE", "MRK",
    "T", "VZ", "DIS", "NKE", "MCD", "CAT", "BA", "GE", "MMM", "HON",
)

TEST_TICKERS: tuple[str, ...] = (
    "COST", "TGT", "LOW", "SBUX", "UPS", "FDX", "DE", "LMT", "RTX", "ADM",
    "KMB", "CL", "GIS", "K", "SYY", "ETN", "EMR", "ITW", "PH", "ROK",
)

#: Sections worth pulling, and why each is here.
#:
#: Property names verified against edgartools 6.5.0's TenK class rather than
#: taken from documentation: the MD&A property is `management_discussion`,
#: not `mda`, and the wrong name fails silently because `getattr(obj,
#: section, None)` returns None and the section is simply skipped.
SECTIONS: tuple[str, ...] = (
    "risk_factors",            # Item 1A: long-form, but repeats across issuers
    "management_discussion",   # Item 7: discussion of results, the closest
                               # public analogue to an internal financial
                               # paragraph
    "business",                # Item 1: strategy and products, as published
)


@dataclass
class EdgarDocument:
    """One extracted section of one filing, before segmentation.

    Attributes:
        company: Ticker as requested, e.g. ``"AAPL"``. Carried into
            ``company_id``. Note that :func:`to_paragraphs` does not pass
            ``group_by="company"``, so the anti-leakage group stays the
            document; company-level separation is achieved instead by the
            disjoint :data:`TRAIN_TICKERS` / :data:`TEST_TICKERS` lists.
        cik: SEC central index key, for traceability back to the filer.
        form: Filing type, e.g. ``"10-K"``.
        filing_date: ISO date as EDGAR reports it. The year is what keeps the
            test slice at 2025-2026 and therefore later than EDGAR-CORPUS.
        section: The ``edgartools`` property the text came from, e.g.
            ``"risk_factors"``.
        text: The section's text, uncleaned.
    """

    company: str
    cik: str
    form: str
    filing_date: str
    section: str
    text: str


def _configure() -> None:
    """Set the identity edgartools sends on every request.

    Raises with instructions if SEC_IDENTITY is unset, rather than sending a
    placeholder: the SEC asks for a real contact, and inventing one would be
    both rude and against the spirit of the policy.
    """
    from edgar import set_identity

    set_identity(sec_identity())


def fetch_filings(
    tickers: tuple[str, ...],
    *,
    form: str = "10-K",
    limit_per_company: int = 1,
    sections: tuple[str, ...] = SECTIONS,
    year_from: int | None = None,
    rate_limit_seconds: float = 0.2,
) -> list[EdgarDocument]:
    """Pull section text for each ticker.

    `year_from` restricts to filings at or after a year, which is how the
    test slice is kept to 2025-2026 and therefore later than any published
    filing corpus.

    Args:
        tickers: Issuers to pull, normally :data:`TRAIN_TICKERS` or
            :data:`TEST_TICKERS`.
        form: Filing type passed to ``Company.get_filings``.
        limit_per_company: Filings to take per issuer, newest first.
        sections: ``edgartools`` section properties to read; see
            :data:`SECTIONS` for why the names are verified, not documented.
        year_from: Skip filings before this year. ``None`` takes any year.
        rate_limit_seconds: Sleep after each filing.

    Returns:
        One :class:`EdgarDocument` per ``(filing, section)`` that returned
        non-empty text. Issuers that raise are skipped with a printed note
        rather than aborting the pull.
    """
    # why: the 0.2 s sleep is paced against the SEC's published ceiling of 10
    # requests per second, which is per user across all machines and which the
    # SEC enforces by blocking IP addresses. One sleep per *filing* is not one
    # sleep per request -- edgartools issues several for a filing and does its
    # own rate limiting -- so this is a politeness floor on top of the
    # library's, not the thing that guarantees compliance. Losing EDGAR access
    # on a four-day deadline would cost the entire public negative class.
    # https://www.sec.gov/os/accessing-edgar-data
    _configure()
    from edgar import Company

    documents: list[EdgarDocument] = []
    for ticker in tickers:
        try:
            company = Company(ticker)
            filings = company.get_filings(form=form)
            taken = 0
            for filing in filings:
                if taken >= limit_per_company:
                    break
                date = str(getattr(filing, "filing_date", ""))
                if year_from and date[:4].isdigit() and int(date[:4]) < year_from:
                    continue
                obj = filing.obj()
                missing = [s for s in sections if not hasattr(obj, s)]
                if missing:
                    # Loud, not silent: a mistyped property name would
                    # otherwise just yield an empty corpus.
                    print(f"  {ticker}: {type(obj).__name__} has no "
                          f"{missing}; available: "
                          f"{[a for a in dir(obj) if not a.startswith('_')][:12]}")
                for section in sections:
                    text = getattr(obj, section, None)
                    if not text:
                        continue
                    documents.append(
                        EdgarDocument(
                            company=ticker,
                            cik=str(getattr(company, "cik", "")),
                            form=form,
                            filing_date=date,
                            section=section,
                            text=str(text),
                        )
                    )
                taken += 1
                time.sleep(rate_limit_seconds)
        except Exception as exc:  # noqa: BLE001 - one bad issuer must not stop the pull
            print(f"  {ticker}: skipped ({type(exc).__name__}: {str(exc)[:90]})")
    return documents


def to_paragraphs(documents: list[EdgarDocument], *, slice_name: str,
                  min_words: int = 8) -> list:
    """Segment EDGAR sections into schema-conformant Paragraph records.

    Every EDGAR paragraph is label 0 by construction: it is, definitionally,
    text the company published. That is exactly why this slice supports only
    a false-alarm rate and never a recall or an average precision.

    Args:
        documents: Output of :func:`fetch_filings`.
        slice_name: One of ``config.SLICES``; the caller decides whether this
            pull is training negatives or the ``test_real_public`` slice.
        min_words: Minimum words for a block to count as a paragraph. Matches
            ``segment.MIN_PARAGRAPH_WORDS`` so the public and internal slices
            are segmented on the same rule.

    Returns:
        :class:`safedoc.schema.Paragraph` records with ``label`` 0,
        ``label_source`` ``"public_by_construction"`` and
        ``label_confidence`` 1.0 -- the one place in the project where a label
        is asserted rather than annotated.

        The source value is deliberately NOT ``"rule"``, which means the
        keyword classifier and is refused on any test paragraph as circular.
        This label follows from provenance: the text was filed publicly with
        the SEC, so it is public because of where it came from, not because
        anything predicted its content.
    """
    # why: `is_email=False` is asserted rather than left to auto-detection.
    # A filing is never email, and segment's auto-detection only has to see a
    # line among the first twenty that begins `To:`, `Date:`, `Subject:` or
    # `Received:` (clean._HEADER_FIELD) to run the email surgery, which cuts
    # everything down to the blank line after that "header block". On a 10-K
    # section that would silently delete the opening paragraphs. Saying
    # `False` costs nothing and removes the failure mode.
    from safedoc.text import segment as S

    paragraphs = []
    for doc in documents:
        doc_id = f"edgar-{doc.company}-{doc.filing_date}-{doc.section}"
        records = S.to_paragraphs(
            doc.text,
            doc_id=doc_id,
            source="edgar",
            slice=slice_name,
            company_id=doc.company,
            doc_type=f"{doc.form}:{doc.section}",
            min_words=min_words,
            is_email=False,
        )
        for record in records:
            record.label = 0
            record.label_source = "public_by_construction"
            record.label_confidence = 1.0
        paragraphs.extend(records)
    return paragraphs
