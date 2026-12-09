"""SEC EDGAR: the real public negative class.

Two distinct roles, deliberately drawn from different years so they cannot
overlap.

Training negatives come from any period. The real-public TEST slice comes
from 2025-2026 filings by companies absent from training, which keeps it
later than EDGAR-CORPUS covers and therefore outside any existing ML dataset.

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
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from safedoc.config import sec_identity

#: Large, well-known issuers across sectors. Training and test draw from
#: DISJOINT halves of this list, so no company appears on both sides.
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
    """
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
    """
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
            record.label_source = "rule"
            record.label_confidence = 1.0
        paragraphs.extend(records)
    return paragraphs
