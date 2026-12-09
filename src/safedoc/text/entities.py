"""Masking the entity vocabulary that identifies a document's source.

A pre-freeze source probe on the real corpus separated exhibits from UCSF
documents at AUC 0.973. The features doing the work were not OCR artifacts or
litigation stamps -- those had already been stripped -- but ordinary topical
vocabulary: `google`, `mckinsey`, `purdue`, `opioid`, `adx`, and the first
names of frequent correspondents.

That matters because source predicts label in this project by construction.
A classifier that learns "this paragraph mentions Google" has learned which
collection a paragraph came from, and since the collections differ in their
positive rate it can score well without learning anything about
confidentiality at all.

Masking is not a complete fix -- register and subject matter leak through
whatever we do -- but it removes the largest and most mechanical part of the
leak, and the probe can be re-run afterwards to measure what remains.

The masked view is a separate column, not a replacement. The report compares
models trained on both, and the unmasked view stays available because in real
deployment a user's own documents do name their own company.

What this module is used to TEST, and the result it produced
------------------------------------------------------------
It exists to answer one question: *do the exhibit and UCSF slices differ by
subject matter, or by collection artifacts?* The answer, measured pre-freeze
and recorded as R-1/U-1 in ``docs/DECISIONS.md``:

====================================  =======
probe                                 AUC
====================================  =======
exhibit vs UCSF, raw text             0.973
exhibit vs UCSF, entities masked      0.965
====================================  =======

**Masking organisations, products, emails, URLs and formulaic person names
removed only 0.008 of AUC.** The features doing the work before masking were
``google``, ``mckinsey``, ``purdue``, ``opioid``, ``adx``; after masking they
were ``revenue``, ``ad``, ``search``, ``competition``. So the slices are
separable by *what they are about*, not by stamps or OCR damage -- the stamps
had already been stripped by ``safedoc.text.clean``, and a second measurement
in the same audit found the OCR-noise proxy near-identical across slices
(intra-word spaces per 100 tokens: 1.705 for the 2020 exhibits against 1.724
for UCSF McKinsey).

Three consequences, all adopted. The probe AUC is reported beside the headline
number. The masked view stays a *declared ablation* and never a silent
default. And the headline is read as a within-exhibit measurement, which is
what it is: its positives and negatives come from the same documents, the same
companies and the same text pipeline, so the confound bounds *generalisation*
rather than invalidating the headline.

A negative result that cost the project nothing to act on: because text
quality turned out not to be a confound, the planned restriction to
born-digital text was dropped, which would have cost test positives to remove
a problem that was not there.

Callers
-------
``scripts/56_shortcut_battery.py`` imports :func:`add_masked_column` and runs
the source probe twice -- once on ``text``, once on ``text_masked`` -- writing
both arms to ``results/tables/source_probe.csv``.

Note that :func:`safedoc.eval.shortcuts.source_probe` has no masked arm of its
own; the caller builds the masked view with this module and passes it in.

Privacy
-------
The person-name and email masking here is **not** a PII scrubber and must not
be relied on as one: it is deliberately conservative (see
:func:`_mask_person_names`), it covers only formulaic positions, and its
purpose is removing a source cue. The underlying corpus contains real
employees' names, work email addresses and phone numbers; it stays off public
repositories, never goes into a hosted-API prompt, and only document IDs,
offsets, labels and download scripts are published -- never bulk text, masked
or otherwise.
"""

from __future__ import annotations

import re

# why: CLOSED by measurement. This note previously recorded that the masked
# probe AUC 0.965 quoted in DECISIONS.md R-1 had no code path behind it.
# scripts/56_shortcut_battery.py now runs both arms and writes
# results/tables/source_probe.csv. Measured: raw 0.969, masked 0.960, drop
# 0.0095 -- against the 0.008 that was claimed, so R-1's conclusion survives
# and now has provenance.
#
# why: SUPERSEDED - 0.965 (masked) and 0.973 (raw) must not be re-quoted. The
# raw figure moved for a substantive reason: the old row pointed the probe at
# `source`, which holds five values, and source_probe predicts `y == y[0]`,
# making it a one-vs-rest probe against whichever source sat at row 0. The
# reported arms pass an explicit binary `corpus` column instead.
#
# why: the masked residual is NOT subject matter alone. The surviving
# discriminative features are `ravi`, `arnie`, `rob` -- person names this
# module does not catch (see _mask_person_names, deliberately conservative).
# So read the 0.960 as subject matter PLUS unmasked personal names, which is
# what R-1 and the report now say.

#: Organisations that appear in exactly one collection, so naming one is
#: equivalent to naming the collection.
#
# why: the list is hand-enumerated and one-sided on purpose. It contains the
# companies that appear in exactly ONE of the two slices (Google/Alphabet and
# Microsoft/Activision in the exhibits; McKinsey, Purdue, Mallinckrodt in
# UCSF), plus the third parties whose documents those productions swept in
# (Apple, Samsung, Verizon, Mozilla...). Naming one of these is therefore
# equivalent to naming the collection, which is what the probe keys on. A
# general NER model was not used because it would also mask organisations
# that carry no source information, and masking more than necessary would
# understate how much of the AUC the entity vocabulary accounts for.
ORGANISATIONS: tuple[str, ...] = (
    "google", "alphabet", "youtube", "doubleclick", "admob", "adx",
    "microsoft", "msft", "bing", "activision", "xbox", "windows",
    "mckinsey", "purdue", "mallinckrodt", "rhodes",
    "apple", "amazon", "meta", "facebook", "yahoo", "mozilla", "firefox",
    "samsung", "verizon", "at&t", "motorola",
)

#: Product and programme names that function as collection identifiers.
#
# why: products are listed separately from organisations, and masked with
# their own placeholder, because a product name is a stronger collection
# identifier than a company name and a weaker one than it looks: "oxycontin"
# appears only in UCSF and "adx" only in the ad-tech exhibits, so either
# predicts the slice outright, while neither is a company anyone would think
# to anonymise. The pre-freeze probe's top features included `adx` and
# `opioid` for exactly this reason.
PRODUCTS: tuple[str, ...] = (
    "oxycontin", "contin", "butrans", "hysingla", "exalgo",
    "chrome", "android", "pixel", "nexus", "gmail", "adwords", "adsense",
    "ad manager", "search ads", "shopping ads", "mada", "rsa",
    "call of duty", "game pass", "azure", "office 365",
)

#: Email addresses. Masked because the domain names the collection outright
#: ("@google.com" in the exhibits, "@mallinckrodt.com" in UCSF) and because
#: frequent correspondents' addresses are among the features a lexical probe
#: latches onto.
_EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")
#: URLs. Masked for the same reason: an internal link ("go/adx-pricing") or an
#: archive provenance URL identifies the source, not the subject.
_URL = re.compile(r"\bhttps?://\S+|\bwww\.\S+\b")


def _alternation(words: tuple[str, ...]) -> re.Pattern[str]:
    """Compile a word list into one case-insensitive whole-word alternation.

    Args:
        words: Literal phrases. Treated as literals -- regex metacharacters
            are escaped, which is why ``at&t`` and ``form 8-k`` can be listed
            as-is.

    Returns:
        A compiled pattern matching any of them, not inside a longer word.
    """
    # why: sorted LONGEST FIRST because Python's alternation is first-match,
    # not longest-match. With "mckinsey" before "mckinsey & company", the
    # longer phrase would only ever match its own prefix and leave "& company"
    # stranded next to the placeholder. Same for "ad manager" against "ad",
    # and "form 10-k" against "10-k" in RELEASE_CHANNELS.
    ordered = sorted(words, key=len, reverse=True)
    # why: `(?<!\w)` / `(?!\w)` rather than `\b`, because several entries end
    # or begin with a non-word character -- "at&t", "8-k", "form 8-k". `\b`
    # placed next to one of those asserts the opposite of what is intended
    # and the entry silently never matches.
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(w) for w in ordered) + r")(?!\w)",
                      re.IGNORECASE)


_ORG_RE = _alternation(ORGANISATIONS)
_PRODUCT_RE = _alternation(PRODUCTS)


def mask_entities(text: str, *, mask_people: bool = True) -> str:
    """Replace source-identifying entities with type placeholders.

    Placeholders keep the sentence grammatical and keep the *fact* that an
    organisation was named, which is sometimes part of what makes a paragraph
    confidential ("we are acquiring [ORG]"). Only the identity is removed.
    """
    # why: the ORDER of these four substitutions matters. Emails and URLs go
    # first because they CONTAIN the organisation names ("sundar@google.com",
    # "www.mckinsey.com"); masking organisations first would leave
    # "sundar@[ORG].com", which still identifies the collection and no longer
    # matches the email pattern.
    out = _EMAIL.sub("[EMAIL]", str(text))
    out = _URL.sub("[URL]", out)
    out = _ORG_RE.sub("[ORG]", out)
    out = _PRODUCT_RE.sub("[PRODUCT]", out)
    if mask_people:
        out = _mask_person_names(out)
    return out


#: Honorific or salutation followed by a capitalised name, e.g. "Hi Jeff,",
#: "Thanks Sundar". These two positions are where person names are FORMULAIC,
#: which is what makes a regex defensible here: the name is identifiable from
#: its syntactic slot rather than from a model's guess about capitalisation.
#:
# why: `[A-Z][a-z]{2,}` accepts a capitalised word of three or more letters,
# so it deliberately errs towards masking: it misses two-letter names ("Hi
# Al") and it DOES mask collective salutations ("Hi Team", "Thanks All"),
# which are not people. That over-reach is harmless for the probe -- those
# words carry no source information either way -- and it is cheaper than the
# alternative, which is general name recognition (see _mask_person_names).
_SALUTATION = re.compile(
    r"\b(Hi|Hey|Hello|Dear|Thanks|Thank you|Regards|Best|Cheers)\b[ ,]+([A-Z][a-z]{2,})\b"
)
#: "From: Jane Doe" style residue the header cut did not reach.
#
# why: this pattern exists because the header cut is not complete on exhibit
# text. `clean._cut_email_headers` removes the block at the TOP of a document,
# but exhibit furniture (sticker, Bates, case caption) pushes the block down
# and `clean.INLINE_HEADER_RESIDUE` catches only a full From:/Sent: sequence;
# a lone "From: Jane Doe" survives into a paragraph. Such residue is where
# frequent correspondents' names concentrate, which is precisely what a
# frequency probe keys on.
# why: up to three capitalised words, because the observed residue runs from
# "From: Jeff" through "From: Jane Doe" to a first-middle-last form; allowing
# more would start swallowing the sentence after a colon.
_NAME_AFTER_FIELD = re.compile(r"\b(From|To|Cc|Bcc|Sent by)\s*:\s*([A-Z][a-z]+(?: [A-Z][a-z]+){0,2})")


def _mask_person_names(text: str) -> str:
    """Mask the person names a frequency probe would latch onto.

    Deliberately conservative: it masks names in the positions where they are
    formulaic (salutations, header residue) rather than attempting general
    name recognition, which at this corpus size would remove ordinary
    capitalised words and damage the text.
    """
    out = _SALUTATION.sub(lambda m: f"{m.group(1)} [NAME]", text)
    out = _NAME_AFTER_FIELD.sub(lambda m: f"{m.group(1)}: [NAME]", out)
    return out


def add_masked_column(df, *, source_col: str = "text", target_col: str = "text_masked"):
    """Attach the masked view as a new column, leaving `text` untouched.

    Args:
        df: Any frame with a text column; not validated against the paragraph
            schema, since the masked column is an analysis artifact rather
            than a schema column.
        source_col: Column to read.
        target_col: Column to write.

    Returns:
        A copy of ``df`` with ``target_col`` added. The input is not mutated,
        and ``source_col`` is never overwritten -- the unmasked view has to
        stay available, because a real user's documents do name their own
        company and the masked view is a declared ablation, not the default.
    """
    out = df.copy()
    out[target_col] = out[source_col].astype(str).map(mask_entities)
    return out


# why: MEASURED SHORTCUT, and the largest one in the synthetic corpus. In
# 4,053 generated training paragraphs "press release" appears in 8.1% of
# negatives and 0.0% of positives, "Form 8-K" 3.8% against 0.0%, "as we
# announced" 2.3% against 0.0%, "as disclosed" 1.3% against 0.0%. A lexical
# model reaches average precision 1.000 on the held-out synthetic slice, and
# this list is how we test whether that is why. (Note the outcome, recorded as
# R-2 in docs/DECISIONS.md: masking these phrases changed NOTHING -- nor did
# masking dates, nor every number in the corpus. Average precision stayed at
# 1.000, so the synthetic classes differ in how the generator writes them, not
# in any strippable token. The list stays because that negative result is only
# interpretable if the masking can be re-run.)
#: Phrases naming the channel through which a fact was released.
#:
#: These are the synthetic corpus's single largest shortcut, measured rather
#: than suspected. In 4,053 generated training paragraphs, "press release"
#: appears in 8.1% of negatives and 0.0% of positives; "Form 8-K" 3.8% against
#: 0.0%; "as we announced" 2.3% against 0.0%; "as disclosed" 1.3% against
#: 0.0%. A lexical model therefore reaches average precision 1.000 on the
#: held-out synthetic slice by learning "cites a release channel, therefore
#: already public".
#:
#: The cue is an artifact of how the data was generated. A real internal
#: document does not usually cite the press release that made a fact public;
#: it simply discusses the fact. So a model leaning on this cue has learned
#: something that will not transfer, and masking these phrases is how we find
#: out how much of the synthetic score depended on it.
RELEASE_CHANNELS: tuple[str, ...] = (
    "press release", "news release", "trade-press briefing", "trade press briefing",
    "form 8-k", "form 10-k", "form 10-q", "8-k", "10-k", "10-q",
    "annual report", "quarterly report", "earnings release", "earnings call",
    "as we announced", "as announced", "as disclosed", "as released",
    "previously released", "previously announced", "already public",
    "publicly filed", "public filing", "per our", "blog post", "published on",
    "release dated", "dated",
)

_RELEASE_RE = _alternation(RELEASE_CHANNELS)


def mask_release_channels(text: str, placeholder: str = "[RELEASE]") -> str:
    """Mask phrases naming how a fact became public.

    Used for a declared ablation, never as a silent default: in real
    deployment the phrase "as we announced last Tuesday" IS legitimate
    evidence that a paragraph is not confidential, and the labelling guideline
    says so (rule 1). The ablation separates "the model learned release
    status" from "the model learned our generator's citation habit".
    """
    return _RELEASE_RE.sub(placeholder, str(text))
