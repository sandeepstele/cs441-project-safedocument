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
"""

from __future__ import annotations

import re

#: Organisations that appear in exactly one collection, so naming one is
#: equivalent to naming the collection.
ORGANISATIONS: tuple[str, ...] = (
    "google", "alphabet", "youtube", "doubleclick", "admob", "adx",
    "microsoft", "msft", "bing", "activision", "xbox", "windows",
    "mckinsey", "purdue", "mallinckrodt", "rhodes",
    "apple", "amazon", "meta", "facebook", "yahoo", "mozilla", "firefox",
    "samsung", "verizon", "at&t", "motorola",
)

#: Product and programme names that function as collection identifiers.
PRODUCTS: tuple[str, ...] = (
    "oxycontin", "contin", "butrans", "hysingla", "exalgo",
    "chrome", "android", "pixel", "nexus", "gmail", "adwords", "adsense",
    "ad manager", "search ads", "shopping ads", "mada", "rsa",
    "call of duty", "game pass", "azure", "office 365",
)

_EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")
_URL = re.compile(r"\bhttps?://\S+|\bwww\.\S+\b")


def _alternation(words: tuple[str, ...]) -> re.Pattern[str]:
    ordered = sorted(words, key=len, reverse=True)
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
    out = _EMAIL.sub("[EMAIL]", str(text))
    out = _URL.sub("[URL]", out)
    out = _ORG_RE.sub("[ORG]", out)
    out = _PRODUCT_RE.sub("[PRODUCT]", out)
    if mask_people:
        out = _mask_person_names(out)
    return out


#: Honorific or salutation followed by a capitalised name.
_SALUTATION = re.compile(
    r"\b(Hi|Hey|Hello|Dear|Thanks|Thank you|Regards|Best|Cheers)\b[ ,]+([A-Z][a-z]{2,})\b"
)
#: "From: Jane Doe" style residue the header cut did not reach.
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
    """Attach the masked view as a new column, leaving `text` untouched."""
    out = df.copy()
    out[target_col] = out[source_col].astype(str).map(mask_entities)
    return out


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
