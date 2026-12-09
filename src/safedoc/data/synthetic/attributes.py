"""The attribute grid: one randomly drawn configuration per document.

WHY an attribute grid rather than a class prompt
------------------------------------------------
A plain class prompt ("write a confidential memo") gives the model no reason to
vary anything but the surface wording, and the resulting corpus is narrow in a
way that is invisible until a real document arrives. Published comparisons of
LLM data generation report that prompts which *fix a randomly drawn set of
attributes* beat plain class-conditional prompts by roughly 5.8-9.9 accuracy
points downstream. The diversity has to come from somewhere, and the cheap,
label-safe place to put it is the prompt's conditioning - not the sampling
temperature, which buys diversity by trading away label accuracy.

So each document draws exactly one configuration from this grid, seeded from
`config.SEED` plus the document index, which makes the draw reproducible
independently of the order threads happen to finish in.

`confidential_share` deliberately includes a genuine 0.0 band: documents that
are entirely innocuous. Those, together with the per-document hard-negative
instructions, are what stop the model learning "sounds internal" instead of
"is confidential".
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from typing import Any

from safedoc.config import CONFIDENTIAL_CATEGORIES, SEED
from safedoc.data.synthetic.factsheets import INDUSTRIES

# --- Dimensions --------------------------------------------------------------

DOC_TYPES: tuple[str, ...] = (
    "email",
    "memo",
    "meeting_notes",
    "status_report",
    "slide_notes",
    "internal_faq",
    "board_update",
)

#: Held out of training entirely and used only in the synthetic test slice, so
#: the test slice contains at least one document type the model never saw. This
#: is a weak but cheap distribution-shift probe that costs us nothing to run.
TEST_ONLY_DOC_TYPES: tuple[str, ...] = ("internal_faq",)

TRAIN_DOC_TYPES: tuple[str, ...] = tuple(d for d in DOC_TYPES if d not in TEST_ONLY_DOC_TYPES)

DEPARTMENTS: tuple[str, ...] = (
    "finance",
    "legal",
    "sales",
    "engineering",
    "HR",
    "strategy",
    "operations",
)

SENIORITIES: tuple[str, ...] = ("IC", "manager", "director", "VP", "C-level")

TONES: tuple[str, ...] = ("terse", "formal", "chatty", "hedging")

#: (band name, inclusive paragraph-count bounds). The bands come from the run
#: plan; the weights keep the mean near 10 paragraphs so the bulk run lands on
#: the ~4,000-paragraph target without overshooting it. Published work finds
#: returns on synthetic volume flatten after roughly a thousand examples, so
#: overshooting costs money and buys nothing.
LENGTH_BANDS: dict[str, tuple[int, int]] = {
    "short": (6, 9),
    "medium": (10, 12),
    "long": (13, 15),
}
LENGTH_BAND_WEIGHTS: dict[str, float] = {"short": 0.40, "medium": 0.40, "long": 0.20}

FORMATTING_NOISE: tuple[str, ...] = ("none", "light", "heavy")
FORMATTING_NOISE_WEIGHTS: tuple[float, ...] = (0.45, 0.35, 0.20)

#: Candidate confidential shares. 0.0 appears often on purpose: those documents
#: are entirely innocuous and are the corpus's hard negatives at document scale.
CONFIDENTIAL_SHARES: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
CONFIDENTIAL_SHARE_WEIGHTS: tuple[float, ...] = (0.20, 0.10, 0.12, 0.14, 0.14, 0.12, 0.10, 0.08)

#: Which departments plausibly write about which category. Drawing the category
#: independently of the department produces documents nobody would write (an HR
#: IC reporting segment gross margin), and implausible prose is a confound we
#: can remove for free.
DEPARTMENT_CATEGORIES: dict[str, tuple[str, ...]] = {
    "finance": ("unreleased_financials", "deal_terms", "strategy_ma"),
    "legal": ("legal", "deal_terms", "strategy_ma"),
    "sales": ("deal_terms", "unreleased_financials", "product_ip"),
    "engineering": ("product_ip", "unreleased_financials"),
    "HR": ("personnel", "strategy_ma"),
    "strategy": ("strategy_ma", "unreleased_financials", "product_ip"),
    "operations": ("deal_terms", "product_ip", "personnel"),
}


# --- Record ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DocAttributes:
    """One drawn configuration. Frozen, so it can be hashed into a template id."""

    doc_type: str
    department: str
    seniority: str
    tone: str
    length_band: str
    n_paragraphs: int
    industry: str
    confidential_category: str
    confidential_share: float
    formatting_noise: str
    #: How many label=0 / label=1 paragraphs should carry an author-typed
    #: confidentiality banner. Balanced across labels on purpose - see
    #: `draw_banner_plan`.
    banners_on_negative: int
    banners_on_positive: int

    @property
    def template_id(self) -> str:
        """Stable id for the (doc_type, department, tone, ...) combination.

        Recorded in `meta` so a later audit can measure how often a template was
        reused and check that template reuse is not what a model is picking up.
        """
        payload = "|".join(
            str(x)
            for x in (
                self.doc_type,
                self.department,
                self.seniority,
                self.tone,
                self.length_band,
                self.confidential_category,
                self.formatting_noise,
            )
        )
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]

    @property
    def n_positive_target(self) -> int:
        """How many paragraphs should disclose a secret fact.

        Rounded, then clamped so a non-zero share always yields at least one
        positive and never yields an all-positive document (real internal
        documents are mostly innocuous, and so should ours be).
        """
        if self.confidential_share <= 0.0:
            return 0
        n = round(self.confidential_share * self.n_paragraphs)
        return max(1, min(self.n_paragraphs - 2, int(n)))

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["template_id"] = self.template_id
        d["n_positive_target"] = self.n_positive_target
        return d


# --- Sampling ----------------------------------------------------------------


def _weighted(rng: random.Random, options: tuple[Any, ...], weights: tuple[float, ...]) -> Any:
    return rng.choices(list(options), weights=list(weights), k=1)[0]


def draw_banner_plan(rng: random.Random, n_positive: int, n_negative: int) -> tuple[int, int]:
    """Decide how many banners land on each label.

    WHY: in one IBM study of internal documents that *all* carried an explicit
    confidentiality cue phrase, trusting the phrase alone gave only 57%
    precision. If every banner in our corpus sat on a positive, the word
    "confidential" would become a free giveaway and the measured accuracy would
    be about the banner, not the content. So we put banners on some negatives
    and leave them off some positives, and record what actually happened in
    `has_author_marker` for the marker ablation.
    """
    n_neg_banner = 0
    if n_negative > 0 and rng.random() < 0.30:
        n_neg_banner = rng.randint(1, min(2, n_negative))
    n_pos_banner = 0
    if n_positive > 0 and rng.random() < 0.45:
        n_pos_banner = rng.randint(1, min(2, n_positive))
    return n_neg_banner, n_pos_banner


def sample_attributes(
    seed: int,
    *,
    slice_name: str = "train",
    doc_type: str | None = None,
    doc_type_pool: tuple[str, ...] | None = None,
    length_band: str | None = None,
    confidential_share: float | None = None,
    industry: str | None = None,
) -> DocAttributes:
    """Draw one configuration.

    `seed` is the per-document seed (`config.SEED` mixed with the document
    index), so the draw is reproducible no matter which thread gets there first.
    `slice_name` restricts the doc-type pool: train documents never use the
    held-out type, test documents may.

    `industry` is normally passed in from the company whose fact sheet the
    document will use. Drawing it independently produced prompts that named two
    different sectors for one company, and implausible prose is a confound we
    can remove for free; the dimension still varies across documents because the
    companies do.
    """
    rng = random.Random(seed)

    pool = doc_type_pool or (DOC_TYPES if slice_name == "test_synthetic" else TRAIN_DOC_TYPES)
    doc_type = doc_type or rng.choice(list(pool))
    department = rng.choice(list(DEPARTMENTS))
    seniority = rng.choice(list(SENIORITIES))
    tone = rng.choice(list(TONES))

    band = length_band or _weighted(
        rng, tuple(LENGTH_BANDS), tuple(LENGTH_BAND_WEIGHTS[b] for b in LENGTH_BANDS)
    )
    lo, hi = LENGTH_BANDS[band]
    n_paragraphs = rng.randint(lo, hi)

    share = (
        confidential_share
        if confidential_share is not None
        else _weighted(rng, CONFIDENTIAL_SHARES, CONFIDENTIAL_SHARE_WEIGHTS)
    )
    category = rng.choice(list(DEPARTMENT_CATEGORIES.get(department, CONFIDENTIAL_CATEGORIES)))

    noise = _weighted(rng, FORMATTING_NOISE, FORMATTING_NOISE_WEIGHTS)

    n_pos = 0 if share <= 0 else max(1, min(n_paragraphs - 2, round(share * n_paragraphs)))
    n_neg_banner, n_pos_banner = draw_banner_plan(rng, n_pos, n_paragraphs - n_pos)

    return DocAttributes(
        doc_type=doc_type,
        department=department,
        seniority=seniority,
        tone=tone,
        length_band=band,
        n_paragraphs=n_paragraphs,
        industry=industry or rng.choice(list(INDUSTRIES)),
        confidential_category=category,
        confidential_share=float(share),
        formatting_noise=noise,
        banners_on_negative=n_neg_banner,
        banners_on_positive=n_pos_banner,
    )


def document_seed(base_seed: int, stage: str, index: int) -> int:
    """Derive a per-document seed from the global seed, the stage and the index."""
    key = f"{base_seed}:{stage}:{index}".encode()
    return int.from_bytes(hashlib.sha1(key).digest()[:8], "big")


# --- Prompt fragments --------------------------------------------------------

TONE_HINTS: dict[str, str] = {
    "terse": "Clipped sentences, few connectives, occasional fragments. No pleasantries.",
    "formal": "Complete sentences, measured register, no contractions.",
    "chatty": "Contractions, asides in parentheses, the odd first name with no surname.",
    "hedging": "Qualifiers throughout ('appears to', 'subject to confirmation', 'roughly').",
}

SENIORITY_HINTS: dict[str, str] = {
    "IC": "Writes about their own tickets and blockers; defers decisions upward.",
    "manager": "Writes about a team's throughput; chases other teams for inputs.",
    "director": "Writes about a function; references budget and headcount lines.",
    "VP": "Writes about outcomes and trade-offs; names peers by title.",
    "C-level": "Writes about position and risk; short, declarative, assumes context.",
}

NOISE_HINTS: dict[str, str] = {
    "none": "Clean prose. No headers, no quoted replies.",
    "light": (
        "Light noise: one paragraph may open with a header line such as 'From: ... Sent: ...', "
        "and one may end with a short sign-off."
    ),
    "heavy": (
        "Heavy noise: include a quoted reply chain with '>' markers in one paragraph, a mobile "
        "signature in another, a stray double space, and one paragraph that is a bulleted "
        "fragment list rather than prose."
    ),
}

DOC_TYPE_HINTS: dict[str, str] = {
    "email": "An internal email body: salutation, a few paragraphs, sign-off.",
    "memo": "An internal memo: subject line in the first paragraph, then numbered points.",
    "meeting_notes": "Notes taken live: attendees, decisions, actions with owners.",
    "status_report": "A weekly status report: progress, risks, next steps.",
    "slide_notes": "Speaker notes for a deck: one paragraph per slide, each starting 'Slide N -'.",
    "internal_faq": "An internal FAQ: each paragraph is a question followed by its answer.",
    "board_update": "A board update: position, performance, asks.",
}


#: Document types whose hints assume a running document ("Slide N -", "question
#: then answer") and so do not fit a batch of independent minimal pairs.
PAIR_DOC_TYPES: tuple[str, ...] = ("email", "memo", "meeting_notes", "status_report")


def render_attributes(attrs: DocAttributes, *, include_length: bool = True) -> str:
    """Render the drawn configuration as prompt text.

    `include_length` is off for minimal-pair batches, whose paragraph count is
    set by the number of pairs rather than by the length band.
    """
    lines = [
        f"DOCUMENT TYPE: {attrs.doc_type} - {DOC_TYPE_HINTS[attrs.doc_type]}",
        f"AUTHOR: a {attrs.seniority} in {attrs.department}. {SENIORITY_HINTS[attrs.seniority]}",
        f"TONE: {attrs.tone}. {TONE_HINTS[attrs.tone]}",
        f"SECTOR CONTEXT: {attrs.industry}",
        f"FORMATTING: {NOISE_HINTS[attrs.formatting_noise]}",
    ]
    if include_length:
        lines.append(f"LENGTH: exactly {attrs.n_paragraphs} paragraphs, 40-110 words each.")
    else:
        lines.append("LENGTH: 40-110 words per paragraph.")
    return "\n".join(lines)
