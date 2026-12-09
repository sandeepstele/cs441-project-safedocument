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

Produces / reads / who calls it
-------------------------------
Writes nothing. It is a pure sampler: `scripts/20_generate_synthetic.py` calls
`document_seed` + `sample_attributes` once per generation unit, and
`generate.build_document_prompt` / `build_pair_prompt` call `render_attributes`
to turn the draw into prompt text. The drawn configuration is persisted, in
full, inside `meta.attributes` of every paragraph row in
`data/processed/synthetic_{train,test}.parquet`, so the grid can be
cross-tabulated against labels after the fact.

Downstream use of the emitted fields
------------------------------------
- `template_id` is logged per paragraph and counted in the run manifest
  (`n_templates`). It is **not** a split key — see `DocAttributes.template_id`.
- `doc_type` becomes a top-level schema column and is cross-tabulated against
  the label in the run manifest; `internal_faq` is the held-out type.
- `confidential_share` / `n_positive_target` drive the disclosure plan in the
  prompt and the count checks in `generate.validate_document`.
- `banners_on_negative` / `banners_on_positive` are what make
  `has_author_marker` uninformative about the label, which is the premise of
  the marker ablation (`eval/shortcuts.py`) and was confirmed in
  `docs/DECISIONS.md` R-2 ("confidential" appears in 5.6% of positives and
  6.5% of negatives).
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from typing import Any

from safedoc.config import CONFIDENTIAL_CATEGORIES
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

        NOT a split key, and this is worth being explicit about because it is
        the one group-leakage route this design leaves open. Splits group on
        `group_id` only, which is the company (`factsheets.Company.group_id`).
        A template id is a hash of attribute values and carries no company, so
        the same configuration can and does appear on both sides of a split.
        That is tolerated rather than prevented: the leak is a shared *style
        recipe*, not a shared fact, and `n_templates` in the run manifest plus
        the per-template audit is how it is checked instead.

        Note the field list below excludes `industry`, `n_paragraphs` and the
        banner counts, so documents differing only in those share a template id.
        """
        # why: 10 hex chars (40 bits) is far more than the few thousand distinct
        # combinations this grid can produce; the id is an audit key, not a
        # security token, so a short readable prefix beats a full digest.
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
        # why: the `- 2` reserves at least two label-0 paragraphs in any document
        # that discloses anything, which is what `HARD_NEGATIVE_INSTRUCTION` in
        # `generate` then demands carry a non-confidential number. Without the
        # reserve a high-share draw could leave no room for those negatives and
        # "contains a number" would start predicting the label.
        return max(1, min(self.n_paragraphs - 2, int(n)))

    def as_dict(self) -> dict[str, Any]:
        """Flatten to a JSON-safe dict, with the two derived properties included.

        Returns:
            Every field of the dataclass plus `template_id` and
            `n_positive_target`. This is what lands in `meta.attributes` on each
            paragraph row and in the per-attempt record in
            `results/logs/generation_log.jsonl`, so the derived values are
            stored rather than recomputed — a later change to the clamp in
            `n_positive_target` must not silently rewrite what past runs asked
            the generator for.
        """
        d = asdict(self)
        d["template_id"] = self.template_id
        d["n_positive_target"] = self.n_positive_target
        return d


# --- Sampling ----------------------------------------------------------------


def _weighted(rng: random.Random, options: tuple[Any, ...], weights: tuple[float, ...]) -> Any:
    """Draw one of `options` with the given relative `weights`.

    Args:
        rng: the per-document `random.Random`, so the draw is reproducible.
        options: candidate values.
        weights: relative weights, same length and order as `options`.

    Returns:
        One element of `options`.
    """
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

    Args:
        rng: the per-document `random.Random`.
        n_positive: how many label-1 paragraphs the document will have.
        n_negative: how many label-0 paragraphs it will have.

    Returns:
        `(banners_on_negative, banners_on_positive)` — counts, not positions;
        the prompt places them (`generate._banner_instruction`) and the realised
        placement is read back off the text into `has_author_marker`.
    """
    n_neg_banner = 0
    # why: UNDOCUMENTED - the 0.30 / 0.45 split is not explained anywhere in
    # docs/. What it achieves is that a banner is only modestly more likely on a
    # positive than on a negative, so the marker stays weakly informative rather
    # than perfectly balanced or perfectly predictive; the *realised* balance is
    # what is reported (DECISIONS.md R-2: 5.6% of positives, 6.5% of negatives,
    # i.e. the measured marker ended up carrying no label information at all).
    # A reader changing these needs to know the target: was exact balance
    # intended, or a deliberate weak correlation?
    if n_negative > 0 and rng.random() < 0.30:
        # why: capped at 2 so a short document cannot turn into a wall of
        # banners, which would shift the register of the whole document rather
        # than add a single misleading cue.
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

    Args:
        seed: per-document seed, normally `document_seed(config.SEED, stage, i)`.
        slice_name: the `slice` column the paragraphs will carry. Only the exact
            string `"test_synthetic"` unlocks the held-out document type.
        doc_type: force a document type (used for nothing at present).
        doc_type_pool: restrict the pool — the pair batches pass
            `PAIR_DOC_TYPES`, since a minimal-pair batch is not a running
            document.
        length_band: force a band; pair batches pass `"short"` because their
            paragraph count comes from the number of pairs instead.
        confidential_share: force the share (unused by the current stages).
        industry: normally the company's own industry; see above.

    Returns:
        One frozen `DocAttributes`.
    """
    rng = random.Random(seed)

    # why: the comparison is against the exact slice name, so any other value -
    # including a typo - falls back to the train pool. That is the safe
    # direction: a mistake costs a missing test-only doc type, never a held-out
    # type leaking into training, which would silently void the
    # distribution-shift probe that TEST_ONLY_DOC_TYPES exists to run.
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

    # why: this repeats the clamp in `DocAttributes.n_positive_target` because
    # the banner plan has to be drawn before the dataclass exists (the counts are
    # fields of it). The two must stay in step - if they drift, the banner plan
    # is drawn against a different positive count than the prompt asks for.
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
    """Derive a per-document seed from the global seed, the stage and the index.

    Args:
        base_seed: `config.SEED` (441).
        stage: a run-stage tag such as `"bulk:doc"` or `"bulk:pair"`.
        index: the unit's index within the stage.

    Returns:
        A 64-bit seed, stable across runs and machines.

    # why: hashing rather than `base_seed + index` keeps the stages independent.
    # Adding the index would make `bulk` document 20 and `test` document 20 draw
    # the same configuration, and including the stage name means re-running one
    # stage cannot shift the draws of another. The draw must not depend on which
    # worker thread finishes first, which is why the seed is derived from the
    # index rather than from a shared RNG.
    """
    key = f"{base_seed}:{stage}:{index}".encode()
    # why: 8 bytes, because `random.Random` accepts an arbitrarily large int but
    # 64 bits is already far more entropy than a few hundred documents need.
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

    Args:
        attrs: the drawn configuration.
        include_length: whether to state an exact paragraph count.

    Returns:
        Prompt text, one `KEY: value` line per dimension. Interpolated into the
        user prompt by `generate.build_document_prompt` / `build_pair_prompt`.
    """
    lines = [
        f"DOCUMENT TYPE: {attrs.doc_type} - {DOC_TYPE_HINTS[attrs.doc_type]}",
        f"AUTHOR: a {attrs.seniority} in {attrs.department}. {SENIORITY_HINTS[attrs.seniority]}",
        f"TONE: {attrs.tone}. {TONE_HINTS[attrs.tone]}",
        f"SECTOR CONTEXT: {attrs.industry}",
        f"FORMATTING: {NOISE_HINTS[attrs.formatting_noise]}",
    ]
    # why: the 40-110 word band asked for here is much tighter than the 12-200
    # words `generate.validate_document` will actually accept. The prompt aims at
    # the register of a real internal paragraph; the validator only rejects text
    # too short to judge or long enough to be several paragraphs, so an
    # off-target length is kept rather than paid for with a retry.
    if include_length:
        lines.append(f"LENGTH: exactly {attrs.n_paragraphs} paragraphs, 40-110 words each.")
    else:
        lines.append("LENGTH: 40-110 words per paragraph.")
    return "\n".join(lines)
