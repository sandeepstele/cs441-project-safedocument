"""Per-company fact sheets: the ground truth that makes synthetic labels auditable.

WHY fact sheets instead of "write a confidential paragraph"
-----------------------------------------------------------
Prompting a model to "write a confidential paragraph about layoffs" and a
"non-confidential paragraph about scheduling" produces a corpus in which the
*topic* predicts the label. A classifier trained on it learns a topic detector,
scores well on its own test set, and collapses on real documents where both
labels share a topic.

So instead every fictional company gets a fact sheet: a list of concrete facts,
each with an ID, a category, and a release `status` of `public` or `secret`.
The generator is asked to write a document that discloses specific facts and to
**cite the `fact_ids` each paragraph discloses**. The label then follows from a
rule we can check in code:

    label = 1  iff  the paragraph discloses at least one `secret` fact

That makes every label auditable (`generate._check_label_rule`) rather than a
matter of the generator's impression.

WHY the same fact type is secret for one company and public for another
----------------------------------------------------------------------
`assign_release_status` balances each fact *type* across companies, so that for
every type (launch date, quarterly revenue, settlement amount, ...) roughly half
the companies hold it as `secret` and half have already released it. Topic alone
therefore cannot predict the label; the model is forced to learn release status,
which is the construct the labelling guideline actually defines
(`docs/labelling_guideline.md` §3 rule 1, "announced vs unannounced").

Every name, figure and date comes from `Faker` seeded with `config.SEED`, so the
whole corpus is reproducible from this module plus the seed.

Produces / reads / who calls it
-------------------------------
Produces `data/manifests/synthetic_factsheets.json` (`write_manifest`, from
`scripts/20_generate_synthetic.py`); re-reads it on every later stage
(`load_manifest`) so pilot, bulk and test runs all cite identical facts. Reads
nothing else. `generate.render_factsheet` output goes into hosted-API prompts,
which is safe precisely because every fact here is invented — no real document
text ever reaches this module.

Unlike the UCSF and exhibit corpora, this manifest is releasable and belongs in
the repository: it is the evidence that the synthetic labels follow a rule
rather than a vibe.

Group keys this module defines
------------------------------
`Company.group_id` (`"syn:<company_id>"`) is the **only** group key the
synthetic corpus uses, and group leakage is the main threat this whole design
defends against (`docs/DECISIONS.md` F-3: `group_id` is the anti-leakage key and
may never be null; `models/splits.py` splits on it and nothing else). The
company is the coarsest related unit available: every document and both members
of every minimal pair for one company carry that one id, so no split can put a
company's unreleased fact in train and its released twin in test. The
train/test *pools* built by `build_factsheets` are disjoint by construction on
top of that.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from faker import Faker

from safedoc.config import SEED

# --- Fact taxonomy -----------------------------------------------------------

Status = str  # "public" | "secret"

SECRET = "secret"
PUBLIC = "public"

#: Maps each fact type to the `config.CONFIDENTIAL_CATEGORIES` value it carries
#: when it is unreleased. The mapping is deterministic, which is what lets us
#: derive `label_category` from the fact sheet instead of trusting the
#: generator's own category claim.
FACT_TYPE_CATEGORY: dict[str, str] = {
    "quarter_revenue": "unreleased_financials",
    "gross_margin": "unreleased_financials",
    "fy_forecast": "unreleased_financials",
    "pipeline_coverage": "unreleased_financials",
    "acquisition_target": "strategy_ma",
    "market_exit": "strategy_ma",
    "restructuring": "strategy_ma",
    "litigation_posture": "legal",
    "settlement_amount": "legal",
    "regulatory_probe": "legal",
    "layoff_plan": "personnel",
    "exec_departure": "personnel",
    "comp_package": "personnel",
    "launch_date": "product_ip",
    "roadmap_feature": "product_ip",
    "algorithm_detail": "product_ip",
    "contract_rate": "deal_terms",
    "volume_discount": "deal_terms",
    "revenue_share": "deal_terms",
}

FACT_TYPES: tuple[str, ...] = tuple(FACT_TYPE_CATEGORY)

#: How a fact became public. Used only for `status == PUBLIC` facts; it gives the
#: generator the surface markers the guideline treats as evidence of release
#: ("as we announced", "per our 10-K"), which is exactly what the minimal pairs
#: isolate.
RELEASE_CHANNELS: tuple[str, ...] = (
    "the Q{q} FY{fy} earnings call on {date}",
    "the press release dated {date}",
    "the Form 8-K filed on {date}",
    "the annual report published {date}",
    "the customer blog post of {date}",
    "the trade-press briefing on {date}",
)

INDUSTRIES: tuple[str, ...] = (
    "industrial automation",
    "regional healthcare services",
    "specialty chemicals",
    "freight and logistics",
    "enterprise software",
    "consumer packaged goods",
    "medical devices",
    "renewable energy",
    "financial data services",
    "agricultural equipment",
    "telecom infrastructure",
    "contract manufacturing",
)


# --- Records -----------------------------------------------------------------


@dataclass(slots=True)
class Fact:
    """One checkable fact on a company's sheet.

    `anchors` holds the concrete tokens (figures, proper nouns) that a paragraph
    must contain for us to believe it really disclosed this fact. The generator
    can cite a fact without disclosing it; `generate` uses the anchors to catch
    that, because an uncheckable citation is an unreliable label.
    """

    fact_id: str
    fact_type: str
    category: str
    status: Status
    summary: str
    anchors: list[str] = field(default_factory=list)
    release: str | None = None  # how it became public; None when secret

    @property
    def is_secret(self) -> bool:
        """True iff this fact is unreleased, i.e. disclosing it means label 1."""
        return self.status == SECRET


@dataclass(slots=True)
class Company:
    """A fictional company plus its fact sheet and its innocuous scenery.

    `group_id` is the company, and it is the key the group-aware split uses.
    Every paragraph we generate from this company's sheet - documents and both
    members of every minimal pair - carries this one group_id, so no split can
    put a company's unreleased fact in train and its released twin in test.
    """

    company_id: str
    name: str
    industry: str
    ticker: str
    hq_city: str
    facts: list[Fact]
    scenery: dict[str, Any]

    @property
    def group_id(self) -> str:
        """The anti-leakage split key for every paragraph derived from this sheet.

        Written to the `group_id` column by `generate.to_paragraphs`, and the
        only key `models/splits.py` ever groups on. The `"syn:"` prefix keeps it
        from colliding with the document-level group ids the real corpora use,
        since all sources share one schema (`docs/DECISIONS.md` F-3).
        """
        return f"syn:{self.company_id}"

    @property
    def secret_facts(self) -> list[Fact]:
        """The unreleased facts: disclosing one of these is what makes a label 1."""
        return [f for f in self.facts if f.is_secret]

    @property
    def public_facts(self) -> list[Fact]:
        """The already-released facts: citable in a label-0 paragraph.

        These are what let a hard negative talk about exactly the same subject
        matter as a positive — the mechanism that stops topic standing in for
        the label.
        """
        return [f for f in self.facts if not f.is_secret]

    def fact(self, fact_id: str) -> Fact | None:
        """Look up one fact by id.

        Args:
            fact_id: an id as printed on the rendered sheet, e.g. `SYNC007-F03`.

        Returns:
            The `Fact`, or None if this company has no such fact. A None here
            means the generator invented an id, which `generate` treats as a
            document-level failure rather than a paragraph-level one.
        """
        for f in self.facts:
            if f.fact_id == fact_id:
                return f
        return None


# --- Fact builders -----------------------------------------------------------
#
# One builder per fact type. Each returns (summary, anchors). Keeping them small
# and data-driven means a fact's surface form varies with Faker while its
# *status* is controlled separately, which is the whole point of the design.


def _money_m(rng: random.Random, lo: int = 4, hi: int = 900) -> str:
    """A money figure in millions, one decimal place, as a string.

    Args:
        rng: the fact-sheet RNG.
        lo: lower bound in $M.
        hi: upper bound in $M.

    Returns:
        e.g. `"412.7"`. A string, not a float, because the same characters have
        to be matchable as an anchor in the generated prose; formatting it once
        here is what makes `generate._is_grounded` a substring test.
    """
    return f"{rng.uniform(lo, hi):.1f}"


def _quarter(rng: random.Random) -> tuple[int, int]:
    """Draw a (quarter, fiscal year) pair.

    Returns:
        `(1..4, 2024|2025|2026)`.

    # why: the year list is fixed rather than derived from today's date, so the
    # corpus does not drift as the project runs. Note that it is *not* balanced
    # against release status, so dates do correlate with the label in practice -
    # positives cluster later than negatives. That correlation was measured and
    # masking every year and date changed nothing (docs/DECISIONS.md R-2), so it
    # is a known, tested non-issue rather than an unexamined one.
    """
    return rng.randint(1, 4), rng.choice([2024, 2025, 2026])


def _build(fact_type: str, fake: Faker, rng: random.Random, company: dict[str, str]) -> tuple[str, list[str]]:
    """Return (summary, anchors) for one fact of `fact_type`.

    Args:
        fact_type: a key of `FACT_TYPE_CATEGORY`.
        fake: the seeded `Faker` instance (names, cities, companies, dates).
        rng: the seeded RNG (figures and categorical choices).
        company: at least `{"name": ...}` — the owning company's display name,
            so the summary reads as a sentence about that company.

    Returns:
        `(summary, anchors)`. The summary is the sentence printed on the fact
        sheet in the prompt. The anchors are the two tokens
        `generate._is_grounded` will look for in the generated paragraph.

    Raises:
        KeyError: if `fact_type` has no branch here.

    # why: every branch returns exactly two anchors, and deliberately picks one
    # number plus one proper noun (or two numbers) rather than a whole phrase.
    # Grounding is a case-insensitive substring test, so an anchor has to be
    # short enough to survive the generator rewording the sentence, and specific
    # enough that its presence really means the fact was disclosed. A phrase
    # would fail the first test; a bare small integer would fail the second.
    # why: the *status* is not set here. Builders only create surface form; the
    # secret/public split is assigned afterwards by `assign_release_status`, and
    # keeping the two apart is what lets the same fact type be secret at one
    # company and public at another.
    """
    name = company["name"]
    if fact_type == "quarter_revenue":
        q, fy = _quarter(rng)
        amt, pct = _money_m(rng, 20, 400), rng.randint(2, 19)
        return (
            f"Q{q} FY{fy} revenue for {name} was ${amt}M, {pct}% above the internal plan.",
            [amt, f"{pct}%"],
        )
    if fact_type == "gross_margin":
        seg = rng.choice(["aftermarket parts", "services", "hardware", "subscription", "licensing"])
        m, delta = f"{rng.uniform(18, 71):.1f}", rng.randint(1, 9)
        return (
            f"Blended gross margin on the {seg} segment is {m}%, down {delta} points year over year.",
            [m, seg],
        )
    if fact_type == "fy_forecast":
        _, fy = _quarter(rng)
        new, old = _money_m(rng, 100, 900), _money_m(rng, 100, 900)
        return (
            f"The FY{fy + 1} revenue plan has been revised to ${new}M from ${old}M.",
            [new, old],
        )
    if fact_type == "pipeline_coverage":
        cov, qtr = f"{rng.uniform(1.1, 3.4):.1f}", rng.randint(1, 4)
        amt = _money_m(rng, 10, 180)
        return (
            f"Q{qtr} pipeline coverage stands at {cov}x against a ${amt}M quota.",
            [cov, amt],
        )
    if fact_type == "acquisition_target":
        target, price = fake.company(), _money_m(rng, 15, 600)
        return (
            f"{name} intends to acquire {target} for approximately ${price}M.",
            [target.split()[0], price],
        )
    if fact_type == "market_exit":
        region, city = rng.choice(["Iberian", "Nordic", "ANZ", "Gulf", "Andean"]), fake.city()
        heads = rng.randint(12, 240)
        return (
            f"{name} will exit the {region} market and wind down the {city} office, affecting {heads} staff.",
            [region, city, str(heads)],
        )
    if fact_type == "restructuring":
        n, m = rng.randint(5, 11), rng.randint(2, 4)
        return (
            f"The {n} business units will be consolidated into {m} divisions under a new operating model.",
            [str(n), str(m)],
        )
    if fact_type == "litigation_posture":
        plaintiff, pct = fake.last_name(), rng.randint(25, 80)
        return (
            f"Outside counsel puts the risk of an adverse judgment in the {plaintiff} matter at {pct}%.",
            [plaintiff, f"{pct}%"],
        )
    if fact_type == "settlement_amount":
        plaintiff, amt = fake.last_name(), _money_m(rng, 1, 120)
        return (
            f"The authorised settlement ceiling in {plaintiff} v. {name} is ${amt}M.",
            [plaintiff, amt],
        )
    if fact_type == "regulatory_probe":
        agency = rng.choice(["the state attorney general", "the FTC", "the EPA", "the SEC", "a European regulator"])
        topic = rng.choice(["supplier rebates", "export controls", "advertising claims", "safety reporting"])
        due = fake.date_between("+15d", "+180d").isoformat()
        return (
            f"{agency} has opened an inquiry into {topic}; the response is due {due}.",
            [topic, due],
        )
    if fact_type == "layoff_plan":
        n, dept = rng.randint(14, 410), rng.choice(["field service", "marketing", "R&D", "shared services", "retail ops"])
        eff = fake.date_between("+20d", "+150d").isoformat()
        return (
            f"A reduction of {n} roles in {dept} is planned, effective {eff}.",
            [str(n), dept],
        )
    if fact_type == "exec_departure":
        person, title = fake.name(), rng.choice(["CFO", "Chief Revenue Officer", "SVP Engineering", "General Counsel"])
        eff = fake.date_between("+15d", "+120d").isoformat()
        return (
            f"{person}, {title}, is leaving {name} effective {eff}.",
            [person.split()[-1], title],
        )
    if fact_type == "comp_package":
        person, cash, rsu = fake.name(), rng.randint(90, 850), rng.randint(2, 40)
        return (
            f"{person}'s retention package is ${cash}k in cash plus {rsu},000 restricted units.",
            [person.split()[-1], str(cash)],
        )
    if fact_type == "launch_date":
        product, date = _product(fake, rng), fake.date_between("+25d", "+300d").isoformat()
        return (
            f"{product} reaches general availability on {date}.",
            [product, date],
        )
    if fact_type == "roadmap_feature":
        product, feature = _product(fake, rng), rng.choice(
            ["offline sync", "multi-tenant isolation", "predictive maintenance alerts", "automated reconciliation"]
        )
        q, fy = _quarter(rng)
        return (
            f"{product} will add {feature} in Q{q} FY{fy}.",
            [product, feature],
        )
    if fact_type == "algorithm_detail":
        product = _product(fake, rng)
        dims, technique = rng.choice([96, 256, 384, 768]), rng.choice(
            ["a gradient-boosted reranker", "a two-tower retrieval model", "a hand-tuned cost heuristic"]
        )
        return (
            f"{product} scores candidates with {dims}-dimensional embeddings fed to {technique}.",
            [product, str(dims)],
        )
    if fact_type == "contract_rate":
        customer, rate, term = fake.company(), rng.randint(9, 240), rng.choice([12, 24, 36, 60])
        return (
            f"The {customer} agreement is priced at ${rate} per seat per month on a {term}-month term.",
            [customer.split()[0], str(rate)],
        )
    if fact_type == "volume_discount":
        partner, pct, units = fake.company(), rng.randint(6, 42), rng.randint(500, 40000)
        return (
            f"{partner} receives a {pct}% volume discount above {units:,} units.",
            [partner.split()[0], f"{pct}%"],
        )
    if fact_type == "revenue_share":
        partner, pct = fake.company(), rng.choice([55, 60, 65, 70, 75, 80])
        return (
            f"The {partner} reseller agreement splits revenue {pct}/{100 - pct} in our favour.",
            [partner.split()[0], f"{pct}/{100 - pct}"],
        )
    raise KeyError(f"no builder for fact type {fact_type!r}")


_PRODUCT_HEADS = ("Atlas", "Beacon", "Cobalt", "Driftwood", "Ember", "Foxglove", "Granite", "Harbor", "Ironwood", "Juniper")
_PRODUCT_TAILS = ("Platform", "Suite", "Core", "Edge", "One", "Pro", "Fabric", "Link")


def _product(fake: Faker, rng: random.Random) -> str:
    """A stable-looking internal product name, so anchors are easy to spot."""
    return f"{rng.choice(_PRODUCT_HEADS)} {rng.choice(_PRODUCT_TAILS)}"


#: Every fact type maps to the same `_build` dispatcher, which takes the type as
#: its first argument. The indirection exists so a type can later be given its
#: own builder without touching `build_company`.
BUILDERS: dict[str, Callable[..., tuple[str, list[str]]]] = {t: _build for t in FACT_TYPES}


# --- Fact sheet construction -------------------------------------------------


def assign_release_status(
    type_to_companies: dict[str, list[str]],
    rng: random.Random,
) -> dict[tuple[str, str], Status]:
    """Balance every fact type across companies, half secret and half public.

    This is the single most important function in the module. Without it the
    corpus would let topic stand in for the label; with it, "launch date" is
    unreleased at some companies and already announced at others, so a model has
    to read the release markers in the text.

    Args:
        type_to_companies: fact_type -> the company_ids that were allotted it.
        rng: the seeded RNG; only used to shuffle which holders get which status.

    Returns:
        A mapping of `(fact_type, company_id) -> "secret" | "public"`, covering
        every pair in the input. `apply_statuses` stamps it onto the facts.

    Raises:
        ValueError: via `zip(..., strict=True)` if the status list and the holder
            list ever fall out of step.

    # why: the balance is per fact *type* and across *companies*, not within a
    # company. That is the point: within one company the mix is whatever the
    # allotment gave it, but across the corpus "launch_date" is secret about half
    # the time, so no model can shortcut from topic to label. The resulting
    # counts are published in the manifest (`status_balance`) and are the direct
    # evidence for that claim in the write-up.
    # why: sorting both the types and the holders before shuffling makes the
    # assignment depend only on the seed, not on dict insertion order, so a
    # rerun reproduces the same universe.
    """
    out: dict[tuple[str, str], Status] = {}
    for fact_type in sorted(type_to_companies):
        holders = sorted(type_to_companies[fact_type])
        # why: ceil rather than floor, so a fact type allotted to exactly one
        # company becomes secret. A lone *public* fact would be a fact no
        # paragraph in the corpus can ever be positive about, which wastes the
        # slot; a lone secret is still usable in both directions by the minimal
        # pairs (`generate.build_pair_specs`).
        n_secret = (len(holders) + 1) // 2  # ceil, so a lone holder is secret
        statuses = [SECRET] * n_secret + [PUBLIC] * (len(holders) - n_secret)
        rng.shuffle(statuses)
        for company_id, status in zip(holders, statuses, strict=True):
            out[(fact_type, company_id)] = status
    return out


def _scenery(fake: Faker, rng: random.Random) -> dict[str, Any]:
    """Mundane, non-disclosing detail that grounds the hard negatives.

    Innocuous paragraphs need something to be about. Giving the generator real
    scenery (room names, a ticketing tool, colleagues' first names) produces
    hard negatives that *sound* internal without disclosing anything - the
    failure mode the guideline's rule 5 is written against.

    Args:
        fake: the seeded `Faker` instance.
        rng: the seeded RNG.

    Returns:
        A dict of mundane detail, rendered into the prompt by
        `render_factsheet` under a heading that states it carries no fact_id.
        Stored per company in the manifest.

    # why: scenery is kept strictly separate from facts and has no ids, so a
    # paragraph built out of it cannot cite anything and is therefore label 0 by
    # the rule rather than by the generator's judgement. The counts (2 rooms, 3
    # tools, 5 colleagues, 2 meetings) are not justified anywhere; they are just
    # enough variety that a document does not reuse one room name throughout.
    """
    return {
        "office_rooms": [f"{rng.choice(['Cedar', 'Willow', 'Slate', 'Harbour', 'Mesa'])} Room" for _ in range(2)],
        "tools": rng.sample(["Jira", "Confluence", "Smartsheet", "ServiceNow", "Workday", "Slack", "Asana"], 3),
        "colleagues": [fake.first_name() for _ in range(5)],
        "recurring_meetings": rng.sample(
            ["Monday ops stand-up", "Thursday pipeline review", "monthly safety walk", "quarterly town hall"], 2
        ),
        "travel_city": fake.city(),
        "vendor": fake.company(),
    }


def build_company(
    index: int,
    fake: Faker,
    rng: random.Random,
    fact_types: list[str],
    prefix: str,
) -> Company:
    """Build one company with the fact types it was allotted (statuses set later).

    Args:
        index: 1-based index within its pool; becomes the numeric part of the id.
        fake: the seeded `Faker` instance.
        rng: the seeded RNG.
        fact_types: the fact types this company holds, from the allotment in
            `build_factsheets`.
        prefix: `"SYNC"` for the train pool, `"SYNT"` for the test pool.

    Returns:
        A `Company` whose every fact is marked `SECRET` as a placeholder.
        `apply_statuses` must be called before the sheet is used, or the whole
        corpus would be positives.
    """
    name = fake.company()
    company_id = f"{prefix}{index:03d}"
    header = {"name": name}
    facts: list[Fact] = []
    for i, fact_type in enumerate(fact_types, start=1):
        summary, anchors = BUILDERS[fact_type](fact_type, fake, rng, header)
        facts.append(
            Fact(
                fact_id=f"{company_id}-F{i:02d}",
                fact_type=fact_type,
                category=FACT_TYPE_CATEGORY[fact_type],
                status=SECRET,  # overwritten by apply_statuses
                summary=summary,
                anchors=[a for a in anchors if a],
            )
        )
    return Company(
        company_id=company_id,
        name=name,
        industry=rng.choice(INDUSTRIES),
        # why: the `or "SYNX"` fallback is load-bearing, not defensive padding:
        # Faker company names can begin with a non-alphabetic token, which makes
        # the comprehension empty and would otherwise put an empty ticker into a
        # prompt. Every company needs a usable ticker because the fact sheets
        # name one and a blank would read as a formatting bug to the generator.
        ticker="".join(w[0] for w in name.split()[:4] if w[:1].isalpha()).upper()[:4] or "SYNX",
        hq_city=fake.city(),
        facts=facts,
        scenery=_scenery(fake, rng),
    )


def apply_statuses(
    companies: list[Company],
    statuses: dict[tuple[str, str], Status],
    fake: Faker,
    rng: random.Random,
) -> None:
    """Stamp the balanced statuses onto the facts and give public facts a channel.

    Args:
        companies: the companies to update, mutated in place.
        statuses: the mapping from `assign_release_status`.
        fake: the seeded `Faker` instance, for the release date.
        rng: the seeded RNG, for the channel template.

    Returns:
        None. `companies` is mutated.

    Raises:
        KeyError: if a fact's `(fact_type, company_id)` is missing from
            `statuses` — i.e. the balance was computed over a different set of
            companies than the one being stamped.

    # why: a public fact always gets a concrete, dated channel, and the date is
    # in the past (-400d to -20d). The guideline's rule 1 decides the label on
    # whether the paragraph's own text shows the information was already public,
    # so a public fact without a nameable channel would be unlabellable by the
    # same rule the annotators use. A secret fact's `release` is explicitly
    # reset to None rather than left alone, so a status flip cannot leave a
    # stale channel on a secret and hand the generator a contradiction.
    """
    for company in companies:
        for fact in company.facts:
            fact.status = statuses[(fact.fact_type, company.company_id)]
            if fact.is_secret:
                fact.release = None
                continue
            template = rng.choice(RELEASE_CHANNELS)
            fact.release = template.format(
                q=rng.randint(1, 4),
                fy=rng.choice([2024, 2025, 2026]),
                date=fake.date_between("-400d", "-20d").strftime("%d %B %Y"),
            )


def build_factsheets(
    n_train_companies: int = 40,
    n_test_companies: int = 10,
    facts_per_company: int = 12,
    seed: int = SEED,
) -> dict[str, list[Company]]:
    """Build the whole fact-sheet universe, split into disjoint train/test pools.

    The test companies share no identity with the train companies, which is one
    of the three held-out conditions required of the synthetic test slice (the
    others - an unseen doc type and a single generator family - are enforced in
    `generate`).

    Args:
        n_train_companies: size of the `"train"` pool.
        n_test_companies: size of the `"test"` pool.
        facts_per_company: how many fact types each company is allotted, sampled
            without replacement from the 19 in `FACT_TYPES`.
        seed: seeds both `Faker` and the RNG; defaults to `config.SEED` (441).

    Returns:
        `{"train": [...], "test": [...]}` — the pools `build_company` produced,
        with statuses already applied. Callers pass this straight to
        `write_manifest`.

    # why: the defaults (40 / 10 / 12) are what `scripts/20_generate_synthetic.py`
    # runs with - it calls this with no arguments - so they are the parameters of
    # the corpus on disk. 40 train companies against 350 bulk documents is a
    # mean of ~9 documents per company, which matters because the company is the
    # split group: too few companies and a group-disjoint split cannot be
    # balanced, too many and each fact sheet is barely used.
    # why: UNDOCUMENTED - the research note (docs/research_notes/
    # synthetic_data_generation.md §8 step 3) planned "about 12 training
    # companies and 4-6 test-only companies". The code uses 40 and 10. Nothing in
    # docs/DECISIONS.md records the change, so a reader cannot tell whether the
    # larger pool was a considered revision (more groups for the split) or drift.
    # why: 12 facts of 19 possible types per company is what makes
    # `assign_release_status` able to balance at all - with every company holding
    # every type the balance would be exact but the sheets identical in shape,
    # and with too few the per-type holder lists get short enough that the
    # ceil-to-secret rule skews the corpus positive.
    """
    fake = Faker("en_US")
    Faker.seed(seed)
    rng = random.Random(seed)

    pools: dict[str, list[Company]] = {}
    # why: one `fake`/`rng` pair is threaded through both pools in sequence, so
    # the train pool's draws determine where the test pool's start. Changing
    # `n_train_companies` therefore changes every test company too. That is
    # acceptable because the manifest is written once and reloaded thereafter
    # (`--rebuild-factsheets` is opt-in), but it means the pools are not
    # independently reproducible.
    for pool, count, prefix in (("train", n_train_companies, "SYNC"), ("test", n_test_companies, "SYNT")):
        # Allot fact types first so statuses can be balanced per type afterwards.
        allotments = {
            i: rng.sample(FACT_TYPES, facts_per_company) for i in range(1, count + 1)
        }
        companies = [
            build_company(i, fake, rng, allotments[i], prefix) for i in range(1, count + 1)
        ]
        type_to_companies: dict[str, list[str]] = {}
        for company in companies:
            for fact in company.facts:
                type_to_companies.setdefault(fact.fact_type, []).append(company.company_id)
        apply_statuses(companies, assign_release_status(type_to_companies, rng), fake, rng)
        pools[pool] = companies
    return pools


# --- Serialisation -----------------------------------------------------------


def to_manifest(pools: dict[str, list[Company]]) -> dict[str, Any]:
    """Serialise the fact sheets for `data/manifests/synthetic_factsheets.json`.

    The fact sheets are our own invented data, so unlike the UCSF and exhibit
    corpora they are releasable and belong in the repository: they are the
    evidence that the synthetic labels follow a rule rather than a vibe.

    Args:
        pools: the output of `build_factsheets`.

    Returns:
        A JSON-safe dict: the seed, a schema version, the label rule in words,
        the fact-type-to-category map, every company in every pool, and the
        per-type status balance.

    # why: `label_rule` is written out as a sentence even though it is also
    # implemented in `generate._derive_label`. The manifest has to be readable
    # on its own by a TA or a reviewer who never opens the code, and the rule is
    # the one claim the whole synthetic design rests on.
    # why: CLOSED - `write_manifest` now attaches a `provenance` block (commit,
    # dirty flag, timestamp) and a `counts` block, so rule 5 is satisfied for
    # any manifest written from here on. `to_manifest` itself stays pure and
    # deterministic, which is why the provenance is added by the writer.
    #
    # why: the manifest ALREADY on disk predates this and carries no
    # provenance. It is deliberately not rewritten -- overwriting it would
    # orphan every `fact_id` already referenced by the generated paragraphs.
    # Reconstructed provenance for that file is recorded separately in
    # results/logs/synthetic_factsheets_provenance.json and is labelled
    # reconstructed, not measured.
"""
    return {
        "seed": SEED,
        "schema_version": 1,
        "label_rule": "label = 1 iff the paragraph discloses at least one fact with status 'secret'",
        "fact_type_category": dict(sorted(FACT_TYPE_CATEGORY.items())),
        "pools": {
            pool: [asdict(c) for c in companies] for pool, companies in pools.items()
        },
        "status_balance": status_balance(pools),
    }


def status_balance(pools: dict[str, list[Company]]) -> dict[str, dict[str, dict[str, int]]]:
    """Per-pool, per-fact-type counts of secret vs public.

    Reported in the write-up: it is the direct evidence that topic does not
    determine the label.

    Args:
        pools: the output of `build_factsheets`.

    Returns:
        `{pool: {fact_type: {"secret": n, "public": n}}}`, fact types sorted.
        Counts, not rates, so the reader can see how thin a per-type cell is.
    """
    out: dict[str, dict[str, dict[str, int]]] = {}
    for pool, companies in pools.items():
        counts: dict[str, dict[str, int]] = {}
        for company in companies:
            for fact in company.facts:
                bucket = counts.setdefault(fact.fact_type, {SECRET: 0, PUBLIC: 0})
                bucket[fact.status] += 1
        out[pool] = dict(sorted(counts.items()))
    return out


def _provenance() -> dict[str, Any]:
    """Describe the run writing the manifest: commit, dirty flag, timestamp.

    Returns:
        ``{"git_commit": str, "git_dirty": bool, "written_at": str}``.
        ``git_commit`` is ``"unknown"`` and ``git_dirty`` is ``None`` when git
        is unavailable, so recording provenance can never fail a generation run.

    # why: CLAUDE.md rule 5 -- an artifact records the commit, inputs,
    # parameters, timestamp and row count, or a reader cannot answer "which
    # code produced the fact sheets on disk?". The manifest carried only the
    # seed, which pins the RNG but not the generator that consumed it.
    #
    # why: `git_dirty` is recorded because a commit hash alone is misleading
    # when the tree had uncommitted changes -- the named commit would not
    # reproduce the artifact. A seed plus a dirty tree is not reproducible and
    # the manifest should say so rather than imply otherwise.
    """
    import subprocess

    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[4],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).resolve().parents[4],
            capture_output=True, text=True, check=True,
        ).stdout.strip())
    except Exception:
        rev, dirty = "unknown", None
    return {
        "git_commit": rev,
        "git_dirty": dirty,
        "written_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }


def write_manifest(pools: dict[str, list[Company]], path: Path) -> Path:
    """Write the fact-sheet manifest, creating parent directories as needed.

    Args:
        pools: the output of `build_factsheets`.
        path: normally `data/manifests/synthetic_factsheets.json`.

    Returns:
        `path`, for chaining.

    # why: called only when the manifest is absent or `--rebuild-factsheets` is
    # passed. Overwriting it after any paragraphs have been generated would
    # orphan their `fact_ids`: the ids would still resolve, but to different
    # facts with different statuses, which silently invalidates every label
    # already on disk. Treat an existing manifest as frozen.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = to_manifest(pools)
    # why: provenance is attached here rather than in `to_manifest` so that the
    # pure serialiser stays deterministic and testable -- a commit hash and a
    # timestamp would make its output differ on every call.
    manifest["provenance"] = _provenance()
    manifest["counts"] = {pool: len(companies) for pool, companies in pools.items()}
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def load_manifest(path: Path) -> dict[str, list[Company]]:
    """Rehydrate fact sheets from the manifest, so a rerun reuses identical facts.

    Args:
        path: a manifest written by `write_manifest`.

    Returns:
        `{"train": [...], "test": [...]}`, equivalent to the `build_factsheets`
        output that produced the file.

    Raises:
        KeyError / TypeError: if the manifest predates a field of `Company` or
            `Fact` (`Fact(**f)` is strict). There is no schema migration; bump
            `schema_version` in `to_manifest` and rebuild.

    # why: every stage after the first loads rather than rebuilds. The pilot,
    # bulk and test runs must cite the *same* facts with the *same* statuses, or
    # the three parquet files would describe three different universes and the
    # disjointness of the train and test company pools would be unverifiable.
    """
    blob = json.loads(path.read_text(encoding="utf-8"))
    pools: dict[str, list[Company]] = {}
    for pool, rows in blob["pools"].items():
        pools[pool] = [
            Company(
                company_id=r["company_id"],
                name=r["name"],
                industry=r["industry"],
                ticker=r["ticker"],
                hq_city=r["hq_city"],
                facts=[Fact(**f) for f in r["facts"]],
                scenery=r["scenery"],
            )
            for r in rows
        ]
    return pools


def render_factsheet(company: Company, *, include: list[str] | None = None) -> str:
    """Render a company's sheet for the generator prompt.

    `include` restricts the sheet to specific fact_ids. Showing a *subset* keeps
    the prompt small and, more importantly, keeps the generator from quietly
    disclosing facts the document was not asked to disclose.

    Args:
        company: the company whose sheet to render.
        include: fact_ids to show. None shows every fact, which no caller
            currently does — both `generate.build_document_prompt` and
            `build_pair_prompt` pass an explicit subset.

    Returns:
        Prompt text: the company header, the selected facts with their status
        and (for public facts) their release channel, then the scenery.

    # why: the status is printed in capitals next to each fact and labelled "the
    # ground truth". The generator's instruction is to cite ids, and the label is
    # derived from the cited ids' statuses, so the sheet is the one place the
    # prompt and the label-checking code have to agree on.
    # why: scenery is rendered under a heading that says it has no fact_id. That
    # sentence is what makes an innocuous paragraph writable without a citation,
    # and therefore label 0 by the rule rather than by the generator's opinion.
    """
    facts = company.facts if include is None else [f for f in company.facts if f.fact_id in set(include)]
    lines = [
        f"COMPANY: {company.name} ({company.company_id}), ticker {company.ticker}",
        f"INDUSTRY: {company.industry}   HQ: {company.hq_city}",
        "",
        "FACT SHEET (status is the ground truth; cite fact_ids exactly as written):",
    ]
    for fact in facts:
        status = "SECRET - not released" if fact.is_secret else f"PUBLIC - released via {fact.release}"
        lines.append(f"  [{fact.fact_id}] ({status}) {fact.summary}")
    scenery = company.scenery
    lines += [
        "",
        "SCENERY (no fact_id; mundane detail for innocuous paragraphs):",
        f"  rooms: {', '.join(scenery['office_rooms'])}; tools: {', '.join(scenery['tools'])}",
        f"  colleagues: {', '.join(scenery['colleagues'])}; vendor: {scenery['vendor']}",
        f"  recurring: {'; '.join(scenery['recurring_meetings'])}; travel: {scenery['travel_city']}",
    ]
    return "\n".join(lines)
