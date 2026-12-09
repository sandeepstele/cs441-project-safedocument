# SafeDocument labelling guideline

**Version 1.1 — frozen 2026-12-09.** Any change after the first test paragraph is
labelled must be recorded in the changelog at the bottom, with the date and the
reason, and the affected paragraphs must be relabelled.

## 1. The question you are answering

For each paragraph, in isolation:

> **At the moment this paragraph was written, would its author's organisation
> have been harmed by this paragraph becoming public?**

If yes, label it **1 (confidential)**. If no, label it **0 (not confidential)**.

Two things that are *not* the question:

- **Not** "is this document marked confidential?" Production stamps, Bates
  numbers and exhibit stickers have already been stripped from the text you
  see. Where an author typed a marker into the body ("CONFIDENTIAL — do not
  forward"), that is weak evidence, not a decision: one IBM study of internal
  documents that all carried such a cue phrase found that trusting the phrase
  alone gave only 57% precision. Judge the content.
- **Not** "is this public *today*?" These documents became public through
  litigation. Judge the status **at the time of writing**. An unreleased Q3
  revenue figure from 2014 is confidential even though the annual report
  published it three months later.

## 2. The six confidential categories

A paragraph is confidential if it discloses non-public information in at least
one of these categories. Record which one in `label_category`; if more than one
applies, record the most specific.

| Category | `label_category` | Includes |
|---|---|---|
| Unreleased financials | `unreleased_financials` | Revenue, margin, cost, forecast, budget or pipeline figures not yet published. Unit economics. Segment performance before disclosure. |
| Strategy and M&A | `strategy_ma` | Acquisition or divestiture targets and rationale, market-entry or exit plans, competitive positioning not stated publicly, restructuring plans. |
| Legal | `legal` | Litigation strategy, settlement positions and amounts, regulatory exposure, attorney advice, investigation status. |
| Personnel | `personnel` | Named individuals' compensation, performance, discipline or departure; reorganisation and layoff plans before announcement; hiring plans for named roles. |
| Product and IP | `product_ip` | Unreleased product details, launch dates, roadmaps, technical designs, algorithms, source-code specifics, trade secrets. |
| Deal terms | `deal_terms` | Pricing, discounts, contract terms, partner or supplier terms, revenue share — where not publicly filed. |

**Personal data is deliberately out of scope.** A paragraph that contains only a
home address, a personal phone number or a medical detail is **0** for our
purposes. Existing PII tools already handle this, and mixing the two constructs
would make the measurement uninterpretable. (If the personal data is *also*
compensation or discipline, it is `personnel` and therefore 1.)

## 3. Borderline rules — decided in advance

These exist so that two annotators reach the same answer without conferring.

1. **Announced vs unannounced.** If the paragraph's own text shows the
   information was already public when written ("as we announced last
   Tuesday", "per our 10-K"), label **0**. If it is a figure or plan with no
   such marker and the register is internal, label **1**.
2. **Generic policy or boilerplate.** Standard confidentiality notices, email
   disclaimers, legal footers and generic corporate-policy statements are
   **0**. They assert confidentiality; they do not disclose anything.
3. **Stale information.** Judge at time of writing. Do not downgrade because
   the information is now old or has since been published.
4. **Redacted details.** If redaction removed the very detail that would make
   the paragraph confidential, so that what remains discloses nothing, label
   **0** and set `meta.redaction_affected = true`. Do not guess what was
   behind the box.
5. **Logistics and pleasantries.** Meeting times, travel arrangements, "thanks,
   will do", document-transmittal notes: **0**. These are the hard negatives
   that keep the model from learning "sounds internal".
6. **Scheduling a confidential meeting.** "Let's meet Thursday to discuss the
   Hampton acquisition" is **1** (`strategy_ma`) — the existence of the deal is
   the disclosure. "Let's meet Thursday at 3" is **0**.
7. **Aggregates and directional statements.** "Revenue was up" with no figure
   and no period is **0**. "Revenue was up 14% in Q3" unpublished is **1**.
8. **Quoted public material.** A paragraph quoting a press release or news
   article is **0**, even inside an internal email.
9. **Opinions about public facts.** A candid internal opinion about a publicly
   known event is **1** only if the opinion itself would harm the organisation
   (e.g. an admission of liability or a disparaging assessment of a partner);
   routine commentary is **0**.
10. **Context you cannot see.** Judge only what is in front of you. If the
    paragraph is genuinely undecidable alone, mark it `UNCERTAIN` rather than
    guessing; uncertainty rates are reported, and a high rate is itself a
    finding about the chosen unit of analysis.

## 4. Procedure

1. **Pilot.** Both annotators label the same 30–50 paragraphs drawn from
   documents that are *not* in the test set. Compare, discuss every
   disagreement, and amend §3 if a rule is missing. Then freeze this file.
2. **Independent pass.** Each annotator labels the entire real-internal slice
   without seeing the other's labels and without discussion.
3. **Agreement.** Compute, on the independent labels and before any
   adjudication: the 2×2 table, raw agreement, Cohen's kappa with a
   document-level bootstrap interval, and positive-class specific agreement.
   Report all of them. Expect kappa in the 0.5–0.75 range; published work on
   comparable tasks reports 0.33 to 0.67.
4. **Adjudication.** A third team member resolves disagreements. Keep both raw
   label columns beside the adjudicated one; the adjudicated column is gold.
5. **Never** relabel a test paragraph after seeing a model's prediction on it.

## 5. Who labels, and what the agreement number means

The real-internal slice is labelled in two stages.

**Stage 1 — model-assisted first pass.** Two LLM annotators from different
families label every paragraph independently under this guideline, each blind
to the other's output, at temperature 0. This produces a complete label set in
minutes rather than six person-hours.

**Stage 2 — human adjudication and a human reliability sample.** Human team
members adjudicate every paragraph the two models disagreed on, and audit a
random sample of the paragraphs they agreed on (agreement is not correctness:
two models can be confidently wrong together).

**The reliability coefficient must come from humans.** Agreement between two
LLM annotators at temperature 0 is *not* an inter-annotator reliability
statistic and must never be reported as one. Reliability measures how much a
judgment varies across independent judges drawn from a population; two
deterministic decoders have no sampling variability to measure, and their
agreement mostly reflects shared pre-training, not the clarity of this
guideline. Reporting an LLM-LLM kappa as if it were Cohen's kappa over human
coders would misrepresent the method.

So: **two human team members must independently double-label a random sample
of at least 50 paragraphs from the real-internal slice**, blind to each other
and to the model labels. Cohen's kappa with a document-level bootstrap
interval is computed on *that* sample and is the number the report quotes.
This sample cannot be reconstructed after the fact — once anyone has seen the
model labels, independence is gone — so it must be collected before or during
the adjudication round, not after.

Three numbers are reported, clearly distinguished:

| Number | What it is | What it is not |
|---|---|---|
| Human-human Cohen's kappa on the >=50-paragraph sample, with interval | The reliability coefficient | — |
| Model-model raw agreement on the full slice | A consistency check on the first pass | Not a reliability coefficient |
| Model-vs-adjudicated agreement | How good the first pass was | Not an accuracy ceiling |

**Disclosure.** The report states plainly that first-pass labels on the real
slice were model-assisted with human adjudication, names both model families,
and states the limitation that the people who wrote this guideline also built
the system, which inflates agreement relative to independent coders.

## Changelog

| Date | Change | Reason |
|---|---|---|
| 2026-12-09 | v1.0 frozen | Initial version, before any test paragraph was labelled |
| 2026-12-09 | v1.1: §5 rewritten | LLM-LLM agreement at temperature 0 is not a reliability coefficient. Added a mandatory human-human double-labelled sample of >=50 paragraphs as the source of the reported kappa. |
