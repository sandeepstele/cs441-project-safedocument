# SafeDocument — report draft

Content draft for the course report template. Section headings map to the
grading rubric. `[[NUMBER]]` marks a value the pipeline fills in; run
`scripts/50_train_evaluate.py` and read `results/tables/`.

Do not paste this file as-is — the course has its own template. This is the
argument and the prose; move it across.

---

## 1. Problem description (15 points)

### Goal and motivation

People paste work documents into chatbots. Vendor telemetry classed 27.4% of
the corporate data flowing into AI tools as sensitive in 2024, up from 10.7%
a year earlier, and a 2024 survey of 2,600 privacy and security
professionals found 48% reporting non-public company information entered into
generative AI tools. Those figures come from vendors measuring their own
customers with their own definitions, so they motivate the problem rather
than measure it, and the report says so.

The existing defences do not cover this. Microsoft Purview, Google Sensitive
Data Protection and Nightfall classify whole files inside a vendor tenant,
and none publishes precision or recall. AWS Macie and Presidio look for
personal data and credentials, not unreleased strategy or deal terms.

### Use case

A person is about to paste a document into a chatbot, send it to an outside
party, or attach it to a wider distribution list. SafeDocument runs locally,
flags the specific paragraphs that look like unreleased business information,
and shows a score for each. It is a prompt to look, not a control: the user
decides.

Local matters. A tool that uploads the document to a vendor cloud to check
whether it is confidential has already done the thing the user was trying to
avoid.

### As a machine learning problem

Binary classification of a paragraph. A paragraph is confidential if it
discloses information the author's organisation had not released **at the
time of writing**, in one of six categories: unreleased financials, strategy
and M&A, legal, personnel, product and IP, deal terms. Personal data is
deliberately out of scope — PII tooling already covers it, and mixing the two
constructs would make the measurement uninterpretable.

Paragraph level, not document level, because the user needs to know *which*
part is the problem, and because a document-level verdict is far noisier than
it appears: at a 2% per-paragraph false-alarm rate, about a third of clean
20-paragraph documents would be flagged under an any-flag rule.

Full decision rules: `docs/labelling_guideline.md`, frozen before any test
paragraph was labelled.

## 2. ML approach (40 points)

### Baseline and proposed approach

| | Model | Role |
|---|---|---|
| 0 | All-positive / all-negative | Trivial floor. Not a joke row: on the closest published task an all-positive baseline reached F1 79.3 and beat every trained classifier. |
| 1 | Keyword rule | Cheap baseline and shortcut diagnostic |
| 2 | TF-IDF + logistic regression | Lexical baseline |
| 3 | Frozen sentence embeddings + seed-averaged MLP | **Proposed model** |
| 4 | Late fusion of 2 and 3 | Cheapest upgrade |

### Design choices, and why

**Frozen encoder, not fine-tuned.** Training text is largely generated and
test text is real. A frozen encoder leaves only a small head free to memorise
generator artifacts, which is the safer position under that shift. A
published benchmark also puts a fully fine-tuned MiniLM only 0.8 points ahead
of a frozen embedding at 1,000 examples. The shift argument is reasoning, not
evidence, and is labelled as such.

**A tokenizer that keeps the money.** scikit-learn's default turns "Revenue
of $4.5 million, up 12% in Q3" into tokens containing neither `$4.5` nor
`12%` — verified on 1.9.1. For a task about unreleased figures that discards
the evidence. Reported as an ablation, not assumed.

**Class weights, not resampling.** Resampling distorts minority-class
probabilities, and distorted probabilities are fatal here because the
operating point is chosen by calibration.

**Seed-averaged heads.** Five MLP heads differing only in seed. Costs
seconds, supplies the seed-variance figure, and gives the demo its "review"
band: a paragraph the heads disagree about is one a human should read.

### Threshold selection — the highest-value design decision

The threshold is fixed on **real validation paragraphs**, never synthetic
ones, by **RCPS** (Risk-Controlling Prediction Sets). The largest threshold
whose lower confidence bound on validation recall still meets the target; in
the one-dimensional monotone case an upper bound on false-negative rate is
exactly a lower bound on recall.

Two disclosed departures: the bound comes from our document-level bootstrap
rather than Clopper-Pearson, because a paragraph-level binomial bound assumes
an independence we measured we do not have; and δ = 0.10 rather than 0.05,
because at a few hundred validation paragraphs a 95% one-sided bound drives
the threshold to near zero.

Conformal risk control was considered and **rejected**: it controls only
expected risk and requires empirical recall of target + 0.9/n — 0.45 points
of margin at n = 200, less than simply assuming a 3-point margin, despite
sounding more rigorous.

## 3. Data (40 points)

### Sources and collection

| Slice | Source | Documents | Paragraphs |
|---|---|---|---|
| Train | LLM-generated, attribute grid + per-company fact sheets | [[N]] | [[N]] |
| Train | UCSF Industry Documents (McKinsey, Mallinckrodt) | 251 | 659 |
| Train | SEC EDGAR filing text | [[N]] | [[N]] |
| Validation | Held-out trial exhibits | 85 | 651 |
| **Test — real internal** | **U.S. v. Google trial exhibits** | **248** | **2,904** |
| Test — real public | 2025-26 EDGAR filings | [[N]] | [[N]] |
| Test — synthetic | Unseen companies, held-out generator | [[N]] | [[N]] |

All downloaded by script from public endpoints; no login, polite rate limits.
The UCSF opioid archive is **training only**, because it entered an ML
benchmark (OIDA-QA) in November 2025.

### Synthetic generation

Each fictional company gets a fact sheet: facts marked public or secret, with
names and numbers from Faker under a fixed seed. The generator must cite the
fact IDs each paragraph discloses, so the label follows from a checkable rule
rather than the generator's impression. **The same fact type is secret for
one company and public for another**, which stops topic alone from predicting
the label.

Two generator families in equal shares. A different-family judge relabels
every paragraph blind. Attribute grid over document type, department,
seniority, tone, length, industry, category and confidential share including
genuine zero-share documents.

Cost: **[[COST]]**. Pilot of 20 documents read in full before the bulk run.

### Curation

Litigation production artifacts — Bates numbers, exhibit stickers, page
stamps, redaction notices — are stripped before any model sees the text. This
matters: a comparable published corpus measured 99.0% accuracy with inline
classification codes present and 86.26% with them stripped, a 12.7-point
inflation from surface cues alone.

Author-typed confidentiality language is **kept** and flagged separately,
because a real user's document does contain it; we report a masked ablation.

**Over-stripping audit.** Three marker rules, 51 distinct removals, longest
one word, **zero reaching prose length**. That bounds over-stripping as a
measured quantity, not a caveat.

Splits are group-aware on `group_id`, which links documents sharing text, so
an email thread cannot straddle a boundary. Test set frozen with a hash
before any model was fitted.

## 4. Experiments and analysis (40 points)

### Headline result

> **[[FILL FROM results/tables/headline_results.md]]**

Report each slice separately with prevalence beside every rate. Slices are
never pooled: precision moves mechanically with the class ratio.

### State the headline as a measurement, not a certification

To claim recall ≥ 0.90 at one-sided 95% on 150 positives requires a measured
0.947. Paragraphs cluster inside documents: at ρ = 0.3 effective n falls to
about 68 and the requirement rises to 0.971. Across the plausible range of ρ
this slice cannot certify the target under any design.

So: *"measured recall [[R]], 95% CI [[CI]] from a document-level bootstrap;
the slice is too small to establish the 0.90 floor at conventional
confidence."*

### Statistical protocol

Document-level bootstrap (10,000 resamples) for every headline interval, with
Wilson reported beside it as the labelled independence reference.
Document-level randomization test (9,999 permutations) as the primary
comparison; McNemar secondary with its assumption stated. Holm correction
over exactly five pre-declared comparisons, one metric (F2), one slice.

Justification is empirical: on clustered data the document bootstrap gives an
interval more than twice the width of a paragraph-level one, and pooled
McNemar rejected a true null in 11-27% of simulated runs where each model had
document-level strengths.

### Shortcut diagnostics — run before the freeze

| Probe | Result |
|---|---|
| Source probe, raw text | AUC 0.973 |
| Source probe, entities masked | AUC 0.965 |
| OCR noise, exhibits vs UCSF | 1.705 vs 1.724 per 100 tokens — **no gap** |
| Length-only | [[N]] |
| Keyword-only | [[N]] |
| Label-shuffle control | must be ≈ 0.5 |
| Marker ablation | [[N]] |

**Interpretation.** The slices are separable, but by subject matter, not by
artifacts — masking removes only 0.008 AUC and what remains is `revenue`,
`ad`, `search`. This bounds **generalisation**, not the headline: the
headline slice is exhibits only, so both classes share documents, companies
and text pipeline. Text quality is measurably not a confound, which is a
useful null.

### Per-category recall

Six categories, document-bootstrap intervals, raw counts beside every rate.
Descriptive, deliberately **not** Holm-corrected.

### Inter-annotator agreement

Reported from the **human-human** sample only. Agreement between two LLM
annotators at temperature 0 is not a reliability coefficient — two
deterministic decoders have no sampling variability to measure — and is
reported separately as a consistency check. Expect human κ of 0.6-0.7;
trained professionals on a comparable task reached 0.67, and **above 0.75
would be a red flag** for construct collapse.

## 5. Limitations

1. The test slice measures but cannot certify the target.
2. Training positives are largely LLM-written; test positives are real.
   Provenance is likely the dominant shift factor, more than OCR.
3. Validation and test are both trial exhibits; generalisation to other
   document types is untested.
4. The people who wrote the labelling guideline also built the system, which
   inflates agreement relative to independent coders.
5. Single industry in the headline slice.

## 6. Checklist

- [ ] Link to code: `github.com/sandeepstele/cs441-project-safedocument`
- [ ] Link to data / download scripts
- [ ] Group attribution and contributions **(-10 if missing)**
- [ ] Pages tagged in Gradescope
- [ ] Video 5-6 min, **not AI-generated**
