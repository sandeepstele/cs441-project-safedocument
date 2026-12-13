# SafeDocument — report draft

Content draft for the course report template. Section headings map to the
grading rubric. Every figure below is filled in from the frozen test set and
traceable to a table in `results/tables/`; the script that produced each is
named beside it. Regenerate with `scripts/55_training_mix.py` (headline,
per-category, per-source, significance) and `scripts/56_shortcut_battery.py`
(diagnostics).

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

**The harder problem turned out to be measuring such a detector rather than
building one, and that is where this report's main result sits.** A filter
like this is judged on two numbers that pull against each other: how much
confidential text it catches, and how much ordinary work it interrupts. The
second is the one that decides whether anyone keeps it switched on, and it is
the one a natural experimental design cannot see. If the negative examples
come from the same documents as the positives — as they do in every
within-corpus evaluation, including ours — then the false-alarm rate measured
is the rate *on confidential documents*, not on the ordinary business prose
the system will actually spend its day reading.

We did not set out to show this. We built the detector, selected the best
configuration on internal average precision, and then — late, and only
because one external corpus finally became available — measured that same
configuration on 3,576 paragraphs of public company filings that are
known-negative by construction. It flagged 34.9% of them. A second
configuration, ranked *worse* by every number in our frozen internal table,
flagged 4.3%. **A reader with only the internal evaluation cannot see an
eight-fold difference in the false-alarm rate on public prose.**

That second configuration is *not* the fix, and §4.1a withdraws the
prescription: training on public negatives relocates the false alarms onto
ordinary internal prose, where the same arm flags 0.809 against the selected
arm's 0.137 — nearly six times worse on the surface the system would actually
run on. The point of this report is the blindness of the evaluation design,
not the superiority of either arm.

So the report is organised around two claims. The first is ordinary: a
paragraph-level confidentiality detector reaches recall 0.862 [0.806, 0.917]
at precision 0.484 on real formerly-confidential documents, which is useful
as a triage aid and not usable as an automatic filter. The second is the one
worth keeping: **a within-corpus evaluation is structurally blind to the
failure mode that decides deployability, and the correction costs one
external all-negative slice.** Sections 4 and 5 carry both, and section 5
is unusually long because the diagnostics that found this also found several
problems with our own measurements.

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
| 4 | ~~Late fusion of 2 and 3~~ **CUT — never run, code removed** (built, never wired to a caller, deleted as dead code; the comparison remains pre-declared and enters the Holm family at p = 1.0) |

### Design choices, and why

**Frozen encoder for the proposed model — and the fine-tune was then run as a
fifth family, which settles the question with evidence rather than
reasoning.** The original argument was a priori: training text is largely
generated and test text is real, so a frozen encoder leaves only a small head
free to memorise generator artifacts, and a published benchmark puts a fully
fine-tuned MiniLM only 0.8 points ahead of a frozen embedding at 1,000
examples. **That reasoning is no longer what the choice rests on.** A full
fine-tune of MiniLM-L6 (22.7M parameters, 5 seeds per arm) was added as its
own family; see Limitation 27 and R-40. **It has the highest average precision
of any arm in this report** — 0.779, against the selected arm's 0.720 — and is
excluded from the "best arm" choice because that choice was pre-declared
before the test set was unblinded and it drives the per-category, per-source
and design-effect tables; re-selecting on a post-hoc test-set comparison is
the selection-on-test this protocol exists to avoid. Script 55 prints a
notice whenever an exploratory arm tops the table, so this is recorded in the
run rather than only in prose. It does rank better within corpus
— seed-matched AP 0.768 against 0.720 for `tfidf+lr real-only`, roughly five
times the across-seed standard deviation — **and it misses the precision
target by more, not less**: best fine-tuned precision 0.422 against the 0.75
target, where the selected linear arm reaches 0.484. It also flags **0.949 of
EDGAR filing paragraphs against the linear arm's 0.349.** More capacity
bought better within-corpus ranking and more than doubled the out-of-register
false-alarm rate. *(Fine-tune figures are PROVISIONAL pending a re-run with
nested intervals — R-40.)*

**A tokenizer that keeps the money.** scikit-learn's default turns "Revenue
of $4.5 million, up 12% in Q3" into tokens containing neither `$4.5` nor
`12%` — verified on 1.9.1. For a task about unreleased figures that discards
the evidence. **NOT RUN.** `MONEY_AWARE_TOKEN_PATTERN` is hardcoded with no toggle and no ablation appears in any table or manifest. The module docstring states the intent; the experiment was never executed. (It also has a measured defect: `$4.5M` and `$4.5B` both tokenise to `$4.5`, collapsing a 1000x difference.)

**Class weights, not resampling.** Resampling distorts minority-class
probabilities, and distorted probabilities are fatal here because the
operating point is chosen by calibration.

**Seed-averaged heads.** Five MLP heads differing only in seed. Costs
seconds, and was intended to supply a seed-variance figure. **It never did:**
`seed_spread` has exactly one caller, and no table, figure or manifest
carries a seed-variance number. Its only live use is the demo's "review"
band — a paragraph the heads disagree about is one a human should read.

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

**One rule governs every threshold in this report, and it was learned the
hard way.** The operating point is fixed on calibration data and never on the
test slice. We broke that rule once, in a table built to rank arms at matched
recall: its thresholds were fitted on the frozen test set's own labels, so
`recall_test` came out identical to six decimals for all eight learned arms
— pinned by construction — and was published with a bootstrap interval as
though it had been estimated. The comparison it supported did not survive
re-fitting those thresholds on calibration data.

That is the report's own thesis turned on its instruments. The central claim
is that a within-corpus evaluation cannot see the failure mode that decides
deployability; the same blindness, pointed at our measurements rather than
our models, produces a number fixed by construction that invites exactly the
inference it cannot support. Three concrete changes came out of it: matched
thresholds moved onto the calibration half, paired differences got their own
table rather than being read off two marginal intervals, and every run
manifest now records a parameter beside its realised effect — the split
fraction next to the row and group counts it produces — so neither can be
inferred from the other.

## 3. Data (40 points)

### Sources and collection

| Slice | Source | Documents | Paragraphs | Positive |
|---|---|---|---|---|
| Train | LLM-generated, attribute grid + per-company fact sheets | 410 (40 companies) | 4,053 | labelled by generator |
| *(not training)* | UCSF Industry Documents (McKinsey, Mallinckrodt) | 247 | 648 | unlabelled; **used for diagnostics only** |
| Train | SEC EDGAR filing text | — | — | **3,576 (EDGAR, frozen)** |
| Validation | Held-out trial exhibits | 81 | 873 | 125 (14.3%) |
| **Test — real internal** | **Antitrust trial exhibits** | **242** | **1,100** | **376 (34.2%)** |
| Test — real public | 2025-26 EDGAR filings | — | — | **3,576 (EDGAR, frozen)** |
| Test — synthetic | Unseen companies; ~~held-out generator~~ **FALSE** — `gemini-2.5-flash` wrote 100% of this slice and 50.6% of training (R-2 caveat) | 45 (10 companies) | 434 | 138 (31.8%) |
| (unsampled remainder) | Extracted but not labelled | — | 1,570 | — |

**SUPERSEDED 2026-12-09 (`bcb15c1`).** This paragraph said two planned slices
were "not collected", that "the false-alarm slice is **missing**", and that
"the false-positive rate is measured only within the exhibit slices". All
three were true when written and false within hours. SEC EDGAR was fetched the
same afternoon: **4,296 public negatives for training and a frozen
3,576-paragraph false-alarm slice**, and that slice produced the finding §4
now leads with. It is struck rather than deleted because the sequence is the
report's own argument — the gap was named as "a real gap in the evidence, not
a formality", and closing it changed the conclusion rather than confirming it.

The headline slice is drawn from three cases (U.S. v. Google 2020 and 2023,
FTC v. Microsoft), not one. Per-source behaviour is reported in §4 because
their prevalence differs by a factor of seven.

All downloaded by script from public endpoints; no login, polite rate limits.
**The UCSF corpus trains nothing, and the report must not imply otherwise.**
The plan called it "assumed negatives" and that assumption was never
implemented — and on 2026-12-09 it was **tested and found wrong**. The
corpus is now labelled (R-20 authorised, R-29 measured): **575 of 648
paragraphs carry an agreement label and 57 of them are positive (9.9%)**, in
the categories O-7 predicted. Calling them negative by default would have
asserted something false about roughly one paragraph in ten. What remains
true is that UCSF **trains nothing**: every fitting path filters
`label.notna()` on frames that never include it, and `scripts/55_training_mix.py`
does not reference UCSF at all. It reaches the results only through the source probe and the OCR-noise
proxy. Leaving it that way is deliberate (O-7): calling 648 paragraphs of
internal consulting and pharma documents "not confidential" asserts something
about material that plausibly contains strategy, deal terms and unreleased
financials. A marker-hit-rate check finds no evidence against the assumption
(UCSF 0.006 against 0.025 for labelled negatives) but the proxy reaches only
22.6% of known positives, so it cannot license it either.

The consequence belonged in the limitations and no longer does.
**SUPERSEDED 2026-12-09 (`bcb15c1`):** this paragraph read "the project never
built the public-negative training corpus it planned ... EDGAR is blocked on
a contact address". EDGAR was unblocked the same afternoon and supplied 4,296
public negatives for training plus the 3,576-paragraph false-alarm slice that
produced this report's headline. **What remains true** is only the UCSF half:
it was collected, used for the source probe and the text-quality proxy, and
never trained on (O-7), with labelling authorised only on 2026-12-09 (R-20).

The UCSF opioid archive would in any case have been **training only**, because it entered an ML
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

Cost: **about $1.65** in API spend across generation, the blind judge pass,
both annotation passes and all tie-breaking. Pilot of 20 documents read in
full before the bulk run.

### Curation

Litigation production artifacts — Bates numbers, exhibit stickers, page
stamps, redaction notices — are stripped before any model sees the text. This
matters: a comparable published corpus measured 99.0% accuracy with inline
classification codes present and 86.26% with them stripped, a 12.7-point
inflation from surface cues alone.

Author-typed confidentiality language is **kept** and flagged separately,
because a real user's document does contain it; we report a masked ablation.

**Over-stripping audit.** Across all 779 raw documents: **8 marker rules,
4,564 distinct removals, longest removal 7 words, zero reaching prose length**
against a 12-word prose threshold. Verdict: PASS. That bounds over-stripping
as a measured quantity, not a caveat.
(`scripts/57_strip_audit.py` → `results/tables/strip_audit_*.md`.)

*Figures corrected from "three marker rules, 51 distinct removals, longest one
word", which were SUPERSEDED: they came from an ad-hoc run with no script
behind it and described a sample, not the corpus. The conclusion is unchanged
and now reproducible — the cleaner removed stamps, Bates numbers, page
furniture and redaction holes, and never a span of prose length.*

Splits are group-aware on `group_id`, which links documents sharing text, so
an email thread cannot straddle a boundary. Test set frozen with a hash
before any model was fitted.

## 4. Experiments and analysis (40 points)

### What is in this section, and what each part concludes

This section is long because the central finding needed three independent
checks before we were willing to state it. The reading order is deliberate:
**it opens with the result rather than with the setup**, because the result is
what changes the recommendation.

| | subsection | what it concludes |
|---|---|---|
| **4.1** | The result to lead with | The selected arm flags **34.9%** of known-negative public filings. A within-corpus evaluation cannot see this. |
| 4.1a | The fix is a register trade | Training on public negatives cuts that to 4.3% and raises false alarms on internal prose **nearly six-fold** (0.137 → 0.809). The obvious fix is a relocation, not an improvement. **R-19's prescription is withdrawn.** |
| 4.1b | The alternative explanation, tested and rejected | Not document-recognition: dispersion 1.49 against a Bernoulli null, 97% of filing sections mixed. |
| 4.2 | What the target was worth | The 0.75 precision target was unreachable by any published method on comparable data, before any of our numbers. |
| 4.3 | Primary metric | F2 at a calibrated threshold, with AP for threshold-free ranking. |
| **4.4** | Headline result | Recall **0.862** [0.806, 0.917] at precision **0.484**; AP **0.720**. The precision target is missed by every arm. |
| 4.5 | A measurement, not a certification | The slice can measure recall but cannot establish the 0.90 floor at conventional confidence. |
| 4.6 | Leakage sensitivity | Removing residual markers costs 0.03–0.05 and changes no ranking. |
| 4.7 | Statistical protocol | Document-level bootstrap, randomization tests, Holm. Design effect **2.56**, effective n **147 of 376**. |
| 4.8 | Shortcut diagnostics | Run before the freeze. Length is the one probe that fires. |
| 4.9 | Per-category recall | Reported per category because pooling hides the weak ones. |
| 4.10 | Per-source precision | Never pooled across sources; the lift is not uniform. |
| 4.11 | Inter-annotator agreement | Human κ 0.067-0.376 across three labellers, reaching only 7-40% of its attainable maximum. Our own pre-measurement prediction of 0.6-0.7 was wrong, and that is the result. |
| 4.11a | Machines differ on the cut, humans on the items | The two LLM annotators reach 93.3% of attainable κ with 96.3% of disagreements one-directional: a criterion shift. The humans reach 7-40% with directionality at a coin flip. The explanation that fits the machines does not fit the people. |
| 4.12 | The precision ceiling, tightened | Three method generations on one real corpus show no movement; the prevalence identity bounds what precision can mean here. |

**The two results to read if you read nothing else** are 4.1 (the false-alarm
rate a within-corpus evaluation cannot see) and 4.1a (the obvious fix for it
makes the deployment-relevant error worse). Everything else either supports
those or bounds how far they can be pushed.

### 4.1 The result to lead with

**At the operating point this project selected, the system flags 34.9% of
ordinary public SEC filing paragraphs as confidential** — 95% CI
[0.284, 0.405], measured on 3,576 paragraphs drawn from 36 filing sections
across 12 companies where the correct
answer is always "not confidential".

Nothing in the frozen internal evaluation could have revealed that, and that
is the finding. Every negative in the internal slice comes from the same
documents as the positives, so it measures discrimination *within* a
confidential corpus and is structurally incapable of measuring how often the
system fires on ordinary text.

**Training on real public negatives cuts the false-alarm rate by a factor of
eight, to 4.3%** [0.025, 0.066] — and the internal table ranks that arm
*lower*:

| | AP | Precision | Recall | F2 | **Public flag rate** |
|---|---|---|---|---|---|
| tfidf+lr real-only (selected arm) | **0.720** | **0.484** | 0.862 | 0.746 | 0.349 |
| tfidf+lr real+edgar (exploratory) | 0.660 | 0.415 | **0.976** | **0.768** | **0.043** |

A reader with only the frozen internal table picks the arm that is eight times
worse at the actual task. That is what this report is about.

#### 4.1a The fix is a register trade, not better detection — and we nearly recommended it

**This correction came from an external audit and it changes the
recommendation, so it is stated before anything is built on the 4.2%.** The
EDGAR-trained arm does not make fewer mistakes. It makes *different* ones.

As first measured — **all three rows below are PRE-R-39 and superseded; the
current figures are in the next block.** The "matched at 0.969" was also not
an experiment but a coincidence, as the following paragraphs explain:

| ~~measure~~ | ~~real-only~~ | ~~real+edgar~~ |
|---|---|---|
| ~~flag rate on EDGAR filings~~ | ~~0.408~~ | ~~0.042~~ |
| ~~flag rate on innocuous internal prose~~ | ~~0.155~~ | ~~0.323~~ |
| AUC separating internal-negatives from EDGAR-negatives (*both gold-negative*) | 0.231 | **0.891** |

(The AUC row is **not** superseded: it measures how separable the two
known-negative populations are under each arm's scores, and it is the
weights-level evidence for the register reading rather than a flag rate.)

**Training on public negatives cuts the public-filing flag rate eight-fold and
more than doubles the false-alarm rate on ordinary internal business prose** —
the text the tool is actually pointed at. It has not learned confidentiality
better; it has learned where SEC filing prose sits on the score axis, and the
RCPS recalibration then dropped the threshold from 0.338 to 0.096 to hold
recall.

Two cautions about that table before the next one. Its "recall matched at
0.969" is **not** a matched-recall experiment: both arms happen to flag 31 of
the 32 positives in the calibration set at their own frozen thresholds. And
its negatives are the **251 calibration paragraphs**, the very set the RCPS
threshold was fitted on, so its flag rates are optimistically biased. The
table below uses **held-out** negatives instead — the 518 UCSF paragraphs
that two independent annotators both labelled negative — at the same frozen
thresholds:

| arm | its threshold | **innocuous internal prose (UCSF, 518)** |
|---|---|---|
| **tfidf+lr real-only** (selected) | 0.354 | **0.137** [0.109, 0.167] |
| tfidf+lr real+edgar (exploratory) | 0.095 | **0.809** [0.770, 0.846] |
| tfidf+lr mixed | 0.248 | 0.417 [0.371, 0.464] |
| embed+mlp real-only | 0.355 | 0.676 [0.637, 0.714] |
| length-only | 39 | 0.141 [0.109, 0.174] |
| keyword-rule | 0.0001 | 0.002 [0.000, 0.006] |

**At the thresholds these arms would actually ship with, the EDGAR-trained
model flags 81% of internal prose that two annotators agreed discloses
nothing** — against 13.7% for the arm we selected. That is a **5.9×** trade on
held-out negatives.

Two notes on that number, because it moved. It is measured after the
redaction-placeholder fix described in §2; before that fix the same contrast
read 0.259 against 0.846, a 3.3× trade. The fix helped the selected arm far
more than the EDGAR-trained one, which roughly doubled the gap between them
while leaving its direction untouched. And the selected arm is now narrowly
better than the trivial length baseline on this slice (0.137 against 0.141),
where before the fix it was clearly worse (0.259 against 0.141) — the leak was
what made the proposed model look worse than counting words.

So the accurate summary of the fix is this: **the EDGAR flag rate falls
eight-fold while the flag rate on the actual deployment surface more than
triples.** Training on public negatives is a *register relocation* — it moves
false alarms off a corpus nobody would point the tool at and onto the one it
would actually read.

This slice also supports the selection on a criterion the arm was never
selected against. Among learned arms `tfidf+lr real-only` is much the lowest
at 0.137, against 0.676 for `embed+mlp real-only` at a comparable threshold
— a factor of five. (Two other learned arms are also below 50%, `embed+mlp
mixed` at 0.334 and `tfidf+lr mixed` at 0.417, so "lowest" is the claim here,
not "uniquely under a half".) The headline arm was chosen on within-corpus
average precision, before this slice existed.

*Two caveats.* Agreement-only labels exclude the 73 adjudicated
disagreements, biasing the negative set toward easy negatives, so every rate
in that table is a **floor** — a floor for both arms, so the ratio remains a
fair comparison. The `length-only` baseline's 0.141 on this slice
looks competitive and is not: the table fixes thresholds rather than recall,
and once recall is matched on the calibration half that arm reaches only
0.588 recall on test against every learned arm's 0.848–0.904. Its low flag
rate is a failure to fire, not selectivity (R-45).

The learned weights say the same thing without ambiguity. The 25 most
*negative* features of `real+edgar` are pure 10-K register — `2025` (−1.012),
`of`, `company`, `the company`, `2024`, `products`, `million`, `in 2025`,
plus the nominalisation character n-grams `tio`, `tion`, `ation`. The
`real-only` arm's negative tail contains no filing vocabulary at all: it is
custodian names and conversational register (`simcoe`, `mark`, `you`,
`we ve`, `kind of`, `azure`). **The register axis appears only when EDGAR
enters training.**

This is precisely the domain shortcut our own source-probe work warned about
(DECISIONS.md U-1 and R-1) — and the irony is instructive: we ran that probe on
exhibits-versus-UCSF and never on exhibits-versus-EDGAR, which is where it
would have fired loudest.

**What survives, and what does not.** The headline finding survives intact: a
within-corpus evaluation cannot see the false-alarm rate, the selected arm
flags 34.9% of public filings, and the internal table ranks the alternative
below it. **What does not survive is the prescription.** We cannot report
"train on public negatives" as the fix. The honest statement is that an
external all-negative slice *diagnoses* the problem cheaply, and that the
obvious remedy trades one false-alarm population for a larger one. A
deployable fix would need negatives in the *internal* register — which is
what the UCSF measurement above begins, and what we do not have at scale.

A note on the intervals, since an audit questioned them. The EDGAR slice is
**12 companies × 3 sections** of one 10-K each, not 36 independent documents.
The first intervals this project published resampled sections, which treats
three sections of one filing as independent draws. **Every EDGAR interval in
this report now comes from a two-stage draw** — companies with replacement,
then sections within each drawn company — recorded in the artifact as
`ci_cluster_unit: company>section (two-stage)`. So the selected arm's
0.349 **[0.284, 0.405]** and the EDGAR-trained arm's 0.043 **[0.025, 0.066]**
are already the hierarchical figures, not section-level ones.

Two findings from fixing this are worth keeping, because one of them is
counter-intuitive. The hierarchical interval is **wider** than the
section-only one, as expected. But resampling **companies alone** is
**narrower** (0.80×), not wider — so an auditor's instinct to "cluster at the
higher level to be conservative" would have produced a *tighter* headline
interval in response to a request for a more conservative one. Two sessions
implemented the estimator independently and agreed to within Monte Carlo
noise.

Why company-only is narrower: the variance lives at the section level, and
section *type* drives it. **Measured 2026-12-09, pre-fix, and kept at that
date deliberately** — 0.512 of Item 7 (MD&A) paragraphs flagged against 0.214
of Item 1. These are the figures the estimator choice was made on; replacing
them with post-fix values would imply the choice rested on evidence that did
not exist when it was made.

All three estimators rest on 12 or 36 clusters, where percentile-bootstrap
coverage is poor; that caveat matters more than which interval is quoted.

#### 4.1b The obvious alternative explanation, tested and rejected

A 34.9% flag rate on a new document genre invites a deflationary reading: the
model never learned paragraphs at all, it learned to recognise *documents*,
and a whole unfamiliar genre therefore trips it wholesale. That reading would
make the result a statement about domain shift rather than about false
alarms, and it is plausible on independent grounds — **85-89% of documents in
our own corpus carry a single label throughout** (limitation 15), so a
document-level shortcut is available and would score well.

We tested it. For each arm we computed the observed standard deviation of the
per-section flag rate across the 36 filing sections, divided by the
standard deviation expected if flagging were independent Bernoulli within
each section. **The unit matters and we got it wrong first:** the EDGAR
slice is **12 companies x 3 sections** (Item 1, Item 1A, Item 7 of one 10-K),
not 36 independent documents. Three sections of the same filing are not
independent draws, so every EDGAR interval first reported here — including
[0.354, 0.454] — was **too narrow**, and the dispersion unit was mislabelled
"documents". Found by an external audit; corrected to company-level
resampling. The flag RATES are unaffected; only their intervals move, and
they move wider. Twelve clusters is very few, so the corrected intervals are
correspondingly wide and approximate — which is the honest resolution of this
slice rather than a regression. A ratio of 1.0 means paragraph-level decisions; a large ratio means
whole documents move together.

| arm | flag rate | section dispersion | sections silent | mixed | saturated |
|---|---|---|---|---|---|
| **tfidf+lr real-only (selected)** | 0.349 | **1.49** | 0.028 | **0.972** | **0.000** |
| tfidf+lr real+edgar | 0.043 | **1.06** | **0.472** | 0.528 | 0.000 |
| tfidf+lr mixed | 0.752 | 1.98 | 0.028 | 0.972 | 0.000 |
| embed+mlp real-only | 0.803 | **2.71** | 0.028 | 0.917 | 0.056 |
| embed+mlp mixed | 0.828 | 2.19 | 0.028 | 0.972 | 0.000 |
| keyword-rule | 0.010 | 0.81 | 0.694 | 0.306 | 0.000 |

**The deflationary reading fails for the served arm.** It flags two paragraphs
in five, scattered across 97.2% of filing *sections*, at a dispersion ratio
of 1.53 — and **not one section is flagged wholesale.** That is not a model recognising a
genre. It is a genuine per-paragraph false-alarm rate, firing inside almost
every document it reads. R-19 therefore stands on its own mechanism.

Two subsidiary findings fall out of the same table, and both matter more than
the test that produced them:

**The document-recognition failure is real, but it lives in the embedding
family.** `embed+mlp` arms disperse at 2.15-2.67, with the real-only arm
saturating 8.3% of filings outright. So the shortcut we hypothesised exists
in this project — just not in the arm we selected. Anyone reusing the
embedding arm should know that.

**The false-alarm rate decomposes, and after the placeholder fix the larger
part IS a genre artifact.** EDGAR confounds two properties — its paragraphs
are public *and* they are formal filing prose — so the 34.9% could have been
either. Scoring
the same arm at the same threshold on 518 UCSF paragraphs that both
annotators labelled negative holds the register constant: internal
consulting and pharmaceutical memos, the same genre as the training
positives. It flags **0.137** [0.109, 0.167] against
**0.349** [0.284, 0.405] on EDGAR. The intervals do not overlap, so
**21.2 of the 34.9 points — about 61%, the majority — are register**, and
treating EDGAR's figure as a clean estimate of deployed false alarms
overstates it substantially.

**This conclusion inverted when the redaction placeholder was stripped
(§2), and the inversion is worth stating plainly.** Before that fix the two
rates were 0.408 and 0.259, making register roughly 15 of 40.8 points — a
minority — and the report concluded that the larger part was real. The leak
was inflating the internal-prose rate specifically, because the placeholder
occurs only in produced exhibits and never in UCSF or EDGAR. With it removed,
most of the EDGAR false-alarm rate **is** a genre artifact.

**What survives, and it is still the finding.** The residue is not zero: the
system flags roughly **one in seven** paragraphs of ordinary internal
business prose that two independent annotators agreed discloses nothing. That
is measured on text in the same register as the training positives, so it is
not an artifact of comparing litigation exhibits against SEC filings — it is
just smaller, and a smaller share of the headline number, than this report
previously claimed. (Secondary per-document figures are not comparable
between the two slices: UCSF documents here average 2.4 paragraphs against
roughly 99 for an EDGAR filing, so silent and saturated fractions are
dominated by tiny documents. The flag rate and its document bootstrap are the
robust quantities. Labels are agreement-only, excluding 73 disagreements,
which biases the set toward easy negatives and makes 0.137 a floor.)

The UCSF labels are now written into `paragraphs_ucsf.parquet` — 575 of 648
paragraphs, 57 positive (9.9%), across 233 documents — carrying
`label_source = "annotator_agreement"` rather than `"adjudicated"`. The
distinction is load-bearing: `"adjudicated"` asserts that disagreements were
*resolved*, which is what makes it the gold column for the headline slice,
and on this corpus they were not. The 73 disagreements are left unlabelled
rather than tie-broken, because resolving them by preferring one annotator
would bury exactly the paragraphs where the two criteria diverge — and R-29
shows those criteria differ systematically rather than randomly. **This
changes no reported number:** UCSF has never been in a training path (O-7),
`55_training_mix.py` reads only the synthetic, exhibit and EDGAR shards, and
the frozen exhibit digest is bit-identical before and after
(`da1b7052da5d`).

**The fix changes the character of the errors, not merely their count.** The
`real+edgar` arm disperses at 1.05 and leaves **47.2% of filings entirely
silent**, against 2.8% for the selected arm. A filter that is quiet on half
the documents it sees is qualitatively different from one that fires in all
of them, and the internal table — which ranks this arm *lower* — cannot see
that difference either.

Three things must be said precisely about it. The exploratory arm is
**exploratory**: it arrived after the test set was unblinded, it is outside the
pre-declared family, and its comparisons carry no significance claim. The
false-alarm slice was **frozen before it was scored** (digest `32d09f281a4c`,
16:06, commit `bcb15c1`) precisely so the number cannot be the product of
fetching corpora until one flattered the model. And the pre-declared
comparison stands exactly as reported — it was internally valid and it
measured the wrong thing for deployment, which is a different criticism.

### 4.2 What the target was worth, before any of our numbers

The project's stated goal was recall >= 0.90 at precision >= 0.75, on
paragraphs. **No published result on real hand-labelled paragraphs reaches
that pair.** The nearest work to this task — deliberative-process paragraphs
from a government email corpus — peaks at **P 0.802 / R 0.872**, and that is
its best case: one custodian, two reviewers labelling in consensus, in-batch
cross-validation, and roughly half the paragraphs positive. Its ordinary
in-domain figures are F1 near 0.70 (SVM P 0.672 / R 0.722; LR P 0.632 /
R 0.799). Train on one custodian and test on another and F1 falls to
0.51-0.57, for example **P 0.437 / R 0.832**
([Baron, Sayed & Oard 2020](https://arxiv.org/pdf/2011.07203)).

Related tasks agree. Monsanto golden sentences reach F1 38-62.5
([Timmer et al. 2022](https://ar5iv.labs.arxiv.org/html/2203.06793));
deliberative-process sentences give BERT P 0.73 / R 0.71
([Larooij & Graus 2026](https://arxiv.org/pdf/2605.10211v1)); TREC 2010
privilege peaks at F1 0.408 and reaches recall 0.715 only at precision 0.264
([TREC 2010 Legal Track](https://trec.nist.gov/pubs/trec19/papers/LEGAL10.OVERVIEW.pdf)).
The results that do clear 0.90 on both axes are on synthetic benchmarks
(TorchSight: P 0.909 / R 1.000 on 100 generated documents, falling to 90.8%
accuracy on a manually adjudicated subset) or on documents pre-filtered to
contain an explicit "confidential" cue (Park 2010: P 0.906 / R 0.860, where
simply trusting the cue gives R 1.000 at P 0.572).

**So the floor-pair was never calibrated to this task.** It is a reasonable
product requirement and an unmet research target, and saying so is not an
excuse — it is the frame the results should be read in. What this project can
contribute is not another score in the nineties on generated text. It is a
measurement of **where the precision ceiling actually sits at recall near
0.90, on real once-confidential business documents**, with document-level
intervals, a declared threshold rule, and the labelling agreement reported
beside it. Published work measures this on synthetic data, on a single
custodian, or not at all.

### 4.3 Primary metric

**Declared after the results were seen, and the record says so.** F2 was
pre-declared: `significance.PRE_DECLARED_COMPARISONS` is in the tree from
commit `eee8051` (01:11), before any test scoring. Average precision was
adopted as the primary summary in `55db0c0` (13:25), after the headline landed
in `a891c04` (10:51), for the reason recorded in P-7. An earlier draft of this
section called it "declared before the results"; that was false and `git log
-S` on the sentence proves it. Both metrics rank the same arm first
(AP 0.720 and F2 0.7595), so the change did not select a different winner —
but it did convert a missed recall floor into a non-issue, which is why the
honest version has to be stated plainly rather than framed as foresight.

**Average precision is the primary metric.** The reason is the deliverable,
not the numbers: the system puts paragraphs into a human-review queue and
reports a proportion, so what a user consumes is the **ordering** of
paragraphs. Average precision scores that ordering across all thresholds; F2
at one operating point does not. R-11 shows the two come apart — the training
mix separates on average precision and not on F2 at the threshold.

The floor-pair is still reported against every arm, as the original target.

### 4.4 Headline result

Frozen test slice: **1,100 paragraphs, 242 documents, 376 positive
(prevalence 34.2%)**, digest `c7aa27d9b906`. Thresholds fixed on real
validation paragraphs by RCPS. Intervals are document-level bootstraps over
10,000 resamples.
(`results/tables/training_mix_{results,intervals}.md`.)

| Model | Recall | Precision | AP |
|---|---|---|---|
| all-positive (floor) | 1.000 | 0.342 [0.273, 0.424] | 0.342 |
| all-negative (floor) | 0.000 | — | 0.342 |
| keyword rule | 0.231 [0.129, 0.346] | **0.731** [0.540, 0.867] | 0.439 |
| length-only (>= 39 words) | 0.753 [0.647, 0.858] | 0.491 [0.390, 0.608] | 0.532 [0.412, 0.694] |
| tfidf+lr, synthetic-only | 0.981 [0.966, 0.994] | 0.367 [0.295, 0.451] | 0.496 [0.379, 0.626] |
| embed+mlp, synthetic-only | 0.949 [0.920, 0.973] | 0.358 [0.284, 0.445] | 0.456 [0.345, 0.579] |
| tfidf+lr, mixed | 0.920 [0.886, 0.950] | 0.422 [0.343, 0.511] | 0.704 [0.606, 0.795] |
| embed+mlp, mixed | 0.918 [0.886, 0.946] | 0.423 [0.342, 0.516] | 0.656 [0.537, 0.770] |
| **tfidf+lr, real-only** | 0.862 [0.806, 0.917] | **0.484** [0.396, 0.585] | **0.720** [0.636, 0.804] |
| embed+mlp, real-only | **0.989** [0.976, 1.000] | 0.375 [0.303, 0.458] | 0.696 [0.599, 0.801] |

**Two baseline caveats belong before any model claim.**

*The keyword rule's operating point is hand-set, not calibrated.* It flags "any
marker present", which is what a keyword rule is. It could not be calibrated:
the rule matches 3.4% of validation paragraphs, so its maximum achievable
recall there is 0.208 against an RCPS target of 0.90, and the declared
procedure would drive its threshold to zero and make it a duplicate of
all-positive. So its 0.731 precision is a real operating point, but an F2
comparison between it and a calibrated arm carries that difference inside it.
The threshold-free comparison below is the one that does not.

*A word-count threshold matches the best model's precision.* `length-only`
reaches **precision 0.491 at recall 0.753** against the best trained arm's
0.484 at 0.862. It is calibrated by RCPS like the trained arms, because word
count has a real score range. This is the most uncomfortable row in the table
and it stays: a trained model has to beat length, not merely the trivial
floors. It does, but on ranking rather than on precision — paired AP difference
+0.188, 95% CI [0.064, 0.278], excluding zero.

Why length carries signal is a segmentation artifact and is disclosed, not
fixed: `text/segment.py` splits on blank lines only, so the longest
"paragraph" in the frozen slice runs to about 25,900 words, and a long block
has more chances to contain something confidential. Re-segmenting would
invalidate every label and the frozen digest.

**On average precision, the primary metric, `tfidf+lr real-only` leads at
0.720 — and it is not distinguishable from `embed+mlp real-only` at 0.698.**
Their intervals overlap almost entirely ([0.636, 0.804] against
[0.600, 0.802]) and the pre-declared test puts the model-family difference at
p = 0.998. Reporting the higher point estimate is not a claim that it won, and
the report should not make one.

**Two operating points, because they answer different questions.** For the
best-ordered review queue: `tfidf+lr real-only`, AP 0.720, precision 0.484 at
recall 0.862. For the highest recall: `embed+mlp real-only`, recall 0.989,
paying for it in precision (0.375). Presenting one and hiding the other would
be selection by hindsight.

Note the phrasing on the primary arm's recall: its interval is
[0.846, 0.939], which **contains 0.90**. It is *not distinguishable from* the
0.90 floor — neither "meets" nor "misses" it, and the report should not say
either.

**Against the original target of recall >= 0.90 at precision >= 0.75: five of
six trained arms reach the recall. None reaches the precision.** The best is
0.484. The only configuration near 0.75 is the keyword rule at 0.731 — whose
operating point is **hand-set, not calibrated**: `55_training_mix.py:142`
gives every non-trivial baseline a bare literal threshold of `0.0001`, so the
keyword rule never went through the RCPS calibration that
`models/keyword.py:227` and its `predict_proba` docstring both claim for it.
That matters for the one significant result: the rule matches only 30 of 873
validation paragraphs (coverage 0.034), so under the declared RCPS procedure
its recall target is unreachable, the documented fall-back selects the
smallest candidate threshold, and it flags everything — becoming
indistinguishable from the all-positive floor at F2 0.722. The pre-declared
comparison that survives Holm would then be +0.024 F2 rather than +0.477, the
same order as the two comparisons that returned p = 0.998 and p = 0.542. The
`tfidf+lr` versus all-positive contrast on **AP** (0.720 against the 0.342
floor) is the claim that does not depend on this, and is the one to lead with.
The keyword rule's 0.731 precision is reached by flagging almost nothing
(recall 0.231, 30 of 873 validation paragraphs matched). Read it as the
behaviour of a rule with near-zero coverage, not as a precision result.

**The headline sentence of the report.** *A within-corpus evaluation cannot
see the failure mode that decides whether this is deployable, and the fix
costs one external all-negative slice.*

Everything above this line was measured on a slice whose negatives come from
the same documents as its positives. That evaluation is internally valid and
structurally blind to false alarms on text unlike the training corpus. When
the selected arm — `tfidf+lr [real-only]`, the best on average precision among
the pre-declared arms — is
pointed at 3,576 paragraphs of ordinary 2025-26 SEC filing prose, every one a
known negative, it flags **1,247 of them: a false-alarm rate of 0.349**
[0.284, 0.405]. One paragraph in three of routine public business writing.

The finding is not that number on its own. It is that **the frozen internal
table ranks the fix below the problem**:

| | AP | Precision | Recall | F2 | Public flag rate |
|---|---|---|---|---|---|
| tfidf+lr real-only | **0.720** | **0.484** | 0.862 | 0.746 | 0.349 |
| tfidf+lr real+edgar *(exploratory)* | 0.664 | 0.420 | **0.973** | **0.770** | **0.042** |

Lower average precision, lower precision, higher recall, the best F2 of any
arm, and **a tenth of the false alarms**. A reader with only the internal
table cannot see the eight-fold gap in the false-alarm rate at the task the system exists to
do. That is a result about evaluation design, not about these two models.

Three things stated precisely rather than glossed. The `real+edgar` arm
arrived after unblinding, sits outside the pre-declared family, and carries no
significance claim. The public slice was frozen with its own digest and
timestamp (`32d09f281a4c`, 16:06, commit `bcb15c1`) **before** it was scored,
so the flag rate cannot have been chosen by trying corpora until one flattered
the model. And the pre-declared comparison stands exactly as reported —
"measured the wrong thing for deployment" is a different and more interesting
criticism than "measured it wrong".

**The earlier conclusion is still true and is now subordinate to this one.** No
configuration is usable as an automatic filter: at an operating point catching
~90% of confidential paragraphs, roughly one flag in two is a false alarm on
the internal slice. That is why the demo flags paragraphs for a human and
reports a proportion rather than returning a verdict. But it understates the
problem, because it is measured where the model is strongest.

**Corroboration, claimed narrowly.** The planning research inferred, before
any of our data was labelled, that recall near 0.90 on real documents would
come with precision between 0.4 and 0.65. The measurement landed inside that.
Claimed as corroboration only, not as a successful prediction: a 25-point band
is wide enough that little would have falsified it. The sharper comparison is
the one above — our P 0.484 / R 0.862, across three cases at 34% prevalence,
sits just above the published **cross-custodian transfer** regime of
P 0.437 / R 0.832, and well below the best same-custodian consensus-labelled
figure of P 0.802 / R 0.872. That is where this task's ceiling is, and it is
the comparison worth defending.

**Lower than the provisional figures, and the reason is reportable.** An
earlier run scored only the 832 paragraphs both annotators agreed on and put
the best arm at AP 0.811. The frozen set gives 0.720. The agreed-only subset
is biased easy by construction, because the 268 disagreements are precisely
the hard cases. That 0.09 gap measures how much a convenience subset flatters
a model.

Report each slice separately with prevalence beside every rate. Slices are
never pooled: precision moves mechanically with the class ratio, and
§"Per-source" below is what happens when that rule is ignored.

### 4.5 State the headline as a measurement, not a certification

At the **planning** stage, claiming recall ≥ 0.90 at one-sided 95% on an
expected 150 positives required a measured 0.947, and at ρ = 0.3 effective n
fell to about 68 and the requirement rose to 0.971. Those are the figures that
justified the design; they are not measurements of the delivered slice.

**Measured on the frozen slice (376 positives):** the document bootstrap gives
recall 0.862 [0.806, 0.917], a half-width of 0.0555 against a Wilson 0.0306 —
an empirical design effect of **2.56**, effective n **147**, and a required
measured recall of **0.941** to certify 0.90. Quote these, not the planning
numbers. The conclusion is the same and is now measured rather than assumed:
this slice cannot certify the target.

So, with the measured values: *"recall 0.862, 95% CI [0.806, 0.917] from a
document-level bootstrap over 242 documents; the slice is too small to
establish the 0.90 floor at conventional confidence."*

The clustering penalty is measured, and it is **not** mild. 376 positives, a
Kish cluster mean of 7.53 (arithmetic 2.17; the largest document holds 25
positives). The reported recall interval [0.806, 0.917] has a half-width of
0.056 against a Wilson half-width of 0.031 at the same n and p, so the
interval this report quotes already embodies a **design effect of 2.56** and
an **effective n of 147 of 376**. Certification would require a measured
**0.941**; the best arm measures 0.862.
(`results/tables/detectable_difference.md`.)

Report the empirical design effect, not the analytic one. The ANOVA route — a
Kish mean of 7.53 with an ICC that now measures **0.000** on positives caught
or missed — gives a variance inflation of **1.00**, i.e. no clustering
penalty at all, against the bootstrap's 2.56. It is the optimistic one by a
wide margin, and an ICC of exactly zero is a sign the single-parameter model
does not fit rather than that the clusters are independent. The document
bootstrap carries dependence that a single ICC cannot express; where they
disagree, the figure derived from the published interval is the defensible
one.

### 4.6 Leakage sensitivity: does the result rest on residual markers?

It does not, and this is measured rather than argued. Production-ID residue
survives the cleaning in **52 of the 1,100** frozen test paragraphs, where
prevalence is **0.692 against 0.324** for the rest. Re-scoring every arm on
the 1,048 clean paragraphs at unchanged thresholds
(`results/tables/leakage_sensitivity.md`):

| Arm | AP, full | AP, clean | Change |
|---|---|---|---|
| tfidf+lr real-only | 0.720 | 0.685 | −0.035 |
| tfidf+lr mixed | 0.708 | 0.674 | −0.034 |
| embed+mlp real-only | 0.696 | 0.669 | −0.027 |
| length-only | 0.532 | 0.501 | −0.031 |
| keyword rule | 0.439 | 0.396 | −0.043 |

Every arm loses 0.03–0.05, the ranking is identical, and the best arm's recall
moves 0.862 → 0.847 with precision 0.484 → 0.465, and average precision
0.720 → 0.685. A result that depended on a
near-deterministic cue would have collapsed unevenly; flat losses are what a
2.4-point prevalence drop produces.

**State the defect anyway.** The residue should not be there. The cleaner's
patterns are literal prefixes and not fuzz-tolerant, so OCR corruption walks
past them, and nothing in the pipeline ever checked whether cleaning removed
too *little* — the over-stripping audit only checks the opposite direction.
That asymmetry is the real finding here.

### 4.7 Statistical protocol

Document-level bootstrap for every headline interval: **10,000 resamples** for
the training-mix and per-category tables this section quotes
(`scripts/55_training_mix.py`), and 2,000 for the single-arm run
(`scripts/50_train_evaluate.py`).

*The 10,000 is now the figure that actually ran. It was 5,000 until
2026-12-09, because the declared count was out of reach while
`document_bootstrap` rebuilt a DataFrame per draw; rewriting it to resample row
indices took 10,000 draws from minutes to 2.6 seconds (verified bit-identical
at a fixed seed), so the declared protocol is honoured rather than amended.*

**RCPS threshold selection uses 600 resamples per candidate threshold**, and
this one is stated as a limitation rather than a detail: RCPS runs one
bootstrap per candidate it scans, up to 201 of them, so its cost is
multiplicative where the headline intervals' is not. At 600 draws the lower
bound that picks the threshold carries Monte Carlo noise of about +/-0.01 —
small against the +/-0.05 recall interval reported, but the threshold is this
project's claimed intervention, so it is described as approximate.

Document-level randomization test (9,999 permutations) as the primary
comparison; McNemar secondary with its assumption stated. Holm correction
over exactly five pre-declared comparisons, one metric (F2), one slice.

Wilson is computed as the labelled independence reference in
`results/tables/detectable_difference.md` (`wilson_half_width_at_target`),
not alongside each row of the headline interval table.

Justification is empirical: on clustered data the document bootstrap gives an
interval more than twice the width of a paragraph-level one, and pooled
McNemar rejected a true null in 11-27% of simulated runs where each model had
document-level strengths.

**Threshold-free comparisons, which are what the headline claim rests on.**
Average precision reads the whole ranking and never sees an operating point,
so an AP difference cannot be an artifact of either the RCPS calibration or
the keyword rule's hand-set threshold. Paired document bootstrap: one
resample, both models scored on it.
(`results/tables/ap_difference_paired.md`.)

| Comparison | AP difference | 95% CI | Excludes zero |
|---|---|---|---|
| tfidf+lr real-only vs keyword rule | **+0.281** | [0.216, 0.352] | **Yes** |
| mixed vs synthetic-only training | **+0.208** | [0.143, 0.270] | **Yes** |
| tfidf+lr real-only vs length-only | +0.189 | [0.065, 0.278] | Yes (exploratory) |
| embed+mlp vs tfidf+lr (real-only) | -0.023 | [-0.101, 0.052] | No |

The pairing is what makes these readable. Marginal AP intervals that overlap
heavily are routinely consistent with a difference that excludes zero, and the
training-mix row is exactly that case. The length-only row is marked
exploratory because that baseline was added after the test set was unblinded
and is deliberately outside the Holm family.

**Results of the pre-declared tests** (`results/tables/significance_tests.md`,
`holm_correction.md`):

| Comparison | F2 difference | p (randomization) | Holm-adjusted | Significant |
|---|---|---|---|---|
| tfidf+lr real-only vs keyword rule | +0.477 | < 0.0001 | **< 0.0005** | **Yes** |
| embed+mlp vs tfidf+lr (real-only) | +0.00007 | 0.998 | 1.000 | No |
| mixed vs synthetic-only | +0.009 | 0.542 | 1.000 | No |
| fusion vs best single | not run (cut) | 1.0 | 1.000 | No |
| bge-small vs MiniLM | not run (cut) | 1.0 | 1.000 | No |

**The family was kept at five.** Two comparisons were cut after declaration
but before the test set was unblinded, and they enter at p = 1.0 — not run,
therefore not rejected. Shrinking the family to three after seeing the data
would have loosened Holm on exactly the comparisons that remained.

**What this establishes, precisely.** The trained model beats the keyword rule.
That is the only comparison of the five that survives correction. Model family
is not distinguishable, as predicted in advance from the power arithmetic.

**And one claim it corrects.** Average precision separates the training mixes
with non-overlapping intervals, but F2 at the frozen threshold does not
(p = 0.49). Both are true, and the resolution is not a fudge: average
precision measures the whole ranking, while F2 at a calibrated threshold is
dominated by recall, and every arm already exceeds 0.92 recall. The defensible
statement is that the training mix buys a better **ordering** of paragraphs —
which is what a human-review queue actually consumes — and does not measurably
change F2 at one operating point.

**The secondary test measures a different thing, and the gap between them is
the point.** On the embedding-vs-TF-IDF comparison McNemar's mid-p returns
**p = 1.3e-34** where the randomization test returns **0.998**. Both are
correct. They disagree because they are not testing the same quantity:
McNemar's discordance is defined on *correctness*, so it tests **0/1
accuracy**, while the randomization test is run on the F2 difference. Those two
arms sit at very different operating points — recall 0.987 at precision 0.377
against 0.862 at 0.484 — so accuracy differs substantially on the 724
negatives while F2 ties to five decimals (difference 0.00007). A reader who
takes the 1.3e-34 as evidence about the F2 difference has read an answer to a
question nobody asked; the column is now named `p_mcnemar_mid_accuracy` for
that reason.

Clustering compounds it rather than causing it. McNemar treats 349 discordant
paragraphs as independent trials when they sit inside 242 documents whose Kish
mean cluster size is 7.53, and the protocol's own simulation put its rejection
rate at 11-27% under a true null with document-level structure. So the exponent
should not be read to three significant figures in any case. We report the
randomization test as primary for exactly this reason, which was declared
before the data existed.

### 4.8 Shortcut diagnostics — run before the freeze

| Probe | Result | Reading |
|---|---|---|
| Source probe, raw text | AUC 0.969 | Corpora are separable |
| Source probe, entities masked | AUC 0.960 | Masking removes 0.009 |
| OCR noise, exhibits vs UCSF | 1.733 vs 1.755 per 100 tokens | **No gap** |
| Length only | AUC 0.610 on val (**UNDER-MEASURED — see below**) | **Superseded.** Ranking by `n_words` directly gives AUC 0.730 / AP 0.532 on the frozen test slice |
| Keyword only | AUC 0.601, coverage 0.034 | Obvious words reach 3.4% |
| Label-shuffle control | AUC 0.473 | **Passes**; harness does not leak |
| Marker ablation | recall 0.960 → 0.960, drop **0.000** | No reliance on markers |

`results/tables/source_probe.md` and `shortcut_battery.md`, from
`scripts/56_shortcut_battery.py`; run on unfrozen paragraphs, since two probes
refit on the rows they score.

**Interpretation.** The two corpora are separable, but largely by subject
matter rather than by collection artifacts: masking organisations, products,
emails and URLs removes only 0.009 AUC, and what remains is `ad`, `revenue`,
`search`, `competition` against `opioid`, `pharma`. State one caveat honestly
— the masking is partial, and the surviving features include person names
(`ravi`, `arnie`, `rob`) that it does not catch, so the residual is subject
matter *plus* unmasked names, not subject matter alone.

This bounds **generalisation**, not the headline: the headline slice is
exhibits only, so both classes share documents, companies and text pipeline.

Two results here are worth more than the source probe. **Text quality is
measurably not a confound** — a useful null, and confirmed independently by
the per-source precision breakdown below. And **the marker ablation costs zero
recall**. That is evidence about author-typed confidentiality *words*, and it
should not be read as evidence about production IDs, which is a different
leak. **The Bates leak is not closed**: 27 of the 1,100 frozen test
paragraphs (2.5%) still carry a production ID and are 96.3% confidential
against 32.6% for the rest. See limitation 21.

### 4.9 Per-category recall

Best arm, frozen slice, document-bootstrap intervals, raw counts beside every
rate. Descriptive and deliberately **not** Holm-corrected.
(`results/tables/per_category_{results,intervals}.md`.)

| Category | Positives | Recalled | Recall | 95% interval | Share |
|---|---|---|---|---|---|
| unreleased_financials | 53 | 49 | 0.925 | [0.833, 0.984] | 14.1% |
| legal | 26 | 24 | 0.923 | [0.800, 1.000] | 6.9% |
| deal_terms | 66 | 60 | 0.909 | [0.840, 0.970] | 17.6% |
| strategy_ma | 120 | 106 | 0.883 | [0.814, 0.952] | 31.9% |
| personnel | 7 | 6 | 0.857 | [0.571, 1.000] | 1.9% |
| product_ip | 104 | 79 | 0.760 | [0.653, 0.866] | 27.7% |

> **SUPERSEDED** (2026-12-12). Four of these six rows and both conclusions
> drawn from them were from the pre-R-39 run. The previous table gave
> `deal_terms` 0.970 [0.921, 1.000], `strategy_ma` 0.900 [0.839, 0.960],
> `product_ip` 0.808 [0.712, 0.900] and `personnel` 1.000 [1.000, 1.000], and
> the prose built a hypothesis on a non-overlap and an argument on a zero-width
> interval. Neither survives the current artifact. Recorded rather than
> silently replaced, because the shape of the error is instructive: both
> conclusions were the kind that a stale figure makes *more* interesting, not
> less, which is why nobody re-checked them.

`product_ip` is the weakest category and the second largest — 104 of 376
positives, recall 0.760. **No per-category gap here is distinguishable from
noise.** Its interval, [0.653, 0.866], overlaps `deal_terms` at [0.840, 0.970],
and every other pair overlaps too. An earlier draft claimed the
`product_ip`/`deal_terms` pair did not overlap and offered an explanation for
it; that claim came from a superseded figure, and it was additionally the one
non-overlapping pair out of fifteen, selected after seeing the table and
uncorrected. The ordering above is worth reporting; the gaps are not worth
interpreting.

`personnel` must not be read as a result either way. Seven positives, six
recalled, and an interval 0.43 wide — from 0.571 to 1.000 — which is what seven
positives clustered in seven documents can support and no more. The row stays
because dropping a category for being uninformative hides that the project
cannot say anything about it.

### 4.10 Per-source precision, and why slices are never pooled

| Source | Paragraphs | Positives | Prevalence | Precision | Recall | Precision / own floor |
|---|---|---|---|---|---|---|
| doj_google_2020 | 256 | 88 | 0.344 | 0.490 | 0.852 | 1.43x |
| doj_google_2023 | 588 | 272 | 0.463 | 0.572 | 0.886 | 1.24x |
| ftc_microsoft | 256 | 16 | 0.063 | 0.084 | 0.500 | 1.35x |

> **SUPERSEDED** (2026-12-12). Every precision and recall in this table was
> from the pre-R-39 run (0.464/0.875, 0.568/0.915, 0.096/0.625), and the
> conclusion the section drew **reversed**: the previous text asserted that FTC
> Microsoft had "the *highest* precision relative to its own all-positive
> floor, 1.54x". On the current artifact its lift is 1.35x, which is the
> middle of the three, and the highest is DOJ 2020 at 1.43x. The argument
> below is rebuilt on what the artifact actually shows rather than patched.

This tests a specific alternative explanation for the precision miss: FTC
Microsoft exhibits have much worse text layers (the per-document usability
gate rejected 88 of 124 of them, against 14 of 220 for DOJ 2020), and a bad
text layer could manufacture false positives.

**The base-rate explanation holds, but on different evidence than we first
claimed.** Absolute precision varies almost sevenfold across the three sources,
0.084 to 0.572, and tracks prevalence closely: 0.063, 0.344, 0.463. The lift
over each source's own all-positive floor is far more stable — 1.24x, 1.35x,
1.43x — with no monotone relation to prevalence and no outlier. So what moves
between sources is overwhelmingly the floor, not the model's performance
relative to it, and FTC Microsoft's 0.084 is what a prevalence of 0.063 implies
rather than a text-layer artifact. The invariance of the lift is the evidence;
FTC having the largest lift never was, and was not true.

**Recall is the place where the bad text layer may show.** FTC Microsoft's
recall is 0.500 against 0.852 and 0.886 for the two DOJ sources. That is the
one number in this table consistent with degraded text costing the model
positives rather than manufacturing false ones. It rests on 16 positives, so we
report it and draw nothing from it.

The methodological point generalises and is worth stating: a precision
compared across slices of different prevalence is not a comparison at all
without the floor printed beside it.

### 4.11 Inter-annotator agreement

Reported from the **human-human** sample only. Agreement between two LLM
annotators at temperature 0 is not a reliability coefficient — two
deterministic decoders have no sampling variability to measure — and is
reported separately as a consistency check.

> **SUPERSEDED** (measured 2026-12-11, commit `f0bd8da`). This section
> previously read: *"Expect human κ of 0.6-0.7; trained professionals on a
> comparable task reached 0.67, and above 0.75 would be a red flag for
> construct collapse."* That was a prediction made before the sample was
> labelled. It is wrong, and the measurement below is what replaced it. The
> prediction is kept here rather than deleted because what it got wrong is
> itself the result.

Three team members labelled the blind 60-paragraph sample independently,
without seeing each other's answers or any model label
(`scripts/49_human_reliability.py`, `results/tables/human_reliability.csv`).
Each pair overlaps on 57-59 paragraphs, above the guideline's floor of 50.

| Pair | κ | 95% CI | κ_max | Fraction attained |
|---|---|---|---|---|
| 1 vs 2 | **0.376** | [0.098, 0.630] | 0.931 | **40.4%** |
| 1 vs 3 | **0.180** | [−0.116, 0.474] | 0.893 | **20.1%** |
| 2 vs 3 | **0.067** | [−0.223, 0.377] | 0.963 | **6.9%** |

Pairs are reported separately and not pooled: averaging over pairs whose base
rates differ would describe no annotator. One pair, 1 vs 2, falls inside the
0.33-0.67 band published for comparable judgements; the other two fall below
every figure we found in the literature.

**Labeller 3 reported being unwell on the day of labelling, in writing and in
their own words, before their labels were pushed and before any κ was
computed.** A sensitivity analysis excluding them is in
`results/tables/human_reliability_excluding_3.csv`, with the reason recorded
in its manifest. It leaves the conclusion intact: the two remaining
labellers, both of whom completed the guideline's pilot step, reach κ 0.376 at
40.4% of attainable. The exclusion changes which figure is foregrounded, not
what the measurement says, which is why the three-labeller figure above is the
primary one.

**What this costs the project.** Every precision and recall figure in §4 is
scored against gold labels that three humans, working from the same frozen
guideline, could not reproduce among themselves. That does not make the model
numbers wrong — they are consistent, and the threshold was never fitted on
test — but it bounds what they mean. We are measuring agreement with one
particular labelling of a construct, not recovery of a stable ground truth.
Limitation 28 in §5 carries this.

#### 4.11a The *machine* annotators differ on where to cut; the humans differ on which paragraphs

Read this section as a claim about the two LLM annotators only. The same
decomposition applied to the human labellers in §4.11 gives the opposite
answer, and the contrast is set out at the end of this section. The heading
previously read "The annotator disagreement is a threshold difference, not
label noise", which the human measurement of 2026-12-11 showed to be true of
the machines and false of the people.

| | test | val |
|---|---|---|
| Cohen's kappa | 0.508 | 0.353 |
| **kappa_max given the observed marginals** | **0.544** | **0.365** |
| **fraction of attainable kappa reached** | **93.3%** | **96.6%** |
| disagreements running one direction | 258/268 = **96.3%** | 207/209 = **99.0%** |
| stricter annotator's positives nested in the looser's | **96.6%** | **97.8%** |
| McNemar chi-square, marginal homogeneity | **229.5** | **201.1** |

Annotator A's positive set is almost a *subset* of annotator B's. The two agree
on which paragraphs are more confidential and differ on **where they cut**. The
kappa shortfall is therefore almost entirely a marginal (base-rate) difference
and almost none of it is item-level noise — the named phenomenon is the bias
paradox of Cohen's kappa (Feinstein & Cicchetti 1990), and in signal-detection
terms a criterion shift rather than a sensitivity difference.

**Against published human agreement on comparable judgements**, 0.508 is
unremarkable: expert UK government sensitivity reviewers reached Cohen's
kappa 0.5525 on 150 double-judged records (McDonald, Macdonald & Ounis, ECIR
2014); expert TREC assessors 0.45-0.51 (Voorhees 2000, recomputed by Webber
2012); two FOIA-expert attorneys on paragraph-level deliberative-process
privilege 0.67 (Baron, Sayed & Oard, ACM JOCCH 2021); and twelve trained law
students on the Text Anonymization Benchmark's "confidential attribute" 0.30
*at 0.97 observed agreement* (Pilán et al., Computational Linguistics 2022).
Our figure is machine-machine and is **not** comparable like-for-like to any of
these; it is reported beside them as context, never as a reliability
coefficient.

**What this does not license.** We do not claim annotator agreement bounds
achievable precision. No such result exists, and the opposite has been argued
and simulated (Boguslav & Cohen 2017; Richie, Grover & Tsui 2022, which shows models
can exceed inter-annotator agreement). The ceiling argument rests on the
prevalence identity and the flat empirical frontier below, not on kappa.

**The humans invert this, and the inversion is the finding.** The same
decomposition, same formula, applied to the three human labellers:

| | Two LLM annotators | Three human labellers |
|---|---|---|
| κ | 0.508 | 0.067 – 0.376 |
| κ_max given marginals | 0.544 | 0.893 – 0.963 |
| **Fraction of attainable κ** | **93.3%** | **6.9% – 40.4%** |
| Directional asymmetry of disagreements | 0.925 | **0.040 – 0.130** |
| McNemar, marginal homogeneity | χ² 229.5 | **p = 0.68, 0.82, 1.00** |
| Prevalence spread across annotators | 0.10 vs 0.34 | 0.38, 0.41, 0.44 |

Directional asymmetry is |a−b| / (a+b) over the two discordant cells: 0 is
perfectly symmetric disagreement, 1 is entirely one-directional. We report it
in this form deliberately. The more common max(a,b)/(a+b) **cannot fall below
0.5**, so quoting the humans at "52-57% one-directional" beside the machines'
96.3% would invite the reader to hear a modest majority where there is in fact
no directional structure at all. An earlier draft of this section made that
error.

The machines have *far apart* base rates and so almost no room to agree —
κ_max is only 0.544 — and they use nearly all of it. Their shortfall is a
marginal difference: one is systematically stricter, its positive set nearly a
subset of the other's, and they agree on the ranking.

The humans are the mirror image. Their base rates are close, so κ_max sits
near 0.93-0.96 and there is ample room to agree, and they use between 7% and
40% of it. McNemar's exact test cannot reject marginal homogeneity for any
pair (p = 0.68, 0.82, 1.00), and the directional asymmetry of their
disagreements is 0.040 to 0.130 — that is, approximately zero. Neither
labeller in any pair is the stricter one. They are not drawing the same line
in different places; they are disagreeing about *which paragraphs* are
confidential.

One pair is distinguishable from chance and two are not: the κ interval
excludes zero for 1 vs 2 ([0.098, 0.630]) and contains it for 1 vs 3
([−0.116, 0.474]) and 2 vs 3 ([−0.223, 0.377]). We do not attach a verbal
band such as "moderate" to any of them, for the reason given in
`src/safedoc/labeling/agreement.py`: the Landis-Koch labels have no
calibration behind them. Note also that the three κ are computed on heavily
overlapping paragraph sets with a shared bootstrap seed, so they are not
independent and must not be differenced or tested against one another.

This is the project's least comfortable result and probably its most
informative. The explanation we had for the machine disagreement — a criterion
shift on a shared underlying judgement — is not available for the humans,
because the structure that supported it is absent. What the human data is
consistent with instead is that paragraph-level business confidentiality,
judged in isolation and without the surrounding document, is a construct that
trained readers working from an eight-page frozen guideline do not apply
consistently. We did not design an experiment to establish that, and we do not
claim it as established; we report that our own reliability sample behaves the
way it would if that were true.

### 4.12 The precision ceiling claim, tightened

The claim is that **no published result on real documents reaches recall >= 0.90
with precision >= 0.75 at paragraph or passage level by automatic
classification**. All three qualifiers are load-bearing: TREC Legal 2008
reports roughly 80% on both, but at document level, on responsiveness rather
than confidentiality, and with a human-in-the-loop Topic Authority.

Evidence, strongest first:

1. **Three method generations, one real corpus, no movement.** Bag-of-words and
   SVM (Baron et al. 2021, best in-domain F1 0.835) to BERT at sentence level
   (Branting et al., *AI & Law* 2023/2025, balanced accuracy 0.72-0.80) to
   frontier-LLM pipelines (Larooij & Graus 2026, 19 operating points at 29%
   prevalence, best recall **0.808 at precision 0.554**). Balanced F1 goes
   0.72 to 0.72. Our recall of 0.862 is above every LLM operating point they
   report.
2. **The prevalence identity.** An all-positive classifier's precision equals
   prevalence exactly. P >= 0.75 at R >= 0.90 therefore demands ~2.2x chance
   precision at our 34.2%, against 1.5x at the 50.8% prevalence where the
   closest near-miss sits (Baron et al., SVM, P 0.802 / R 0.872, N = 447).
   Across ~30 published operating points on that corpus the maximum precision
   at R >= 0.90 is **0.668**.
3. **Cross-task replication.** On the Text Anonymization Benchmark, RoBERTa
   reaches recall 0.906 at precision 0.441 and Presidio precision 0.761 at
   recall 0.707. Different corpus, different unit, same failure shape.

Honest calibration: our lift over the trivial baseline (0.484/0.342 = **1.42x**)
is mid-range, not best — Baron et al.'s BIO reaches 1.93x at recall 0.942. And
**no published work on this task reports average precision**, so our AP 0.720
has no comparator and is not presented as best-in-class.

**That risk is now closed.** Giannella et al. 2024, "Improving Automated
Detection of FOIA Deliberative Process Privilege Content" (*Digit. Gov. Res.
Pract.* 5(2), Article 15, DOI 10.1145/3651226) was the most likely location of
a counterexample: MITRE and Maryland, same Clinton Library corpus, explicitly
aimed at improving the Baron et al. numbers. The publisher PDF was obtained by a team member and read in full on
2026-12-09. **It contains no counterexample.** It adds a fourth method
generation — word-count SVM/LR, then the same classifiers with 24 linguistic
features (modals, subjectivity, aspect, named-entity substitution), then a
fine-tuned BERT — across five leave-one-batch-out splits. Best median MCC is
0.526 and the rest fall between 0.206 and 0.371. No reported operating point
reaches recall 0.90; the highest recall in their Figure 1 is about 0.82 at
roughly 0.57 precision, and at their best precision (about 0.82, BERT on split
K2) recall is about 0.67. Precision and recall are published **only as a bar
chart**, so exact values are not recoverable — cite the shape of the result,
never a decimal. Note also that they removed "easy" and "trivial" non-exempt
paragraphs from the corpus first, which raises prevalence and should make
precision easier, not harder.

Two findings in that paper support this report's framing directly, and both
are better evidence than anything we could produce ourselves.

**An LLM lost to word-count classifiers on the nearest published task.** Their
section 1.1 records that Baron, Rollings & Oard (2023, CEUR Vol-3423) prompted
ChatGPT per paragraph with "Would the following be protected under FOIA
exemption 5?" and that its F1 scores were **lower** than the classical
classifiers of Baron et al. 2022. That sits beside Larooij & Graus 2026 (best
LLM recall 0.808 at precision 0.554) and our own result, where untuned
TF-IDF+LR beat the proposed embedding model. Three independent demonstrations
that model capacity is not the binding constraint on this task.

**The unit of analysis is the binding constraint, and they measured it.** They
define *not-always-deliberative* (NAD) paragraphs: paragraphs that are
privileged only when read in the context of the whole document, and that are
strictly factual read alone. **26.1% of BERT's errors fall on NAD paragraphs**
(ranging 8.4% to 53.8% across splits — Giannella et al. 2024, Table 2, COMB
column), although NAD paragraphs are only 15.5% (ibid., footnote 20)
of the corpus. Removing them raises median MCC significantly on four of five
splits (for example 0.346 to 0.458 on K3, 0.371 to 0.471 on K1). Their own
conclusion is that this is evidence about the cause of the error, not a
recipe — and that is exactly our position. It is published, quantified support
for the claim that a large share of irreducible error at paragraph granularity
comes from the paragraph being the wrong unit to judge in isolation, rather
than from a weak classifier. It is a better explanation of our precision of
0.484 than label noise is, and it is independently measured on a different
corpus by a different group.

It also bears directly on our own limitation that only the disagreements were
adjudicated: on the frozen **test** slice
annotator A flagged 23.3%
of test paragraphs `uncertain`, several rationales saying explicitly that the
paragraph "cannot be judged confidential without surrounding context". That is
our corpus's version of NAD, and it is unreviewed because 154 of those
paragraphs were agreed and so bypassed adjudication.

## 5. Limitations

1. The test slice measures but cannot certify the target. Certification needs
   a measured recall of 0.941; we measure 0.862. The clustering penalty is
   not mild: design effect 2.56, effective n 147 of 376.
2. Training positives are largely LLM-written; test positives are real.
   Provenance is likely the dominant shift factor, more than OCR — and OCR is
   now measured twice and ruled out both times (R-1, R-12).
3. **Generalisation beyond trial exhibits is now partly tested, and it
   failed.** Validation and test are both trial exhibits, and until
   2026-12-09 this limitation read "generalisation to other document types is
   untested". It is no longer untested: the arm selected on internal average
   precision flags 1,247 of 3,576 known-negative SEC filing paragraphs
   (0.349), against 154 (0.043) for the EDGAR-trained arm (R-19). What
   remains untested is the **internal** register — EDGAR confounds "public"
   with "formal filing prose", and a deployed filter mostly sees ordinary
   internal email, not 10-K prose.
4. The people who wrote the labelling guideline also built the system, which
   inflates agreement relative to independent coders.
5. Single industry in the headline slice.
6. **The headline model uses untuned defaults.** `PARAM_GRID` exists and has
   no caller: `C=1.0`, `class_weight="balanced"` and the default TF-IDF
   settings *are* the reported model. Stated deliberately rather than left for
   a reader to assume tuning. The justification is the power arithmetic —
   model-level differences are already indistinguishable at this sample size
   (p = 0.43), so tuning would move the metric inside the noise floor while
   adding a selection step needing its own held-out data.
7. **No human verified the synthetic test labels.** The build plan listed that
   as never-to-cut; it was cut. All 434 paragraphs carry
   `label_source = "generator"`, checked by a blind pass from a third model
   family, which is weaker than a human check and is not presented as
   equivalent. Mitigating: the synthetic slice is never the headline, because
   it is separable by the generator's writing style alone.
8. **Labels on the real slices are LLM-adjudicated, not human-adjudicated.**
   Two annotators from different families, with a stronger model ruling on all
   268 test disagreements. On the test slice the two disagreed on the *base
   rate* — **26.4% versus 48.9% positive, κ 0.508** — so the adjudication is
   doing substantive work, and the tie-breaker sided with the stricter
   annotator on 65.7% of them. *Corrected: this previously quoted 10.2% /
   33.7% / κ 0.353, which are the `val_real` figures, inside a sentence about
   the test slice; they understate agreement on the headline slice.* As
   section 4 establishes under "The annotator disagreement is a threshold
   difference, not label noise": 96.3% of those disagreements run one
   direction and the κ reached is 93.3% of the maximum attainable given the
   annotators' marginals, so this is a threshold difference rather than
   item-level noise. A
   human-human blind sample is still the only thing that can calibrate where
   the threshold should sit, and it is still outstanding.
9. ~~**No public-negative training corpus was ever built.** EDGAR is blocked
   on a contact address... This is also why there is no false-alarm slice.~~
   **SUPERSEDED 2026-12-09 (commits `bcb15c1`, `4e1ecee`).** Struck rather
   than edited, because the superseded claim is instructive: it was true when
   written, it became false within hours, and left standing it would have
   denied the existence of the slice this report now leads with. EDGAR was
   fetched and supplies 4,296 public negatives for training plus a frozen
   3,576-paragraph false-alarm slice; UK Companies House adds three daily
   archives (330 MB, ~247,000 prose paragraphs per archive). **What remains
   true** is narrower: the UCSF corpus was collected and never trained on
   (O-7), and labelling it was authorised only on 2026-12-09 (R-20).
10. **Entity masking is partial.** It catches organisations, products, emails
   and URLs but leaves person names such as `ravi` and `arnie`, so the 0.009
   AUC that masking removes is what *this masker* removes, not the total
   identity signal in the corpora.
11. **Only one of five pre-declared comparisons is significant**, and two of
   the five were never run because their arms were cut. The single surviving
   result is that the trained model beats the keyword rule.
12. **The frozen test set was read twice on 2026-12-09, by two sessions
   independently** (R-26). One read computed document-homogeneity and length
   statistics that then informed a decision about synthetic training data
   (R-21); the other produced a PII-exposure estimate since withdrawn. No
   label values or paragraph text were examined in the second, and aggregate
   statistics only in the first. Disclosed rather than left implicit: a
   reader who discovers it unaided should discount the freeze, and a reader
   told plainly can weigh what the diagnostics could have leaked. Both
   breaches took the identical form — *this read is cheap and aggregate, so
   the rule cannot mean this* — and neither was caught by the session
   committing it.
13. **The operating point is sensitive to the split seed** (R-22). The served
   arm's score correlates with word count at Spearman +0.482, and on the
   calibration half that fixes its RCPS threshold, **word count alone reaches
   AUC 0.945** against the served model's 0.960. Re-splitting validation
   across 200 seeds puts that figure in the upper tail (median 0.807) while
   the slice the threshold is applied to sits at 0.730; calibration
   prevalence swings from 0.077 to 0.691 on the seed alone. The threshold is
   therefore partly split luck. We report the spread rather than re-picking
   the seed, which would be threshold shopping against a frozen slice. The
   model is **not** merely a length detector — above 250 words the score
   reaches 0.985 against length's 0.594 — but a large component of its
   ranking is length.
14. **The synthetic generator never controlled paragraph length** (R-24).
   `LENGTH_BANDS` governs paragraphs per document; nothing governs words per
   paragraph. The corpus spans [12, 91] words against real paragraphs
   reaching 59,399, and carries **no length-label signal at all** (AUC 0.495
   against 0.794 on validation). We did not regenerate, and the reason is a
   measurement: inside synthetic's own length support sit 170 of 283
   calibration paragraphs and 4 positives, while 84% of positives lie above
   91 words. The comparison that would justify regenerating **cannot be
   computed for want of positives**, and the collapse is a ranking failure
   (lift 1.68x against 7.16x on identical paragraphs) that no length
   distribution reaches.
15. **85-89% of documents carry a single label throughout** (R-21): 72 of 81
   validation documents, 205 of 242 test documents. The paragraph-level task
   is substantially a document-level task in this corpus, which is the
   mechanism behind the ICC of 0.5007 and means a model can score well by
   recognising documents rather than paragraphs. It also means the
   length-only baseline's AP of 0.532 is not evidence that length is a useful
   paragraph feature so much as that the slice's document composition is
   partly recoverable from length.
16. **No negative corpus reaches the real long tail** (R-27). Companies House
   is well matched at the median (25 words against real exhibits' 28, versus
   EDGAR's 58) but its p90 is 67, while 84% of real positives exceed 91
   words. EDGAR reaches 716 and Federal Register sits at 34. Combining genres
   covers more of the range than any one, and **none of them covers the
   region where the positives actually live** — so in the long-paragraph
   band, "long" and "positive" remain confounded by the data we have.

17. **The published `embed+mlp` arm truncates at 256 tokens, and this is
   limitation 13's mechanism rather than a separate problem.**
   `embed_mlp.encode` calls SentenceTransformer, whose `max_seq_length` is
   256 for MiniLM-L6 — the length the checkpoint was distilled at, below the
   512 its position embeddings allow. Every embedding number in this report
   was computed on paragraphs cut at 256 wordpieces, unwindowed and
   unmitigated. **253 of the 1,100 frozen test rows are truncated, and only
   28.9% of all test tokens ever reach the encoder.**

   **TRACEABLE (rule 6), re-pinned 2026-12-10 to a clean commit.** These figures were
   provisional when first written — computed in an ad-hoc interactive command
   with no script behind them. They have since been **re-derived by
   `scripts/55_training_mix.py`** and land in
   `data/manifests/training_mix.json` under `context_window_exposure`, with
   the 256 limit read off the loaded SentenceTransformer object rather than
   assumed. All fifteen figures in the table below were checked against that
   manifest and match to the digit shown. The final run records
   `git_commit 593e31d` with **`code_dirty: false`**, so the named commit
   contains exactly the code that produced these numbers. (An earlier citation
   carried a caveat because that run reported `code_dirty: true`; the caveat
   is discharged, and all fifteen figures were re-verified against the clean
   manifest rather than carried across.)

   Measured per slice (labelled rows, wordpieces including special tokens):

   | slice | rows | clipped | tokens reaching encoder | prevalence, clipped | prevalence, rest | ratio |
   |---|---:|---:|---:|---:|---:|---:|
   | calibration (**sets** the threshold) | 283 | 31 (11.0%) | 14.3% | **0.742** | 0.036 | **~20x** |
   | real_train | 590 | 34 (5.8%) | 37.9% | 0.765 | 0.121 | ~6x |
   | **test (scored)** | 1,100 | **253 (23.0%)** | 28.9% | **0.617** | 0.260 | **2.4x** |

   **The contrast between the first and last rows is the finding.** On the
   calibration half, "too long for the window" is very nearly a perfect
   positive marker — 0.742 against 0.036. On the test slice the same property
   is only weakly predictive, 0.617 against 0.260, and the clipped share
   doubles from 11.0% to 23.0%. So this arm fixes its RCPS threshold where
   89% of rows are fully visible and length-overflow almost determines the
   label, then applies it where nearly a quarter are truncated and overflow
   barely signals. **The quantity the operating point was calibrated against
   is not the quantity it meets.**

   That is limitation 13's failure with a named mechanism — and unlike
   limitation 13 it is not a property of the split seed at all, but of this
   model family's context window. The two should be read together.

   *Three caveats on the numbers.* Token-retention figures are tail-driven:
   the calibration half's 14.3% is dominated by a few enormous paragraphs
   (the 59,399-word row is in validation), so quote them as "tokens reaching
   the encoder" and never as a per-paragraph average. With n=31 clipped rows
   in calibration, 0.742 carries real noise — the 20x ratio is the right
   order of magnitude, not a precise multiplier. The clipped-row fractions
   and the prevalence contrasts are the robust quantities. And although this
   is the same family that shows document-level clustering (dispersion
   2.15-2.67), **no relationship between the two is established** and none is
   claimed.

18. **The adjudicator is not independent.** Same model family as annotator A,
   sees both annotators' labels and rationales, and its prompt carries a
   standing instruction restating annotator B's diagnosed failure mode. It
   resolved 65.7% of test disagreements (82.8% on validation) toward
   annotator A. Any reading of that lean as evidence about which annotator was
   right is circular, and R-8's conclusions on that point are withdrawn.
19. **Only the disagreements were adjudicated.** 832 of 1,100 test paragraphs
    (76%) carry `AND(A, B)` and were never reviewed by a third opinion. Because
    a positive requires both annotators to agree and A's rate is 26.4% against
    B's 48.9%, **A is the binding constraint on the entire positive class**: any
    content type A systematically misses is permanently a negative, which
    inflates recall (an undiscovered positive cannot be a false negative) and
    deflates precision.
20. **Length is an unreported confound that beats a reported baseline.**
    Ranking paragraphs by word count alone gives **AUC 0.730 and AP 0.532** on
    the frozen test slice, against the keyword rule's AP 0.439 and the 0.342
    prevalence floor. Prevalence by length quintile runs 0.115 to 0.614. The
    published length-only probe reported AUC 0.610, on validation and with an
    unscaled logistic fit over counts spanning 8 to 59,399; it under-measured
    the shortcut it exists to detect. Root cause: `segment.py` splits on blank
    lines only, so documents whose extracted text has none survive as a single
    "paragraph" — the longest in the test slice is **25,897 words**, and 232
    paragraphs exceed 200 words.

    **It does not follow that length is a competitive arm, and a later
    measurement settles that (R-45).** The claim above is about threshold-free
    RANKING. When every arm is tuned to the same recall on the calibration
    half and applied to the frozen slice, `length-only` reaches **0.588**
    recall on test against the 0.906 it was tuned to — a 32-point collapse,
    where every learned arm lands between 0.848 and 0.904. Its unusually low
    false-alarm rate at that threshold, 0.025, is not selectivity: it is the
    arm failing to fire, catching well under two thirds of the positives it
    was calibrated to catch. **Length ranks better than it should and
    transfers worse than anything else**, and both halves of that belong in
    the limitation.
21. **The clustering penalty is understated, and the analytic route to fixing
    it does not work.** The published design effect uses the arithmetic mean of
    positives per document where unequal clusters require the Kish mean (2.17
    against 7.53, maximum 25 positives in one document). But substituting the
    Kish mean while keeping the current ICC corrects one unit mismatch and
    keeps another: that ICC is measured over overall correctness on all 1,100
    paragraphs while the mean and n are counted in positives, and on the
    matching unit (positives caught or missed, by document) the ICC is 0.026 —
    which would make the analytic penalty *milder*. The two analytic routes
    disagree because an ANOVA summary misses most of the dependence here.
    **Take the design effect from the interval actually published**:
    document-bootstrap recall 0.862 [0.806, 0.917] has half-width 0.0555
    against a Wilson half-width of 0.0306 at n = 376, an **empirical design
    effect of 2.56, effective n 147, and a required measured recall of 0.941**
    to certify 0.90. The conclusion ("measures but cannot certify") is
    unchanged; the claim that the clustering penalty is mild is withdrawn.
22. **A quarter of the headline slice was never confidential.** 17 of 242 test
    documents are public-register material — Microsoft earnings-call
    transcripts, published Inside AdWords blog posts, SEC filing text, news
    and court filings — contributing 279 paragraphs (25.4%) at 0.075
    prevalence against 0.432 for the remainder. The slice is a two-population
    mixture and its single headline prevalence describes neither population.
23. **Production artifacts survive into the frozen test text, and the residue
    has no single size.** How many paragraphs still carry a production ID
    depends on how hard you look: a narrow pattern over the known prefixes
    finds 27 (2.5%) at **96.3% positive prevalence** against 32.6%; a broader
    one finds 47 at 80.9%; an OCR-tolerant one finds 186 at 48.9%. Every
    version is a higher-precision rule than most models reported here, and the
    spread is itself the finding — the cleaner's patterns are literal-prefix,
    so OCR corruption walks past them (`G00G` with zeros, `GOO,G` with a
    comma, `GOOG--DOJ` doubled) and there is no clean boundary at which the
    leak stops. A further 87 paragraphs carry a `[REDACTED]` placeholder at
    60.9% prevalence, and `strip_redaction_placeholders` has no caller outside
    the test suite. The decisive test is not a better pattern but re-scoring
    every arm on the paragraphs with no residue at all, at unchanged
    thresholds; that is in progress.
24. **Pre-training contamination is visible, not hypothetical.** These are
    among the most-publicised exhibits of the decade. Of annotator A's 1,100
    test rationales, 12.4% name the defendant company and 6.4% assert the
    public status of content ("publicly available", "widely reported") — one
    says the paragraph "reads like a litigation exhibit". The guideline permits
    a negative only when *the paragraph's own text* shows the information was
    public; the annotators are instead recalling it. The headline is therefore
    an upper bound for an uncontaminated corpus.
25. **`group_id` does not link document families.** `deduplicate` runs before
    `assign_groups` and removes the second copy of any repeated text, so the
    family-linking branch is unreachable and `group_id` collapses to
    company-plus-document: 0 of 323 exhibit groups span more than one document.
    Leakage was checked independently and is absent (no group, document or
    near-duplicate straddles train and test; one TF-IDF cosine pair above 0.8,
    public boilerplate labelled 0 on both sides), but the protection comes from
    de-duplication rather than from grouping, and three docstrings claim
    otherwise.

26. **The selected arm's operating point transfers worst of any learned
    arm** (R-45). Threshold calibration is this report's central
    intervention, so it is worth stating that it works least well on the arm
    we report. Every arm is tuned to 0.906 recall on the calibration half;
    on the frozen slice the learned arms land between 0.848 and 0.904, and
    `tfidf+lr real-only` lands at **0.848 — a −0.058 gap, tied with
    `embed+mlp mixed` for the worst of any learned arm.** The spread is small
    in absolute terms and the calibration does transfer; but the headline
    arm is at the wrong end of it, and a reader is entitled to that without
    having to derive it.

    (`length-only` is excluded from that range deliberately: it transfers at
    **−0.318**, 5.51x the worst learned arm, which is the subject of
    limitation 20.)

27. **The fine-tuned family confirms the central finding and is itself
    provisional.** A full fine-tune of MiniLM-L6 (22.7M parameters, 5 seeds
    per arm, ~814–1016 optimiser steps) was added as a fifth family to test
    whether the precision ceiling is a capacity limit. It is not. Seed-matched
    AP rises to 0.768 from `tfidf+lr real-only`'s 0.720 — about 5× the
    across-seed sd of 0.010, so the gap is real — while **precision falls
    short by more**: best fine-tuned precision 0.422 against the 0.75 target,
    versus 0.484 for the selected linear arm. The EDGAR false-alarm rate rises
    from 0.349 to **0.949**. Within-corpus ranking and out-of-register false
    alarms move in *opposite* directions as capacity grows, which is why no
    in-corpus model improvement can be read as progress toward deployability.

    **That 0.949 is a property of the cutoff, not of the encoder** (R-49,
    2026-12-12, exploratory). The figure above is measured at the RCPS cutoff
    0.00253 that calibration selected. Re-scoring the *same archived weights*
    at 0.230 puts the EDGAR flag rate at **0.092** and the UCSF rate at 0.141,
    against 0.349 and 0.137 for the selected linear arm — comparable or better
    transfer, bought with recall 0.766 instead of 0.995
    (`results/tables/minilm_threshold_comparison.csv`,
    `docs/reports/minilm_thresholds.md`). The sentence this limitation should
    be read as making is therefore narrower than it first appears: fine-tuning
    did not fix precision *at the operating point our calibration procedure
    chose*. Whether a better cutoff exists is a separate question, answered
    retrospectively here and so not claimable — see limitation 31.

    Four caveats, all of which cut against over-reading this family.
    (a) **TRACEABLE.** The figures come from
    `results/tables/finetune_seed_variance.csv`, written by the final run of
    2026-12-10 02:05, whose manifest records `git_commit 593e31d` with
    `code_dirty: false`. An earlier draft of this limitation carried
    provisional numbers from a crashed run whose table had since been deleted;
    those have been replaced, not carried over (R-40).
    (b) The headline comparison must be **seed-matched**: the +0.052 figure
    circulating internally compares a 5-seed *ensemble* against a single
    linear fit, which hands one side free variance reduction; the honest
    figure is **+0.038**.
    (c) One architecture, one scale. "Fine-tuning does not fix precision"
    is demonstrated for MiniLM-L6 at this data scale, not for encoders in
    general.
    (d) The step budget, not the epoch count, was held near-constant, so the
    real-only arm makes **22 passes** over its training data while other arms
    make 3–4. Low measured seed variance is an empirical result on these runs
    and should not be defended by citing published 3-epoch stability results,
    which do not describe a 22-epoch run.

28. **The gold labels encode a construct our own labellers did not reproduce**
    (§4.11, `results/tables/human_reliability.csv`). Three team members
    independently labelled a blind 60-paragraph sample under the frozen
    guideline. Pairwise Cohen's κ came out at 0.376, 0.180 and 0.067 — between
    6.9% and 40.4% of the maximum attainable given their own marginals, with
    disagreements splitting evenly in both directions rather than one. This is
    the single largest threat to the interpretation of every precision and
    recall figure in §4, and it is larger than the sample-size and adjudication
    limitations above, because it concerns what the target variable *is*
    rather than how well it was estimated.

    What it does and does not do. It does **not** make the model numbers
    inconsistent: thresholds were fitted on a calibration half, the test slice
    was frozen before any model was scored on it, and every arm is scored
    against the same labels, so the comparisons between arms stand. What it
    removes is the right to read those numbers as recovery of a stable ground
    truth. They measure agreement with one particular labelling of
    paragraph-level confidentiality, produced by two LLM annotators and a model
    tie-break, which three humans given the same written criterion would not
    have reproduced among themselves.

    Three further consequences we did not have room to resolve. (a) The
    reliability sample is 57-59 paragraphs per pair, so each κ carries an
    interval roughly ±0.22 wide; the point estimates should not be compared
    with one another. (b) One labeller reported being unwell before labelling;
    the sensitivity analysis excluding them
    (`results/tables/human_reliability_excluding_3.csv`) gives κ 0.376 at 40.4%
    of attainable, so the conclusion does not depend on including them. (c) The
    sample cannot be redrawn — once a labeller has seen it alongside a model
    label, independence is gone — so this measurement cannot be improved
    within this project, only replaced by a new sample under a revised
    guideline.

29. **The best arm is selected on frozen-test average precision** (external
    audit, 2026-12-12). `scripts/55_training_mix.py:531` is
    `max(metrics, key=average_precision)`, and every element of `metrics` was
    scored on the test slice. The pre-declared-family guard narrows the
    candidate pool to six arms but does not change the criterion, so the
    selected arm is the argmax over six candidates on the slice its figures are
    then reported on. This is the same defect class as the withdrawn R-44, and
    we did not catch it ourselves.

    What it contaminates, precisely. The per-category table (section 4.9), the
    per-source table (4.10), the design-effect block (4.5) and the persisted
    demo model are all conditioned on an arm that won here, so their intervals
    carry a winner's-curse bias over six candidates and they describe "the arm
    that won on this slice" rather than "the arm you would have deployed". What
    it does NOT touch: `training_mix_results` and `training_mix_intervals`
    report every arm regardless, and the five Holm comparisons are hard-coded
    by name at `55:1113-1118` rather than chosen from the results, so **the
    p-values, the randomization tests and the Holm correction are
    uncontaminated**. The selected arm is also the one named in two of the three
    runnable pre-declared comparisons, so the choice coincides with the
    pre-declaration rather than departing from it.

    Why it is disclosed rather than fixed. The fix is one line — select on
    calibration AP, whose scores already exist — but it re-runs everything and
    moves every figure in this report, the README and the submission front
    matter with a day to the deadline. Publishing a disclosed winner's curse is
    defensible; publishing a rushed re-run whose figures disagree with the prose
    is not. Sections 4.9 and 4.10 are to be read as descriptive, and are now
    labelled that way.

30. **Document-family linking is dead code, and two exhibit pairs straddle the
    split** (external audit, 2026-12-12). `scripts/30_build_paragraphs.py:245`
    calls `deduplicate` BEFORE `assign_groups`, so by the time grouping runs
    every normalised paragraph is unique, the merge branch at `:216-217` can
    never execute, and `group_id` degrades to `company||doc_id`. The claim in
    `src/safedoc/models/splits.py:15-25` — that the family "links any two
    documents sharing a normalised paragraph" — is false in the code and in the
    data: `paragraph_corpus.csv` records 323 documents and 323 groups for the
    exhibits, which is what no merging looks like.

    Measured exposure. Two pairs among the 373 kept exhibits share an identical
    five-word dated `index_title` and are re-filings of the same material
    (PTX0858/PTX0860 and PTX1092/PTX1093); both straddle the boundary, with the
    training-side copies landing in `real_train`. That puts **at most 28 of the
    1,100 test rows (2.5%)** in documents whose counterpart is in training, and
    only for the `real-only` and `mixed` arms — `synthetic-only` never sees real
    training text. Exactly-repeated paragraphs were already deleted by the
    global dedup, so what survives on both sides is near-duplicate rather than
    identical content.

    What we did about it. Nothing to the data, deliberately: fixing the
    ordering would re-split and re-freeze the test set the night before
    submission, which is a far larger risk than a 2.5% bound. The split IS
    document-disjoint — verified at zero `doc_id` and zero group overlap, with
    calibration and test sharing no document — it simply holds because
    family-linking silently became document identity, not because the
    documented mechanism works.

    One thing we could not bound. `src/safedoc/models/splits.py:204`
    `near_duplicate_audit`, the only fuzzy TF-IDF-cosine check in the
    repository, has no caller anywhere. Both dedup paths are hash-exact after
    normalisation, which catches a re-typed paragraph but not an OCR variant, a
    different paragraph boundary, or an excerpt of a longer thread — and
    `paragraph_corpus.csv` records only 15 of 3,558 exhibit paragraphs (0.4%)
    removed as duplicates, implausibly low for a litigation production full of
    drafts and forwards. The near-duplicate rate across the boundary is
    therefore unmeasured, and that is the honest statement.

31. **The calibrated threshold is determined to within one calibration
    paragraph, and one paragraph spans two orders of magnitude in score**
    (R-49, `results/tables/minilm_threshold_sweep.csv`). The calibration half
    holds 283 paragraphs of which **32 are positive**, so the achievable
    recalls form a grid in steps of 1/32 = 3.1 points and the 0.906 target is
    met exactly at 29/32 = 0.906. The binding constraint is therefore a single
    paragraph. For `finetune+minilm real-only` the positive scores are sparse
    in precisely that region: the third and fourth lowest sit at about
    **0.00422 and 0.20746**, so catching one more calibration positive moves
    the cutoff by a factor of 49 and costs eight calibration false alarms. On
    the frozen slice that same move is not marginal — it is the difference
    between flagging 94.9% and 9.2% of public filing paragraphs
    (limitation 27).

    This generalises past the one arm. RCPS gives a distribution-free recall
    guarantee, and this report leans on it; what it does not give is
    *resolution*. With 32 calibration positives the guarantee can only be
    satisfied at a handful of candidate cutoffs, their spacing is set by where
    the positive scores happen to fall, and the procedure has no term for what
    the gap between two adjacent candidates costs on text it has never seen.
    The honest reading of §"Threshold selection" is that calibration fixed the
    operating point to the precision the calibration set could support, which
    is about one paragraph. **More calibration positives, not a better
    estimator, is what would narrow this** — and that is a data-collection
    recommendation, not a modelling one.

32. **Paragraphs shorter than eight words are never scored, so every recall
    figure in this report is recall over paragraphs of eight words or more.**
    `src/safedoc/text/segment.py:102` sets `MIN_PARAGRAPH_WORDS = 8` and the
    floor is applied during segmentation — before labelling, before the
    split, before the freeze. Short blocks therefore never entered the corpus,
    were never annotated, and cannot appear in any denominator: the frozen
    slice cannot contain a shorter paragraph by construction, not by
    measurement. Nothing in §4 is wrong because of this, but the quantity
    being reported is narrower than "recall on a document", and a reader
    entitled to a deployment estimate needs the difference spelled out.

    It is visible in the demo, which is how it surfaced (R-50): a header line
    such as a seven-word `To:` recipient list is displayed but greyed out and
    excluded from both the predictions and the flag rate. In a real document
    the excluded blocks are disproportionately headers, recipient lists,
    signature blocks and subject lines — exactly the fields a reader would
    expect a confidentiality checker to read, and in some cases
    (a distribution list, a deal codename) the most directly identifying text
    on the page. **We did not change the constant**, deliberately: it is baked
    into every label, the split, and the freeze digest, so moving it the night
    before submission would invalidate all 24 arms to fix a disclosure
    problem. The disclosure is the fix.

33. **The demo's three-state output has no measured performance** (R-50). The
    published tables score a two-state rule: flag if score ≥ cutoff. The demo
    adds a Review band of ±0.02 around the cutoff and routes those paragraphs
    to a human instead of deciding. No table in `results/` measures how often
    that band fires, what share of true disclosures land in it, or how
    accurately a person resolves one — and the model menu reports the archived
    *binary* metrics beside a rule that is not the binary rule. The band is a
    presentation choice made for the demo, it is stated as one in
    `docs/reports/minilm_thresholds.md`, and no number in §4 should be read as
    describing it. The same applies to the manual slider: any cutoff a user
    drags to has no interval attached.

## 6. Checklist

- [ ] Link to code: `github.com/sandeepstele/cs441-project-safedocument`
- [ ] Link to data / download scripts
- [ ] Group attribution and contributions **(-10 if missing)**
- [ ] Pages tagged in Gradescope
- [ ] Video 5-6 min, **not AI-generated**
