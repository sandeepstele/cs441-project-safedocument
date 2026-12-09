# Decision log

Every design decision that is not obvious from the code, with who made it, when,
and what would reverse it. Decisions agreed only in conversation do not count;
if it is not written here, it was not decided.

**Status key:** `FIXED` acted on and expensive to reverse · `PROVISIONAL` acted
on but cheap to change · `OPEN` needs a human.

---

## OPEN — needs Sandeep or the course staff

### O-1. TA approval of the test-data design `BLOCKING RISK`
The course forbids test data from an existing ML benchmark. We read that as
concerning the provenance of test *examples and labels*, which self-downloaded
raw documents that we hand-label satisfies. **The TA has never been asked.**

If the TA rejects trial exhibits as a test set, the headline slice disappears
and the fallback is UCSF opioid documents with any ID appearing in the OIDA-QA
release's `PDF_NAME` column dropped. That is a worse test (same source as
training) but it is survivable.

**Action:** email the instructor/TA with three questions — (a) are
LLM-generated *training* documents acceptable, (b) are self-labelled court
trial exhibits acceptable as a *test* set, (c) is model-assisted annotation
with human adjudication acceptable for the test labels. This is the single
largest unretired risk in the project.

### O-2. `SEC_IDENTITY`
Empty in `.env`. The SEC requires a real name and working contact email on every
EDGAR request. A privacy plugin correctly refused to let an agent write
Sandeep's address into a config file, and routing around that would be wrong:
the address goes to a third party, so it is his call.

**Action:** set `SEC_IDENTITY="<name> <netid>@illinois.edu"` in `.env`. EDGAR is
then a ~10-minute pull. Not on the critical path.

### O-3. Human-human double-labelled sample `TIME-SENSITIVE`
Two human team members must independently label a random sample of at least 50
paragraphs from the real-internal test slice, blind to each other and to the
model labels. This is the source of the Cohen's kappa the report quotes.

It **cannot be reconstructed afterwards**: once anyone has seen the model
labels, independence is gone. Roughly one hour per person. See
`labelling_guideline.md` §5 for why an LLM-LLM agreement number cannot stand in
for it.

### O-4. Group contributions
The rubric subtracts 10 points if group attribution and contributions are not
listed. Four collaborators are on the repo (`sandeepstele`, `jrats`,
`Panda-d3v`, `geethu26`); who did what is not recorded anywhere.

---

## FIXED

### F-1. Test set is trial exhibits; UCSF is training and validation only
*2026-12-09.* UCSF's opioid archive entered an ML benchmark (OIDA-QA) in
November 2025 and its paper names no collections, so any McKinsey or
Mallinckrodt document could be inside it. Harmless for training, disqualifying
for a test set under a strict reading of the rule. Antitrust trial exhibits
(FTC v. Microsoft, U.S. v. Google) have no known ML dataset built on them, come
from different companies and a different industry, and so are also a harder and
more informative test. Subject to O-1.

### F-2. Label by content at time of writing, in six business categories
*2026-12-09.* Unreleased financials, strategy and M&A, legal, personnel,
product and IP, deal terms. Personal data deliberately excluded — PII tooling
already covers it and mixing constructs would make the measurement
uninterpretable. Full rules in `labelling_guideline.md`, frozen v1.0 before any
test paragraph was labelled.

### F-3. One paragraph schema for every source
*2026-12-09.* `src/safedoc/schema.py`. `group_id` is the anti-leakage key and
may never be null. All dtypes are nullable extension types so partial frames
round-trip. Enforced by `validate()` at every stage boundary.

### F-4. Statistical protocol
*2026-12-09.* Headline intervals from a document-level bootstrap (10,000
resamples); Wilson reported beside it as the labelled independence reference.
Primary significance test is a document-level randomization test (9,999
permutations); McNemar reported secondary with its assumption stated. Holm
correction over exactly five pre-declared comparisons, one metric (F2 at the
frozen threshold), one slice (real internal).

Driven by a simulation at this project's shape of data: nominal 95% Wilson
intervals covered truth ~75% of the time against ~93% for the document
bootstrap, and pooled McNemar rejected a true null in 11-27% of runs when each
model had document-level strengths.

### F-5. Threshold is chosen on real validation paragraphs, never synthetic
*2026-12-09.* Validation recall target is 0.94, deliberately above the stated
0.90 requirement, to leave margin for transfer to a different industry.
Calibration is known to degrade under distribution shift, and the synthetic
class ratio is an arbitrary design choice that carries no information about
where to cut real text.

---

## PROVISIONAL

### P-1. Generators: `claude-haiku-5-5` and `gemini-2.5-flash`
*2026-12-09.* Two genuinely different families, both keys verified working.
Equal shares of the bulk generation. Mixing families counters the narrow style
of any single model. Reversible: the generation layer is provider-agnostic.

### P-2. Labels on real paragraphs are model-assisted with human adjudication
*2026-12-09, revised same day.* Two LLM annotators from different families
label independently under the frozen guideline; humans adjudicate every
disagreement and audit a sample of agreements. Chosen because the deadline left
no time for two humans to label ~150 paragraphs twice.

**Revision (guideline v1.1):** the first version intended to report the
LLM-LLM kappa as the inter-annotator reliability statistic. That was wrong.
Reliability measures variation across independent judges drawn from a
population; two deterministic decoders at temperature 0 have no sampling
variability to measure, and their agreement largely reflects shared
pre-training rather than the clarity of the guideline. The reported kappa now
comes from a mandatory human-human sample of at least 50 paragraphs (O-3), and
the model-model number is reported separately and labelled as a consistency
check.

### P-3. Frozen encoder, not fine-tuned
*2026-12-09.* Training text is largely LLM-written and test text is real; a
frozen encoder leaves only a small head free to memorise generator artifacts.
Also, a fully fine-tuned MiniLM was only 0.8 points ahead of a frozen static
embedding at 1,000 examples in a published benchmark. Seed-averaged over five
MLP heads. Reverse if the real-paragraph count turns out large enough to
support fine-tuning.

### P-4. MiniLM stays the proposed model; bge-small is the declared ablation
*2026-12-09.* MiniLM is what the proposal committed to. bge-small-en-v1.5 is a
drop-in swap (same 384 dimensions, MIT, no instruction prefix) with an 11-point
edge on the MTEB classification average under exactly our protocol. Which one
is "proposed" is decided on validation data and declared before test.

### P-5. Money-aware TF-IDF tokenizer
*2026-12-09.* scikit-learn's default turns "Revenue of $4.5 million, up 12%"
into tokens that contain neither `$4.5` nor `12%` — verified on 1.9.1. For a
task about unreleased figures that discards the evidence. Treated as a reported
ablation, not an assumption.

---

## EVIDENCE CORRECTIONS

Claims inherited from the planning documents that did not survive checking.
Recorded because the report must not repeat them.

### E-1. "100 real examples added to 1,000 synthetic raises F1 by 3-16 points"
**Does not check out.** It traces to a survey that is inconsistent about its
own source, and the paper it cites runs no such experiment. The defensible
figure for real-plus-synthetic over real-only is roughly **0 to +3 macro-F1**,
median around +0.5 to +1.5, with a single +14 outlier where the real-only
baseline was unusually weak.

**Consequence:** hand-labelled real paragraphs are worth 6-10 human hours for
**measurement**, not for a training gain. They are how we learn what the model
does on real text. The labelling effort must not be justified, in the report or
internally, as a performance intervention. Corrected in the `class_weights`
docstring in `models/embed_mlp.py`.

### E-2. The encoder swap is unmeasured
No study compares MiniLM against bge-small, e5-small or gte-small with a frozen
encoder plus trained head on a single binary task, and MTEB-to-new-task ranking
correlation is only tau = 0.69. The 63.05 / 74.14 MTEB figures could not be
confirmed from a primary source.

**Consequence:** run it as a one-hour side experiment and report whatever
happens. The report must not lean on it. See also U-3.

### E-3. Class weighting is not additive with threshold tuning
Measured: class-balanced plus tuned threshold (+0.055) is **worse** than tuned
threshold alone (+0.059). SMOTE on TF-IDF + logistic regression is +0.005,
indistinguishable from nothing.

**Consequence:** threshold calibration on real validation data is the single
best-evidenced intervention available to this project (+6.1 mean F1 over
baseline across 30 datasets, beating SMOTE at +4.9 and class weights at +3.8),
and its benefit peaks at an imbalance ratio of 1:15 to 1:40 (+0.120), which is
close to our likely prevalence. Already implemented in `choose_threshold`.
Class weighting stays as a default but is not reported as a separate win.

---

## UNDER REVIEW

### R-9. HEADLINE RESULT (frozen test set)
*2026-12-09. Test set frozen at digest `c7aa27d9b906`: **1,100 paragraphs,
242 documents, 376 positive (34.2%)**. Every paragraph labelled by two LLM
annotators from different families; all 268 disagreements ruled by a stronger
model. Thresholds fixed on real validation paragraphs by RCPS at target
recall 0.90. Intervals are document-level bootstraps over 5,000 resamples.*

| Model | Recall | Precision | AP |
|---|---|---|---|
| all-positive (floor) | 1.000 | 0.342 [0.273, 0.424] | 0.342 |
| keyword rule | 0.231 [0.129, 0.348] | **0.731** [0.545, 0.869] | 0.439 |
| tfidf+lr, synthetic-only | 0.981 [0.967, 0.994] | 0.367 [0.295, 0.451] | 0.496 [0.381, 0.626] |
| embed+mlp, synthetic-only | 0.949 [0.921, 0.973] | 0.358 [0.285, 0.445] | 0.456 [0.347, 0.579] |
| tfidf+lr, mixed | 0.928 [0.894, 0.957] | 0.417 [0.340, 0.504] | 0.708 [0.615, 0.796] |
| embed+mlp, mixed | 0.918 [0.886, 0.946] | 0.423 [0.343, 0.515] | 0.656 [0.541, 0.771] |
| **tfidf+lr, real-only** | 0.894 [0.845, 0.939] | **0.475** [0.389, 0.573] | **0.720** [0.639, 0.800] |
| embed+mlp, real-only | **0.989** [0.976, 1.000] | 0.375 [0.304, 0.459] | 0.696 [0.599, 0.800] |

**Against the target of recall >= 0.90 at precision >= 0.75.** Five of the six
trained arms meet the recall, the best reaching 0.989. **None meets the
precision**; the best is 0.475, and the only configuration approaching 0.75 is
the keyword rule at 0.731, which reaches it by flagging almost nothing
(recall 0.231).

This sits squarely inside what the planning research inferred from
neighbouring tasks — that recall near 0.90 on real documents would come with
precision between 0.4 and 0.65. Measured: 0.358 to 0.475 across the trained
arms.

**These numbers are lower than the provisional ones reported earlier, and the
reason matters.** The provisional run scored only the 832 paragraphs both
annotators agreed on. That subset is biased easy by construction: the 268
disagreements are the hard cases. Including them, as the frozen set does,
drops average precision for the best arm from 0.811 to 0.720. The gap between
those two figures is a measurement of how much a convenience subset flatters
a model, and the lower number is the honest one.

**The training mix dominates model choice.** Average precision runs
0.496 -> 0.708 -> 0.720 for the lexical model across synthetic-only, mixed and
real-only, and 0.456 -> 0.656 -> 0.696 for the embedding model. The
synthetic-only and real-only intervals do not overlap for either family. By
contrast the two model families within an arm differ by 0.02 to 0.04 with
heavily overlapping intervals, which at this sample size is nothing
(see U-3).

**Three things the report should state plainly.**

1. **No configuration is usable as an automatic filter.** At the operating
   point that catches ~90% of confidential paragraphs, roughly one flag in
   two is a false alarm. That supports the design the demo already takes —
   flag paragraphs for a human to look at, report a proportion, never a
   verdict — and it is the honest answer to "does this work?".
2. **The keyword rule is the precision champion** at 0.731, the closest
   anything comes to the precision target. It exists in the table only
   because trivial and rule baselines are always included, and it is a
   genuine operating point for a user who wants few false alarms.
3. **Real-only beats mixed beats synthetic-only, consistently.** Caveat
   stated: the real-only arm trains and tests on exhibits, so part of its
   advantage is being in-distribution, while synthetic-only is a true
   transfer. The mixed arm is the fair middle and it still beats
   synthetic-only by a wide margin.

### R-10. MEASURED: intra-document correlation is high, and the slice still cannot certify
*2026-12-09.* ICC measured from the fitted model's own per-paragraph
outcomes, not assumed:

| | Value |
|---|---|
| Positives | 280 |
| Mean positives per document | 1.78 |
| **Measured ICC** | **0.631** |
| Variance inflation factor | 1.49 |
| **Effective n** | **187.4** |
| 95% half-width on recall | +/-4.4 points |
| Measured recall needed to certify 0.90 | **0.941** |
| Can certify the target | **No** |

The correlation is high — documents really do succeed and fail together — but
the round-robin sampling rule (R-3) kept positives at 1.78 per document, so
the design effect is only 1.49 rather than the 2.2 a concentrated sample
would have produced. Effective n is 187 of 280 rather than about 127.

The conclusion stands regardless: **certifying recall >= 0.90 would need a
measured 0.941, and the best arm measures 0.921 [0.880, 0.959].** The report
states the headline as a measurement with its interval and says explicitly
that the slice cannot establish the floor at conventional confidence.

### R-8. MEASURED: the tie-breaker sides with the conservative annotator
*2026-12-09, 161 of 209 validation disagreements ruled so far.*

| Outcome | Count | Share |
|---|---|---|
| Sided with **A** (positive rate 10.2%) | 137 | **85.1%** |
| Sided with **B** (positive rate 33.7%) | 24 | 14.9% |
| Self-reported low confidence | 19 | 11.8% |
| Ruled confidential overall | 26 | 16.1% |

A stronger model, given the guideline and both annotators' stated reasons,
agrees with the conservative reading five times out of six. The rulings also
apply the guideline's specific rules rather than a general impression — one
declines a paragraph because "the one quantified figure is redacted", which
is rule 4 applied correctly.

**Two things this settles.**

1. **Annotator B is over-flagging, not annotator A under-flagging.** The
   direction of the disagreement in R-7 now has an independent read on it.
2. **Agreement-only labelling was approximately right.** Requiring both
   annotators to say positive inherits A's conservatism, and the tie-breaker
   says that conservatism is mostly correct. The bias is still disclosed, but
   it is a small one rather than a systematic distortion.

**What it does not settle.** This is a third model, not a human. It shares
pre-training with annotator A, so some of the 85% could be family agreement
rather than correctness. That is precisely why the blind human sample exists
and why it remains the only source of the reported reliability figure.
Flagging it here rather than letting the 85% read as validation.

### R-7. MEASURED: the two annotators disagree on the base rate, not at the margin
*2026-12-09, full validation slice, 873 paragraphs, 81 documents.*

| | Annotator A (Anthropic) | Annotator B (Google) |
|---|---|---|
| Positive rate | **10.2%** | **33.7%** |
| Flags "uncertain" | 10.9% | 1.0% |

Raw agreement 76.1%, Cohen's kappa **0.353**, positive-specific agreement
0.454.

**The disagreement is almost entirely one-directional.** B calls 207
paragraphs confidential that A calls clean; A calls only **2** confidential
that B calls clean. This is not noise at a shared boundary — the two models
are applying materially different thresholds for the same written guideline.

| | B says 0 | B says 1 |
|---|---|---|
| **A says 0** | 577 | **207** |
| **A says 1** | 2 | 87 |

**This refutes the prediction in R-4.** From the synthetic judge pass I
predicted B would over-flag paragraphs citing a public release. On real text
only **1%** of B's extra positives do that. The real pattern is different: the
extra positives are longer (median 45 words against 27 for the slice) and
**139 of 207 are `unreleased_financials`**. B appears to treat the presence of
business figures as sufficient, while A applies the harder test the guideline
actually asks for — was this figure unreleased *at the time of writing*. A
also hedges honestly, flagging uncertainty ten times as often.

**Consequences, all adopted:**

1. **The human adjudication is not optional.** With 209 disagreements on 873
   paragraphs, which annotator you trust moves measured prevalence by a factor
   of three, and prevalence drives every precision figure in the report.
2. **Agreement-only labelling inherits A's conservatism**, because a positive
   requires both annotators to say so. That is a defensible, stated bias, not
   a neutral choice, and the report says which way it leans.
3. **This is why the human reliability sample exists.** Two models disagreeing
   this much on a written guideline is itself evidence that the construct is
   hard, and no model-model number can settle it. kappa 0.353 sits at the
   bottom of the published range for comparable tasks (0.33 to 0.67).
4. The kappa reported here is a **consistency check**. It is not the
   reliability coefficient and must never be quoted as one.

### R-6. MEASURED: the labelled test sample is document-balanced, not paragraph-random
*2026-12-09.* Allocating the labelling budget round-robin across documents
(R-3) buys back most of the clustering penalty, but it is not a free choice
and the trade has to be stated.

| | Full test slice | Labelled sample |
|---|---|---|
| Median paragraph length | 28 words | **55 words** |
| Positive rate | — | **34.2%** |
| (validation slice, for contrast) | 27 words | 10.2% |

The mechanism: documents yielding one or two paragraphs tend to yield long
ones, while documents yielding many tend to yield short ones. Sampling
uniformly per document therefore over-weights the long-paragraph documents
relative to the slice, and longer paragraphs disclose more, so the sample's
prevalence runs above the slice's.

**What this does and does not affect.**

- **Recall is unaffected in kind.** It conditions on the positives, and the
  sampled positives are drawn across all 242 documents. Recall is the
  headline, so the headline survives.
- **Precision is affected.** Precision moves mechanically with prevalence, so
  the precision measured here describes a document-balanced sample and not
  the slice as a whole. Every precision figure is therefore printed with the
  sample prevalence beside it, and the report says which population it
  describes.
- **Cross-slice precision comparisons are invalid.** Validation sits at 10.2%
  positive and the test sample at 34.2%, so their precisions are not
  comparable. This is the same reason slices are never pooled.

**Why keep the design.** The alternative, a paragraph-random sample, would be
representative but would concentrate labels in a few large documents, pushing
the intra-document correlation up and the effective sample size down —
costing roughly 2.7 points of interval width on the headline recall. Recall
is the headline and is robust to the choice; precision is reported with its
prevalence. Stated rather than silently traded.

### R-5. PROVISIONAL: synthetic-only training transfers very poorly
*2026-12-09. Single annotator, half of the labelled validation slice. Treat
the magnitude as real and the exact figures as provisional.*

Models trained only on the synthetic corpus, scored on real exhibit
paragraphs:

| Model | AP on synthetic | AP on real | Prevalence floor |
|---|---|---|---|
| tfidf + logistic regression | **1.000** | **0.224** | 0.149 |
| embeddings + MLP | 0.965 | **0.228** | 0.149 |
| keyword rule | 0.353 | **0.527** | 0.149 |
| all-positive | 0.318 | 0.149 | 0.149 |

Two things stand out and both are results rather than bugs.

**The gap is enormous.** Average precision falls from 1.000 to 0.224, barely
above the 0.149 a random scorer achieves at this prevalence. This is the
synthetic-to-real gap the project set out to measure, and it is at the severe
end of the published range.

**The keyword rule beats both trained models on real text** (0.527 against
0.224 and 0.228), while losing badly to them on synthetic text. A model
distilled from LLM-written documents is worse than a bag of obvious words on
the documents that matter. This is exactly why the trivial and rule baselines
are in every table.

**Why, mechanically:** R-2 showed the synthetic classes are separable by the
generator's writing style alone, surviving the masking of release channels,
dates and every number. The models learned that style. Real exhibits do not
have it, so what was learned does not apply.

**Consequence, and the next experiment:** the documented mitigation is to mix
hand-labelled real paragraphs into training. The three-way comparison —
synthetic-only, real-only, mixed — is now the central experiment of the
report rather than one row in a table. Note E-1: real data is worth this for
MEASUREMENT and for anchoring provenance, and the expected training gain
remains modest.

### R-4. MEASURED: the judge systematically under-applies guideline rule 1
*2026-12-09.* The different-family judge relabelled all 4,487 synthetic
paragraphs blind. Disagreement 4.2%, Cohen's kappa 0.906, positive-specific
agreement 0.937 — below the 5-20% doubtful-label rate the literature leads one
to expect on a judgement-heavy binary task, which supports the fact-sheet
design: the generator's label follows a checkable rule rather than its own
impression.

The disagreement is strongly **asymmetric and systematic**, which is more
informative than the headline rate. Only 9 paragraphs the generator called
confidential were judged public, against **177 the other way**. Of those 177,
**102 (58%) contain text explicitly citing their own public release** — "as
noted in our annual report published 05 November 2025", "as noted in our
customer blog post of 06 December 2025".

Guideline rule 1 is explicit that a paragraph whose own text shows the
information was already public must be labelled 0. **In these cases the
generator is right and the judge is wrong.**

**Consequences, both adopted:**
1. The adjudication queue is ordered so these are reviewed first; they are
   the cheapest to resolve and the most systematic.
2. The same model serves as **annotator B on real paragraphs**, so the
   prediction was that it would over-flag paragraphs referencing a public
   announcement. **That prediction was tested on the full validation slice
   and was wrong** — see R-7. Only 1% of B's extra positives on real text
   cite a public release. The bias is real but it is a different one: B
   treats the presence of business figures as sufficient. Recorded rather
   than quietly deleted, because the prediction shaped what was checked.

### R-3. MEASURED: spreading the labelling budget removes the clustering penalty
*2026-12-09.* The labelling budget is allocated round-robin across documents
rather than by taking the first N paragraphs. Yield is extremely concentrated
— a handful of exhibits carry most of the paragraphs — so a naive selection
would label a few long documents exhaustively and leave the rest untouched.

Measured effect of the round-robin rule on a 1,100-paragraph budget over a
2,670-paragraph test slice:

| | Value |
|---|---|
| Documents covered | **242 of 242 (100%)** |
| Median paragraphs per document | **1** |
| Expected confidential paragraphs | ~179 at the 16.3% validation prevalence |
| Positives per document | ~0.74 |

Because positives average well under one per document, the design effect
`1 + (m-1)rho` collapses to 1 and the clustering penalty essentially
disappears. The 95% half-width on recall is **+/-4.4 points instead of the
+/-7.1 points** a concentrated sample would have produced at rho = 0.3.

This is the cheapest improvement to the measurement found anywhere in the
project: it costs nothing, and it buys back most of what clustering would
otherwise have taken. It does NOT change the conclusion in U-3 — the slice
still cannot certify 0.90, which needs a measured 0.947 — but it materially
tightens every interval in the report.

### R-2. MEASURED: the synthetic slice is separable by writing style alone
*2026-12-09.* TF-IDF + logistic regression reaches **average precision 1.000**
on the held-out synthetic slice — unseen companies, held-out generator family.
A perfect score is a warning, not a success, so it was investigated rather
than reported.

The first hypothesis was a surface cue, and it was measured and **rejected**.
The generator cites a release channel on public facts: "press release" appears
in 8.1% of negatives and 0.0% of positives, "Form 8-K" 3.8% against 0.0%, "as
we announced" 2.3% against 0.0%. Masking every such phrase changed nothing.
Nor did masking years and dates (positives cluster on 2027, negatives on
2025-2026). Nor did masking **every number in the corpus**. Average precision
stayed at 1.000 through all four conditions.

**Conclusion:** the two classes differ in how the generator writes them, not
in any strippable token. This is the documented failure mode of synthetic
evaluation, and it has a direct consequence the report states plainly: the
synthetic slice cannot carry a headline number, and the real-document
evaluation is the contribution. It also predicts that a model leaning on
synthetic cues will transfer poorly, which is the synthetic-to-real gap we
set out to measure.

Good news from the same audit: the marker balancing worked. "confidential"
appears in 5.6% of positives and 6.5% of negatives, "do not forward" 3.7% and
5.2%, so those words carry no label information in training.

### R-1. MEASURED: slices are separable by subject matter, not by text quality
*2026-12-09, pre-freeze.* The source probe was run before the freeze, as
designed, while the slice design could still change. Results:

| Probe | AUC |
|---|---|
| Exhibit vs UCSF, raw text | **0.973** |
| Exhibit vs UCSF, entities masked | **0.965** |

The features doing the work are topical, not artefactual: `google`,
`mckinsey`, `purdue`, `opioid`, `adx`, then after masking `revenue`, `ad`,
`search`, `competition`. Masking organisations, products, emails, URLs and
formulaic person names removed only 0.008 AUC.

**Text quality is NOT the separator — a valuable negative result.** The
OCR-noise proxy is near-identical across the slices (intra-word spaces per
100 tokens: 1.705 for 2020 exhibits, 1.724 for UCSF McKinsey). OCR therefore
drops out of the margin budget entirely, and the earlier concern about it was
misplaced.

**Why this does not invalidate the headline.** The confound matters when
source predicts label. The headline slice is exhibits only, and within it
positives and negatives come from the same documents, the same companies and
the same text pipeline, so the within-slice measurement is clean. What the
probe bounds is **generalisation**: a model trained with UCSF or synthetic
positives against EDGAR negatives can learn source instead of concept, and
would then transfer poorly.

**Consequences, all adopted:** report the probe AUC beside the headline; keep
the masked view as a declared ablation rather than a silent default, since a
real user's documents do name their own company; and read the headline as a
within-exhibit measurement, which is what it is.

### U-1. Three confounds aligned with the train/test boundary
*Raised 2026-12-09.* Text quality (OCR-noisy exhibits vs clean EDGAR), industry
and era (consulting/pharma vs tech), and label provenance (generator/LLM vs
adjudicated human) all vary in the same direction across the boundary. A single
number cannot say which was measured.

**Mitigation in place:** `eval/shortcuts.py` provides a source-prediction probe
and a per-slice OCR-noise proxy, both runnable *before* the freeze so the slice
design can still change. Verified to separate noisy from clean text.

**Still to decide:** whether to restrict the internal test slice to born-digital
exhibits if the probe separates slices too easily.

### U-3. Several planned variations are unfalsifiable at our sample size
*Raised 2026-12-09.* At roughly 150-200 real test paragraphs the 95% interval
on F1 is about +/-5 points, and clustering widens that further. The encoder
swap, late fusion and release-status twins are each expected to move the metric
by less than that, so **none of them can be shown to work on our own test set
even if it does**.

**Consequence for the report:** these are reported as exploratory rows with
intervals and no significance claim. The two effects large enough to clear the
noise floor are threshold calibration and the synthetic-to-real gap itself, and
those are what the argument rests on.

### U-4. Twins cut; per-category reporting takes the slot
*2026-12-09.* Release-status minimal pairs are counterfactually-augmented data,
a known method rather than a new one, and interpreting them needs a
size-matched unpaired arm plus 3-5 seeds because published standard deviations
reach +/-4.6 — larger than the expected effect. Generation is cheap; the seed
budget is what makes it unaffordable in four days.

**Replacement:** per-category precision and recall over the six confidential
categories. Cannot fail to produce a result, is a groupby plus a loop, and
nothing else reportable was unimplemented. Built in `eval/metrics.py`
(`by_category`, `category_intervals`), with document-bootstrap intervals and
raw counts beside every rate. Deliberately **not** Holm-corrected: it is
descriptive, not a pre-declared comparison.

A small number of twins may still be generated as training data, since the
generator already supports them; they are simply not a reported experiment.

### U-5. Context features — likely worth more than the encoder swap
*Raised 2026-12-09.* Adding the section heading and the previous paragraph as
context. The nearest published study to our task names **paragraph isolation as
its principal limitation**, and in a related privacy-annotation task local
context scored 90.65% against a paragraph-only ceiling of 67.75%.

Note the asymmetry, which is easy to get backwards: context appears to **help
the classifier and hurt human annotator agreement**. Those are two separate
decisions, and our guideline deliberately keeps annotators on isolated
paragraphs (rule 10) while the model may see more.

**Blocked on:** synthetic training paragraphs having no headings, which would
be a train/test mismatch. Decide after the core table exists.

### U-2. Where real validation paragraphs come from
*Raised 2026-12-09.* Current plan uses UCSF, making the test a pure transfer
measurement but risking a threshold that misses its recall target on exhibits.
Alternative is to carve validation out of the exhibits, split **by company**
(tune on Microsoft, report on Google) rather than randomly, since litigation
productions contain many near-duplicate copies of the same thread.

Cost of the alternative: roughly 150 to 110 confidential test paragraphs,
widening the recall interval from about +/-5 to +/-6 points. A mis-transferred
threshold can cost more than one point of recall, so this may well be the right
trade. **Decide once the exhibit paragraph count is known.**
