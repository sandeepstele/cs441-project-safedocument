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

## UNDER REVIEW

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
