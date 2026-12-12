# SafeDocument triage — Dec 9, 01:00 CST

Written by the planning/testing session (cs441-proj-cf) for the project owner and the
other three sessions. Supersedes the schedule in `SafeDocument project plan.md`,
which was written for a nine-day run starting Dec 4.

**Clock: 4 days 15 hours to the Dec 13 23:59 deadline. No late days.**

## 0. The one number this plan leads with

**Zero labelled paragraphs exist.** As of 08:57 on Dec 9: 841 exhibit PDFs and
281 UCSF documents are downloaded, eight commits have landed, the model and
evaluation layers are complete and tested — and **no paragraph has been
extracted into the schema and labelled.**

Everything built so far is compressible work that agents did in parallel
overnight. The labelling round is the incompressible work, it gates the
headline number, the threshold, the kappa and the synthetic-to-real gap, and it
has not started. **Today's only real objective is to reach first labelled
paragraphs.** Every decision below should be read as serving that.

The path is now short and de-risked — see §1b: ~1–2 hours of extraction to the
first 100 clean paragraphs, then 90–150 minutes of human labelling. It fits in
today. It does not fit in Dec 12.

---

## 1. The binding constraint is human hours, not agent hours

Agents can produce data, models and tables in parallel and overnight. Four
things on this project cannot be produced by an agent at all:

| Item | Rubric | Human hours | Can an agent do it? |
|---|---|---|---|
| Video, 5–6 min | **30** | 4–6 | **No — "You may not use AI to generate the video or slides"** |
| Human–human double-labelled subsample | gates the kappa claim | 2 (×2 people) | No |
| TA confirmation on exhibit test set + LLM training data | −20 if wrong | 0.25 | No |
| Report assembly, group contributions | −10 if missing | 2–3 | Partly |

That is **9–12 hours of irreducible human time** inside a window where the project owner
also sleeps. Everything below is organised around protecting it.

**Consequence for every agent: produce artifacts that paste directly into the
report and slides.** A results table that needs a human to reformat has cost
more than it saved. Every number goes to `results/tables/` as a committed CSV
*and* a markdown block.

## 1b. Exhibit decision — GO on DOJ Google, CUT FTC v. Microsoft

Decided Dec 9 on a census of the downloaded files. **Cut #7 fires: one
collection family, not three.**

| Collection | Files | Pages | Text layer |
|---|---|---|---|
| doj_google_2023 | 168 | 1,897 | **99%** |
| doj_google_2020 | 220 | 1,727 | **97%** |
| ftc_microsoft (stratified 33) | 33 | 250 | **27%** |

**Yield — measured over the full local corpus, superseding all earlier
estimates:** doj_google_2023 gives **2,455** usable ≥40-word paragraphs from
3,426 pages (0.717/page); doj_google_2020 gives **1,108** (0.642/page), or 892
excluding `UPXD` demonstratives. **Combined ~3,563.** The earlier transferred
figure of 1.5 paragraphs/page was ~2× optimistic and is retired; 2020 alone
still yields ~7× the 150 target, so cut #7 holds on measured numbers, and 2023
is primary on yield as well as density.

**Yield is extremely concentrated:** median 3 paragraphs per file against a
mean of 8.5, with 22 files in 2023 and 14 in 2020 yielding zero, and the top 12
files of 2023 carrying ~744 of the 2,455. **Rank files by text volume and work
down; do not sample exhibits at random.**

**≥40 words is a proxy for "classifier input", not for "confidential".** Expect
a further 20–40% attrition at labelling, so 150 confidential paragraphs needs
appreciably more than 150 usable ones. Headroom is ~23×, not ~30×. **Use 2023 as primary** (median 1,477 chars/page vs 815 — longer-form,
fewer decks), 2020 as secondary. Time to first 100 clean paragraphs: **1–2
hours of engineering**, after which human labelling dominates.

**Microsoft is cut, and the way it was nearly kept is worth recording.** The
three files we happened to have locally all had text layers — and were
unrepresentative, drawn from the low-numbered native-production block. In a
stratified 33-file sample only 9/33 had text, and **every one of the 23 pure
internal emails yielded zero extractable text.** Deciding from the local three
would have been a costly mistake. It also redacts exactly what we want
(analytical paragraphs blacked out mid-sentence, plus silent inline redaction
inside text layers with no marker) and would need a platform-locked OCR
pipeline four days out.

**Cheap filters:** exclude `UPXD*` (expert demonstratives) and 2023 `PTX####A`
(expert-report figures). Pull 20–30 filtered internal exhibits, not all 488.

**Google's redactions are benign for us** — visible in-text `Redacted` tokens
replacing email addresses, i.e. personal identifiers rather than business
substance, so they are programmatically filterable and the confidential content
survives. Google exhibits also carry *graded* markers (`HIGHLY CONFIDENTIAL`,
`Attorney-Client Privileged and Confidential`, `INTERNAL ONLY`, `NEED TO KNOW
BASIS ONLY`), which is richer for labelling — but these are precisely the
markers that must be stripped before the model sees them, so they belong in
`has_author_marker`, never in `text`.

### The source probe will fire, and there is a mitigation

The slices are separable at ~100% by hand-written regex alone. Measured in a
22-file sample: exhibit stamps in 21/22, Bates numbers in 17/22 (up to 60 per
file), literal `Redacted` in 12/22, digit-inside-word errors at 55 per 27,418
tokens, and pervasive spurious intra-word spaces (`J eff`, `d isplay`). Against
clean EDGAR text that is a perfect slice-identity shortcut. Making the source
probe a freeze precondition was correct.

**Mitigation — symmetrize the noise.** Stripping regexes kill stamps and Bates
numbers (~30 lines, non-negotiable) but cannot fix `perforn1ance` or `J eff`.
So **inject matched synthetic OCR noise into the SEC slice** at the measured
rate using the observed confusion set (`m→n1/rr1`, `l→1`, `h→b`, plus
intra-word spaces — concentrated in headers, addresses and case numbers, not
body prose). Then strip, then run the probe, and report the probe result beside
the headline. **Fallback if time runs out:** report confidentiality *within*
the exhibit slice only, where noise is constant across both classes and cannot
carry label information — sidesteps the confound entirely at the cost of not
testing cross-domain generalisation.

**A second leak stripping does not touch:** these are all Google/Samsung/ad-tech
documents, so *topic* ("sell-side", "Ad Manager", "MADA", "RSA") is itself
slice-identifying. The source probe catches this too.

**Two caveats, stated honestly in the report.** The Google yield rate of
1.5 paragraphs/page was transferred from the Microsoft measurement rather than
measured on Google directly — the conclusion is insensitive, since Google leads
on parseable pages by 12× before any rate applies. And Google's text layers are
partly a *producer-side* OCR layer, so we inherit its errors and cannot re-OCR
at higher quality.

## 2. Rubric arithmetic says where to spend

Total 165. Data (40) + Experiments (40) + Video (30) = **110 of 165, 67%.**
ML Approach is 40, and only 10 of that is "design and training explained" —
the other 30 is quality/innovation, where 15 is *average*.

**A mediocre model with excellent data, evaluation and video scores far higher
than an excellent model with thin data and no video.** The build plan reached
the same conclusion from the research side. Act on it.

| Section | Pts | State today | Risk | What closes it |
|---|---|---|---|---|
| 1 Problem description | 15 | README + guideline already say it well | **Low** | Transcribe into the report template |
| 2 ML approach | 40 | Nothing trained | Medium | Baseline + embed-MLP + fusion is enough for 15; twins/ablations push toward 30 |
| 3 Data | 40 | 3-row pilot manifest only | **High** | The exhibit slice. This is the critical path |
| 4 Experiments | 40 | Nothing | **High** | Per-slice tables, document bootstrap, randomization test, shortcut battery |
| 5 Video | 30 | Not started | **High** | Human, ~5h, Dec 12 |
| 6 Checklist | −60 exposure | Code link retired (`6ea9192`) | Medium | TA email; group contributions section |

## 3. Three blocking items, with deadlines

**B1 — TA email, today.** Nobody has asked whether (a) trial exhibits are
acceptable as the test set and (b) LLM-generated training data is acceptable.
If (a) comes back no, the headline slice evaporates and the fallback must start
immediately, not on Dec 11. This is the single largest unretired risk and it
costs 15 minutes. *Owner: project owner. Deadline: first thing Dec 9.*

**B2 — Schedule the human–human labelling subsample, today.** Cohen's kappa
between two LLM annotators at temperature 0 is not a reliability coefficient —
there is no sampling variability for it to measure, so it reports divergence
between two prompt configurations, not the reliability of the labelling
process. `labelling_guideline.md` §5 currently commits to exactly that design.
**Correction to an earlier version of this document:** the temperature-0
argument above is *our own reasoning*, not a published finding, and must be
presented that way. The conclusion is now better supported than that argument
was: a Dec 2025 multi-dataset study measured human Fleiss κ of 0.784/0.510/0.501
while an **LLM panel on the same items reached 0.045 / −0.032 / −0.010**, and
states plainly that LLM labels are not substitute annotations. Separately, one
benchmark had LLM–LLM κ at 0.679 while the LLM adjudicator against human gold
was only 0.579 — model concordance is not correctness.

Fix: **50 paragraphs, two humans, independent, on the frozen guideline.**

**Calibration, so nobody misreads the result:** two trained professional
reviewers on 447 double-labelled paragraphs in the closest published study
reached **κ = 0.67**. So **0.6–0.7 is a good result on our core, and κ > 0.75
should be treated as a red flag** for construct collapse — annotators
converging on a surface cue rather than the construct. Put this in the
guideline before the pilot so a 0.63 doesn't trigger a panic rewrite.

**Do not widen the annotation unit if pilot agreement is low.** Evidence runs
the other way: showing surrounding context *lowered* agreement in every study
that measured it (0.53→0.38 subjectivity, 0.36→0.20 toxicity, 0.72→0.70 in the
best-controlled experiment, where only 5.2% of labels changed at all). Low
agreement on isolated paragraphs is not diagnostic of a too-small unit. Note
this is a separate question from what the *model* sees, where local context
helps — the project plan conflates the two. Then
the report leads with human–human agreement as the reliability claim, and
LLM–human agreement separately as evidence the annotators track the guideline.
It cannot be reconstructed after the labelling round closes.
*Owner: project owner + one teammate. Deadline: before the labelling round, Dec 10.*

**B3 — Confounds must be measured before the freeze, not after.** Three
confounds are currently aligned with the train/test boundary at once: text
quality (OCR-noisy exhibits vs clean EDGAR), industry and era (consulting and
pharma in train, tech in test), and authorship and label provenance
(LLM-written, LLM-labelled positives in train; real, adjudicated positives in
test). Each is in the plan individually; together they mean one headline number
cannot say which difference it measured.

The source-prediction probe (`evaluation_and_statistics.md` §8) detects this,
and it is **only actionable before the freeze** — if it comes back near-perfect
on surface features, the response is to change the slice design (e.g. restrict
the internal test slice to born-digital exhibits). After the freeze, all that is
left is a caveat. Same for a per-slice character-error-rate proxy. Both are well
under an hour on data we will already have.
*Owner: cs441-proj-13. Deadline: precondition of the freeze.*

## 3b. The noise floor decides most of the cut list

**At n ≈ 150–200 real paragraphs the 95% CI on F1 is about ±5 points.** That
single number settles more of this plan than anything else in it: the encoder
swap, late fusion and twin paragraphs are **individually unfalsifiable on our
own test set even if they work**. Only two effects are large enough to clear
the floor: **threshold calibration**, and **the synthetic-to-real gap itself**.

Consequence — these are demoted, not deleted. Fusion and the encoder swap cost
minutes now that the models exist, so run them and put them in the table, but
**do not claim either is better**; print `minimum_detectable_difference()`
beside the comparison and say in the report that the test set cannot resolve a
difference this small. "We declined to run experiments our evaluation set
cannot resolve" is a strength at this scale, not an omission, and it is the
kind of judgement the Experiments rubric line rewards.

**Restate the target.** Across ~40 published (P,R) pairs on the closest
analogue — Baron, Oard et al. (ACM JOCCH 2021), paragraph-level classification
of once-withheld FOIA Exemption 5 White House records, 3,023 annotated
paragraphs, very nearly our exact task — **none reach R ≥ 0.90 at P ≥ 0.75.**
Their best is P 80.2 / R 87.2 / F1 83.5, and only with reviewer *and* custodian
held constant at ~51% prevalence; typical is P 62–70 / R 72–80, and
cross-custodian precision collapses to **37.9–47.0**.

Recommended: adopt **R ≥ 0.85 at P ≥ 0.60** as the working target, report the
original 90/75 as the proposal's stated requirement, and analyse the gap.
*This changes a stated requirement, so it is the project owner's call (project plan
Decision 5). The evidence says keep-and-miss is the only honest option.*

**B4 — report the trivial all-positive baseline. Blocking.** In one of Baron et
al.'s tables the all-positive baseline reaches **F1 79.3 and beats every
trained classifier.** If that happens on our test set and we have not reported
it, the result is indefensible and a grader will find it. Half an hour
alongside the keyword baseline, which `shortcuts.py` already has.
`tests/test_results_integrity.py` fails if a results table ships without it.

**Retire an unsupported number before it reaches the report.** The project
plan's claim that "adding 100 real examples to 1,000 synthetic raised F1 by 3
to 16 points" traces to a survey that is inconsistent about its own source, and
the paper it points to runs no such experiment. The real figure for
real+synthetic over real-only is typically **0 to +3 macro-F1**. It is
load-bearing for the "labelling real paragraphs is the critical path"
argument — that conclusion still holds on other grounds, but this number
cannot be cited.

**Route scarce human labelling by LLM–LLM disagreement, not model confidence.**
Uncertainty sampling falls *below random* at small budgets, and does so even
with perfect uncertainty estimates. Active learning is rejected outright.

## 3c. The test slice cannot certify 0.90 — decide the headline sentence now

I re-derived this rather than taking it on description; every figure below is
computed, and the script is in the transcript.

**To claim recall ≥ 0.90 at one-sided 95% on 150 positives you need 142/150 =
0.947 measured** (Clopper-Pearson and Wilson agree). At 100 positives you need
96/100; at 200, 188/200.

**Clustering makes it worse, one-way.** Paragraphs cluster inside documents. At
~5 positives per document and ICC ρ = 0.3, the variance inflation factor is
1 + 4ρ = 2.20, so SE ×1.483, the 95% half-width at p = 0.90 goes from ±4.8 to
**±7.1 points**, and effective n falls to **68**. Certifying 0.90 on n_eff = 68
needs 66/68 = **0.971**.

**The conclusion does not depend on guessing ρ:**

| ρ | VIF | effective n | half-width |
|---|---|---|---|
| 0.05 | 1.20 | 125 | ±5.3 pp |
| 0.10 | 1.40 | 107 | ±5.7 pp |
| 0.20 | 1.80 | 83 | ±6.4 pp |
| 0.30 | 2.20 | 68 | ±7.1 pp |
| 0.50 | 3.00 | 50 | ±8.3 pp |

Even at ρ = 0.05 the half-width exceeds the ±5 we had assumed. **A slice this
size can flag a major failure but cannot confirm success, under any slice
design.** ρ is ours to measure; clustering only ever moves this one way.

**Decision — the headline is a measurement, not a certification.** Plan the
sentence now rather than discovering it on Dec 12:

> measured recall 0.91, 95% CI [0.84, 0.95] from a document-level bootstrap;
> the test slice is too small to establish the 0.90 floor at conventional
> confidence.

That is a stronger report than a bare 0.91 against a stated 0.90 target,
because it shows we know what our own sample can and cannot support. It also
settles §3b: **print `minimum_detectable_difference()` against the clustered
effective n, not the raw positive count**, or every comparison in the results
table understates its own floor.

**Freeze precondition #8 — and it is pre-*labelling*, not pre-freeze: a
`val_real` slice must exist.** As of 09:10 Dec 9, extraction has put all 2,154
exhibit paragraphs across 130 documents into `test_real_internal`, and
`val_real` is empty. The design fixes the threshold on **real** validation
paragraphs, and the plan is explicit that a threshold tuned on synthetic text
does not transfer. With every real internal document in the test slice there is
nothing real to calibrate on.

This cannot be repaired after labelling: carving a validation set out of
documents already labelled as test means fitting the threshold on test data.
Split the 130 documents group-aware by `doc_id` **before the labelling round**,
putting large documents on both sides since yield is so concentrated.

**Freeze precondition #7: effective n must be known before the freeze.**
De-duplicate within the positive set first — duplicate exhibits are common in
litigation productions, and each duplicate positive cuts effective n further,
on top of the clustering penalty. Effective n is a property of the frozen
slice, so it has to be computed before freezing, not after.

### Confound diagnostics, priced and ordered

With industry, era, text quality and positive-provenance all changing at one
boundary, the contributions are **not statistically identifiable** from two
slices. The answer is a differencing design: a control establishes an empirical
shift floor, and the effect of interest is what remains.

| # | Diagnostic | Cost | Needs test labels |
|---|---|---|---|
| 1 | Score histograms and the **quantile position of τ** in validation vs test | 15 min | no |
| 2 | Text-quality proxies both slices (OOV, non-ASCII, single-char tokens, broken words, mean token length) | 15 min | no |
| 3 | **Provenance style probe** — discriminate LLM-written from real positives, then correlate its scores with the classifier's on test positives | 45 min | no |
| 4 | **Fill one off-diagonal cell** — any OCR-derived consulting/pharma doc, any native-text tech exhibit, any real non-LLM positive in a training domain | 1 h | no |
| 5 | Microsoft↔Google transfer *within* exhibits as the shift floor, both directions | 30 min | **yes — run last, once** |

**Correction to an earlier emphasis in this document: OCR is the mildest
confound, not the leading one — 2–4 points of F1.** LLM-written training
provenance runs up to a **30-point** drop in the worst label-quality case, and
the damage scales with task subjectivity; "confidential business information"
is a high-subjectivity label. **Diagnostic 3 matters more than diagnostic 2.**
Do 2 anyway because it is 15 minutes and a null is valuable: if the
text-quality distributions overlap, OCR drops out of the margin budget
entirely and the corruption model is never needed.

Diagnostic 4 has the highest scientific value per hour: **one off-diagonal cell
converts a four-way confound into a two-way one.** If something must be cut,
cut something else.

Report the result as a factor table — direction of gap, label-free proxy,
isolated effect, and whether it is isolable at all — naming which rows are
measured and which only bounded, **and including the nulls**.

### Reporting requirements, blocking

- **AP/AUPRC and AUROC beside recall@τ.** AUC is invariant to label shift;
  threshold-dependent metrics are not.
- **Disclose τ, the slice it was fitted on, and the selection rule by name.**
  The plan's "threshold where the CI lower bound meets the target" *is* a
  published method — RCPS in the one-dimensional monotone case — so name it
  rather than describe it. Note the plan's 0.93–0.95 threshold target budgets
  **zero** for distribution shift: those are the sampling margin alone.
- **Do not split the threshold-fitting pool by company** — company is
  confounded with era and OCR status, so that split hard-codes the confound.
- **Report test recall as an interval.** Bare point estimates "create a
  perverse incentive to reduce sample size".
- **Log every diagnostic run, including those not reported.** The file-drawer
  problem is exactly what the freeze discipline is for;
  `tests/test_results_integrity.py` enforces the registry.

## 4. Freeze gate

`scripts/freeze_test_set.py --write` is the single door the test set goes
through, and `pytest tests/test_freeze.py` fails afterwards if any paragraph or
gold label moves. The script already refuses to freeze while any test paragraph
is unlabelled.

**Do not freeze until all four hold:**

1. Source-prediction probe has been run and its result recorded (B3).
2. Per-slice CER proxy recorded (B3).
3. Human–human subsample labelled, kappa computed (B2).
4. TA has confirmed the test source (B1), or the fallback is already in use.
5. **Segmentation is final and `tests/test_text.py` is green.** `para_id` is
   `f"{doc_id}:p{para_idx:04d}"`, so it encodes paragraph position: re-splitting
   a document after an OCR cleaning pass renumbers every paragraph in it and
   breaks the freeze wholesale. That break is *correct* — the labels now attach
   to different spans and must be re-verified — but it is avoidable, and it is
   live while `src/safedoc/text/segment.py` is still being changed. As of
   01:40 Dec 9, four segmentation tests fail (hard-wrap rejoining over-splits
   3 paragraphs into 5; the messy-email path merges 3 into 2). **Freezing on
   top of unstable segmentation would force a re-freeze and waste the one
   artifact that is supposed to be unrepeatable.**

6. **Over-stripping is bounded by auditing the removals, not by changing what
   annotators see.** Every probe in `shortcuts.py` looks for *leakage* — signal
   that shouldn't be there. Over-stripping is the opposite failure, signal
   destroyed, and nothing currently detects it. Marker stripping is worth ~12.7
   points of inflation removal, so it stays; but an over-aggressive rule
   silently deletes true positives.

   The audit: `clean.py` logs every strip as a `Removal` with a preview.
   Collect them corpus-wide, normalise and dedupe — litigation stamps are
   highly repetitive, so 93 PDFs collapse to a few dozen distinct strings per
   rule — then sort by word count descending. A stamp is a handful of words; a
   removal carrying 25+ words is prose. That gives **complete coverage of what
   each rule removes in minutes**, not a sampled estimate. `StripRule` makes
   leave-one-out per-rule attribution cheap, so the output is *which* rule to
   narrow. Prime suspects are the rules matching on phrases rather than on
   structural furniture.

   **Rank removals by share of the host paragraph, not absolute length.** A
   30-word removal from a 200-word paragraph is furniture; a 30-word removal
   from a 35-word paragraph gutted it. Add removed-words ÷ pre-clean paragraph
   words as a second ranking pass. One more column, still label-free, and it
   catches the short paragraphs destroyed by a phrase-matching rule — exactly
   where the phrase-matching rules are most dangerous.

   **Count the silent deletion channel — nothing currently does.**
   `segment.py:62` sets `MIN_PARAGRAPH_WORDS = 8`, and `segment.py:371–373`
   drops any block below it. A paragraph that cleaning reduces under eight
   words is therefore deleted at segmentation and never reaches an annotator,
   a probe or a results table. It is the most severe over-stripping outcome
   and it is invisible in both directions: the removal audit sees the removal
   but not that the paragraph died, and no probe can see a paragraph that is
   not there.

   This needs instrumentation in `segment.py`, not post-hoc analysis: dropped
   blocks never become `Paragraph` records, so the schema's `text`/`text_raw`
   pair only exists for survivors. The measurement is the count of blocks
   where cleaned words < 8 ≤ raw words. It yields a hard reportable sentence —
   "cleaning reduced *n* blocks below the minimum word threshold, removing
   them from the corpus entirely" — and zero is worth reporting too. A
   non-trivial *n* also partly explains any positive-class shortfall.

   **Explicitly rejected: showing annotators `text_raw` instead of `text`.**
   It was proposed so that over-stripping stays visible, and the underlying
   observation is right — if a rule destroys the confidential content, the
   cleaned paragraph discloses nothing, the annotator labels it 0, and it never
   enters the positive set where a removal-fraction check would find it. But
   the fix is worse than the disease. `labelling_guideline.md` §1 deliberately
   shows stripped text so that stamps cannot drive the label, citing a study
   where trusting the cue phrase alone gave only 57% precision. Showing
   `text_raw` would contaminate every gold label with the stamp it is supposed
   to be blind to — also unrecoverable, and more damaging than the problem it
   solves. The removal audit above needs **no labels at all**, so it sidesteps
   the whole dependency.

The drift report now classifies what it sees rather than reporting every
change as possible tampering: re-segmentation, relabelling, additions and
removals each get a distinct message. A guard that cries wolf gets switched
off, and relabelling-after-prediction is the one case that must stay loud.

Freezing is cheap to do and expensive to undo. Re-freezing is allowed but is
recorded in the file's `history` with a reason, and the report must quote the
freeze date and digest.

## 5. Cut list, in order

Cut from the bottom when time runs short. Everything above the line is load-bearing.

**Never cut** (the build plan's own four, and I agree): the different-family
judge pass, the human check of every synthetic *test* paragraph, double
labelling of the real test slice, per-slice reporting with prevalence.

| # | Cut | Cost of cutting |
|---|---|---|
| 1 | Held-out generator family for the synthetic test slice | Weakens a stress test that is not the headline |
| 2 | Synthetic volume beyond ~1,000 examples | None — returns flatten past the knee |
| 3 | ~~Minimal-pair ("twin") share~~ **— CUT, decided Dec 9** | See below; replaced by the per-category breakdown |
| 4 | Gradio demo | Zero rubric points directly; only the optional +1 min of video |
| 5 | SetFit / local-LLM zero-shot row | Loses a comparison row |
| 6 | Encoder swap ablation | One line of code; cut only if the clock is gone |
| 7 | Second and third exhibit collections | Only if one collection already yields ~150 positives |

### Twins (counterfactually-augmented data) — cut, with the reasoning kept

The twin-paragraph idea is **counterfactually-augmented data** (Kaushik, Hovy &
Lipton, ICLR 2020, arXiv:1909.12434). It is not a new method, so it cannot be
claimed as one; the novelty is only in applying it to confidentiality, where
topic and label are unusually entangled (McDonald, ECIR 2017: sensitivity
classification "is not a topic-oriented task").

It is cut because of what it costs to make it *interpretable* rather than
because generation is expensive (generation is ~$2). To report anything either
way it needs a size-matched **unpaired** synthetic arm — otherwise pairing and
extra data volume are confounded — plus 3–5 seeds with standard deviations,
because published std devs reach ±4.6, larger than the effect. The realistic
outcome is a **1–4 point in-distribution regression**, not a gain: Kaushik et
al.'s own numbers show BERT 88.5 vs 90.2, and Joshi & He (ACL 2022) found CAD
can worsen spurious correlations.

**Keep the analysis, drop the experiment.** A paragraph in the report saying we
considered CAD, citing Kaushik, Joshi & He and Huang et al., and explaining why
the seed budget made it uninterpretable in the time available, reads as command
of the literature and costs zero hours. It also pre-empts the obvious reviewer
attack.

**Replacement, same slot:** per-category precision and recall over the six
confidential categories. It is the only major reportable cut not already
implemented (`grep label_category src/safedoc/eval/` returns nothing), costs a
`groupby` plus a loop over `evaluate_slice`, and cannot fail to produce a
result. "We catch unreleased financials at 0.95 recall but personnel at 0.55"
is the most interpretable sentence the report can contain. Report raw counts
beside every rate (~25 per category at 150 positives), use the document
bootstrap for intervals and expect them wide, and **do not Holm-correct across
the six** — it is descriptive, not a pre-declared comparison, and folding it in
would weaken the 4–5 comparisons that are.

**Do not cut:** document-level bootstrap intervals or the randomization test.
They are most of what makes Experiments score above average, and they are an
hour of compute on results that already exist.

## 6. Expectation management on the headline number

The 90% recall / 75% precision target will very likely be missed on real text.
Best comparable published result is P 0.80 / R 0.87 under favourable
conditions; typical is P 0.62–0.73 / R 0.71–0.80. With ~150 positives, a recall
difference under ~8 points is statistically undetectable.

**Write the report so the deliverable is the honest measurement of the
synthetic-to-real gap, with document-level intervals and a kappa beside it —
not a hit on the target.** A miss with a clean analysis scores higher than a
hit on synthetic data, and the grading rubric's "quality / thoroughness /
innovation" lines are where that pays.

## 7. What is being tested continuously

`./.venv/bin/python -m pytest -q` — 0.2s, offline, no model downloads. Run it
before every commit.

- `test_schema.py` — the paragraph contract (owned by cs441-proj-13)
- `test_data_contract.py` — arms itself as data lands: group leakage across
  slices, para_id collisions, verbatim train/test overlap, test slices fully
  labelled, headline slice adjudicated and large enough for its claimed
  interval, document manifests reproducible (unique IDs, checksum, re-fetch URL)
- `test_freeze.py` + `test_freeze_selftest.py` — the freeze gate, plus proof
  that it fires on relabelling, dropped paragraphs and topped-up shards, and
  does *not* fire on a legitimate text-cleaning pass

Status now: 27 passing, 14 armed-and-waiting.
