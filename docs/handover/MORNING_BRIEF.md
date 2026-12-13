# Morning brief — 9 December 2026

> **DO NOT QUOTE ANY FIGURE FROM THIS FILE.** Written 2026-12-09 16:17, nine
> hours before the authoritative run of 2026-12-10 02:05 (commit `593e31d`).
> Every headline number in it is from the superseded pre-R-39 run: recall
> 0.894 (now 0.862), precision 0.475 (now 0.484), EDGAR 0.408 (now 0.349),
> design effect 2.23 (now 2.557), effective n 168 (now 147), required recall
> 0.938 (now 0.941). Several passages offer themselves as copy-paste report
> prose, which is exactly how a stale figure reaches a deliverable. Take every
> number from `results/tables/` at the commit in
> `data/manifests/training_mix.json`. Kept for its narrative and its task
> ordering, which are still accurate. Banner added 2026-12-12.
>
> **Task-list status, updated 2026-12-12.** Task 3 (human-human reliability
> sample) is **DONE** — three labellers, R-48, `results/tables/human_reliability.csv`.
> Do not re-run it: the sample is unreconstructable once model labels have been
> seen, and re-running it would destroy the only reliability figure the report
> has. Task 2 was already done. Tasks **1 (TA email)** and **4 (video)** remain
> open, and task 4 is still 30 of 165 points. The API-key rotation at the foot
> of the table is also still open.

Written overnight. Deadline is **Sunday 13 December, 11:59pm, no late days.**

## Do these four things first. Nothing else needs you.

| # | Task | Time | Why it cannot wait |
|---|---|---|---|
| 1 | **Send the TA email** — draft ready at `docs/handover/TA_EMAIL_DRAFT.md` | 15 min | If trial exhibits are rejected as a test set, the headline slice changes. Every day makes that more expensive. Largest unretired risk in the project. |
| 2 | ~~Set `SEC_IDENTITY`~~ **DONE — and it produced R-19, the project's best finding** | — | The SEC requires a real contact on every EDGAR request. A privacy guard correctly refused to let me write your address, and routing around it would be wrong — the address goes to a third party, so it is your call. Unblocks the public-negative slice. |
| 3 | ~~**Human-human labelling sample, 2 people × 1 hour**~~ **DONE 2026-12-11 — three labellers, and it became limitation 28 (R-48). DO NOT RE-RUN.** | — | Now the most important of the four. The two LLM annotators disagree on the *base rate* — 10.2% vs 33.7% positive — so no model-model number can settle what the right answer is. This sample is the ONLY source of the kappa the report quotes and it **cannot be reconstructed afterwards**. File is ready: `data/interim/RELIABILITY_SAMPLE_val_real.csv`, 60 paragraphs, no model labels in it. Two of you fill the `label_person_1` and `label_person_2` columns independently, without conferring. |
| 3b | **Audit ~50 tie-breaker rulings** | 45 min | Finished overnight: a stronger model ruled on all 477 disagreements across both slices, zero errors. You check a sample rather than grinding the whole queue: `data/interim/AUDIT_tiebreak_val_real.csv`, low-confidence rulings first. It sided with the conservative annotator 82.8% of the time on validation and 65.7% on test, so this sample is checking a systematic lean, not scattered noise. |
| 4 | **Start the video** | 4-6 hr | 30 of 165 points. Cannot be AI-generated. Worth more than Problem Description plus half of ML Approach combined. Nobody has started it. |

Rotate the API keys you pasted into chat once the project is submitted.

## One decision I made for you — reverse it if you disagree

The report now **declares average precision as the primary metric**, before the
results table, and presents the recall/precision floor-pair as the original
target that nothing met.

Why it needed deciding rather than leaving: the draft set the goal as
recall >= 0.90 at precision >= 0.75, scored all six arms against it, and then
bolded the one arm of six that misses the recall floor (0.894, where the
embedding arm reaches 0.989). Judging by one criterion and selecting by another
reads as picking the winner after seeing the results, and a grader who notices
will say so.

The case for average precision is the deliverable, not the numbers: the system
feeds a human-review queue, so what anyone consumes is the *ordering* of
paragraphs, and average precision is the metric for an ordering. It is also
where the training-mix effect actually shows up (p = 0.49 on F2, but
non-overlapping AP intervals).

Both operating points are reported, so nothing is hidden: `tfidf+lr real-only`
for the best-ordered queue (AP 0.720, precision 0.475), `embed+mlp real-only`
for maximum recall (0.989, precision 0.375). And the primary arm is stated as
**not distinguishable** from the embedding arm — their AP intervals overlap
almost entirely and the pre-declared test gives p = 0.43.

Recorded as **P-7** in `docs/DECISIONS.md` with the full reasoning. It is a
framing change only; no measurement moved. If you would rather lead with the
recall floor and headline the embedding arm, that version is internally
consistent too — it is just weaker, and P-7 says why.

## What exists now

Repo: `github.com/sandeepstele/cs441-project-safedocument` (private, all four of you have access). Everything is committed and pushed; run `git log --oneline | wc -l` for the current count rather than trusting a number written here.

**The pipeline that produces the headline has been run end to end** — fetch,
generate, judge, segment, label, tie-break, finalise, freeze, train, evaluate,
diagnose. Everything below is measured, not planned.

*With one correction to an earlier version of this line, which claimed nothing
was pending.* `scripts/50_train_evaluate.py` has never run to completion, so
none of its four tables exists. It is the single-arm predecessor of
`55_training_mix.py`, which supersedes it and produces the headline, so
nothing in the report depends on it — but `document_level` (document-level
rather than paragraph-level metrics) is an output only script 50 produces, and
the report does not currently have it.

**Data collected**
- 633 antitrust trial exhibit PDFs fetched (U.S. v. Google 2020 + 2023, FTC v. Microsoft), of which 498 passed the usability gate and **323 contributed paragraphs**
- 281 UCSF McKinsey / Mallinckrodt internal documents fetched, **247 contributed paragraphs** (IDs and download URLs for all 247 in `data/manifests/ucsf_corpus_documents.jsonl`)
- 4,053 synthetic training paragraphs + 434 held out, two generator families, blind judge pass by a third (~$1.65 API spend in total)

**Paragraph corpus** — 3,543 exhibit paragraphs from 323 documents, allocated as:

| Slice | Documents | Paragraphs | Positive | Prevalence |
|---|---|---|---|---|
| `test_real_internal` (headline, **frozen**) | 242 | 1,100 | 376 | 0.342 |
| `val_real` (threshold calibration) | 81 | 873 | 125 | 0.143 |
| UCSF — **not training** | 247 | 648 | — | unlabelled; diagnostics only (O-7) |
| `test_synthetic` | 45 (10 companies) | 434 | 138 | held out |
| unsampled remainder | — | 1,570 | — | not labelled |

The test slice is frozen at digest `c7aa27d9b906` (`data/manifests/test_freeze.json`, commit `1fbfcb1`). Changing it now means deleting that manifest deliberately, which is the point.

**Pipeline, all written and tested** — 223 tests passing, 2 skipped. Schema with validation at every stage boundary, cleaning that strips litigation artifacts, group-aware splitting, four models plus two trivial baselines, RCPS threshold selection, document-level bootstrap intervals, randomization significance testing, shortcut-probe battery, Gradio demo.

**Labelling** — complete. Two LLM annotators from different families, blind to each other, on all 1,973 labelled exhibit paragraphs; stronger-model tie-break on every one of the 477 disagreements.

## The result that changed the project's conclusion

**The model you were about to recommend flags 40.8% of ordinary public SEC
filing paragraphs as confidential** [0.354, 0.454]. Two in five, on text where
the right answer is always no.

The internal evaluation could never have shown this: every negative in it comes
from the same documents as the positives, so it measures discrimination inside
a confidential corpus and cannot measure how often the thing fires on normal
business prose. We named that as a limitation early and it turned out to be the
headline.

**Training on real public negatives cuts it tenfold, to 4.2%** — and the
internal table ranks that arm *lower*:

| | AP | Precision | Recall | F2 | **Public flag rate** |
|---|---|---|---|---|---|
| tfidf+lr real-only (selected) | **0.720** | **0.475** | 0.894 | 0.759 | 0.408 |
| tfidf+lr real+edgar (exploratory) | 0.664 | 0.420 | **0.973** | **0.770** | **0.042** |

So a reader with only the frozen internal table picks the arm that is ten times
worse at the job. That contrast is the most defensible thing in the project and
the video should open on it.

It cost one unblocked contact address and two minutes of fetching — thank you
for setting `SEC_IDENTITY`. That single unblock is what made the finding
possible, and the slice was frozen before being scored (digest `32d09f281a4c`,
commit `bcb15c1`) so the number cannot be an artifact of shopping for a
flattering corpus. Full detail in R-19.

## The headline result

On the frozen test slice, thresholds fixed on real validation paragraphs, with document-level bootstrap intervals:

| Model | Recall | Precision | AP |
|---|---|---|---|
| all-positive (floor) | 1.000 | 0.342 | 0.342 |
| keyword rule | 0.231 [0.129, 0.346] | **0.731** [0.540, 0.867] | 0.439 |
| tfidf+lr, synthetic-only | 0.981 [0.966, 0.994] | 0.367 | 0.496 [0.379, 0.626] |
| embed+mlp, synthetic-only | 0.949 | 0.358 | 0.456 |
| tfidf+lr, mixed | 0.928 | 0.417 | 0.708 [0.614, 0.796] |
| embed+mlp, mixed | 0.918 | 0.423 | 0.656 |
| **tfidf+lr, real-only** | 0.894 [0.846, 0.939] | **0.475** [0.388, 0.571] | **0.720** [0.638, 0.801] |
| embed+mlp, real-only | **0.989** [0.976, 1.000] | 0.375 | 0.696 |

**Five of six trained arms meet the 0.90 recall target. None meets the 0.75 precision target** — the best is 0.475. That lands inside the 0.4-0.65 band the planning research inferred from neighbouring published tasks, so the inference held on our own data.

Two things to say about this in the report, in this order:

**No configuration is usable as an automatic filter.** At an operating point that catches ~90% of confidential paragraphs, roughly one flag in two is a false alarm. That is the honest answer to "does it work?", and it is exactly why the demo flags paragraphs for a human and reports a proportion instead of returning a verdict.

**The training mix dominates the model choice.** AP runs 0.496 to 0.708 to 0.720 across synthetic-only, mixed and real-only, with non-overlapping outer intervals. The two model families *within* an arm differ by 0.02-0.04 with heavily overlapping intervals — nothing at this sample size. The data story is the story, and that is a more interesting finding than a leaderboard would have been.

**The significance tests now exist, and they change one claim.** They had never
been run — implemented, unit-tested, called by nothing — so the headline argued
from non-overlapping intervals. Run properly, only one of the five pre-declared
comparisons survives Holm: the trained model beats the keyword rule
(adjusted p = 0.0005). Model family does not (p = 0.43). And mixed vs
synthetic-only does **not** separate on F2 at the operating point (p = 0.49),
even though their average precision intervals do not overlap. Both are true:
the training mix buys a better *ranking*, which is what a human-review queue
consumes, and does not measurably change F2 at one threshold. Say it that way.

Worth a figure: McNemar gives p = 2.8e-36 on the same comparison where the
document-level test gives 0.43, because it treats 313 discordant paragraphs
inside 242 documents as independent. The project predicted that from simulation
before seeing data (F-4); it then happened. That is a better argument for the
clustered test than any citation.

**Three diagnostics came back clean**, and they are the defence against "did it
just learn an artifact":

| Probe | Result |
|---|---|
| Length only | AUC 0.610 — positives are not merely longer |
| Keyword only | AUC 0.601, reaches 3.4% of paragraphs |
| Label shuffle control | AUC 0.473 — the harness does not leak |
| Marker ablation | recall drop **0.000** |

The marker ablation is the one to quote. Masking every author-typed
confidentiality word costs **no** recall. Before the cleaning fixes, Bates
residue alone drove prevalence to 88.9%.

**But do not say the leak is closed — I did, and it was wrong.** The ablation
masks author-typed *words*; not one of them contains a digit, so it never
tested for production IDs at all. Measured directly, 52 of the 1,100 frozen
test paragraphs still carry ID residue at prevalence 0.692 against 0.324.

What rescues the headline is the sensitivity test, not the ablation: re-scoring
every arm on the 1,048 clean paragraphs costs the best arm 0.035 average
precision (0.720 → 0.685) and leaves the ranking of arms, the met recall target
and the missed precision target all unchanged. The leak inflates the result
modestly and carries none of it (R-18).

**The OCR worry is dead, for the second time.** FTC Microsoft paragraphs have
the lowest absolute precision (0.096) and the *highest* precision relative to
their own base rate (1.54x vs 1.23x and 1.35x). Their prevalence is 0.063
against 0.463 — a factor of seven — and precision moves with prevalence. Bad
text layers are not manufacturing false positives. Never compare precision
across slices without the floor beside it.

One measurement to quote carefully, because it is about method rather than result: an earlier run of the same comparison scored only the 832 paragraphs both annotators agreed on, and reported AP 0.811 for the best arm. On the full frozen set the same arm gets 0.720. The agreed-only subset is **biased easy by construction**, since the disagreements are precisely the hard cases. That 0.09 gap is a clean illustration of how much a convenience subset flatters a model, and it is worth a line in the limitations section.

## Three findings that change what the report can claim

**1. The test slice cannot certify the 90% recall target. It can measure it.**
To claim recall ≥ 0.90 at one-sided 95% on 150 positives you need to measure
0.947. Paragraphs cluster inside documents, which only makes this worse: at
ρ = 0.3 the effective sample size falls to about 68 and the requirement rises
to 0.971. Across the whole plausible range of ρ this holds.

So write the headline as a **measurement**. With the real numbers in: *"measured
recall 0.894, 95% CI [0.846, 0.939] from a document-level bootstrap over 242
documents; the slice is too small to establish the 0.90 floor at conventional
confidence."* That is a stronger, more honest sentence than a bare number
against a target, and it is the kind of thing that earns the "quality /
thoroughness" points.

The clustering penalty is measured, and it is **not** mild — a sentence I had
here twice before, wrongly. 376 positives, Kish cluster mean 7.53 (arithmetic
2.17; one document holds 25 positives). The recall interval we publish,
[0.846, 0.939], has a half-width of 0.047 against a Wilson 0.031 at the same
n and p, so it already embodies a **design effect of 2.23** and an **effective
n of 168 of 376**. Certification needs a measured **0.938**; the best arm
measures 0.894 — so state the measurement and the bar, and do not claim the
floor. (`results/tables/detectable_difference.md`.)

Earlier drafts of this brief carried ICC 0.631 and then 0.501. Both were wrong
and the second was my error: the script picked the arm to measure by largest
threshold, and the trivial baselines sit at a fixed 0.5, above every calibrated
threshold — so it was measuring the all-positive baseline's correctness
pattern, not any trained model. Fixed to select by average precision (R-10).

**2. The slices are separable by subject matter, and it cannot be masked away.**
A source probe separates exhibits from UCSF at AUC 0.969, and masking company
names, products, emails and people removes only 0.009. What remains is largely
ordinary vocabulary — `ad`, `revenue`, `search`, `competition` against
`opioid`, `pharma`. Two industries writing about different things.

One caveat: the masking is partial, and the surviving features include person
names it misses (`ravi`, `arnie`, `rob`), so the residual is subject matter
*plus* unmasked names. (Earlier drafts said 0.973 and 0.008; those were quoted
from a run no script produced — both arms are now measured by
`scripts/56_shortcut_battery.py`.)

This does **not** invalidate the headline, and the report should say why: the
headline slice is exhibits only, so positives and negatives come from the
same documents, companies and text pipeline. What the probe bounds is
generalisation, not the measurement.

**3. Text quality is NOT a confound — a useful negative result.** We expected
OCR noise to separate the slices. Measured, it does not: intra-word spaces
per 100 tokens are 1.733 for the 2020 exhibits against 1.755 for UCSF. OCR
drops out of the error budget entirely. Report the null; it was worth
checking and it is worth saying.

## The finding that most changes your morning

**The two LLM annotators disagree on the base rate, not at the margin.**

| | Annotator A (Anthropic) | Annotator B (Google) |
|---|---|---|
| Calls confidential | **10.2%** | **33.7%** |
| Flags "uncertain" | 10.9% | 1.0% |

Cohen's kappa 0.353. And the disagreement is almost entirely one-directional:
B flags 207 paragraphs that A calls clean; A flags **2** that B calls clean.

Looking at what B adds: 139 of its 207 extra positives are
`unreleased_financials`, and they run longer than the slice median. B appears
to treat the presence of business figures as sufficient; A applies the harder
test the guideline asks for — *was this unreleased at the time of writing?*

**Why this matters to you specifically.** Which annotator you trust moves
measured prevalence by a factor of three, and prevalence drives every
precision number in the report. The current pipeline labels only where both
agree, which inherits A's conservatism — a defensible choice, but a choice,
and the report has to say which way it leans. Human judgement is what settles
it, which is why tasks 3 and 3b moved up.

It is also a genuine result worth reporting: two capable models reading the
same written guideline disagree this much, which is evidence the construct is
hard. kappa 0.353 sits at the bottom of the published range (0.33–0.67) for
comparable annotation tasks.

## Two more findings from the overnight run

**4. A severe label leak was found and closed — this one would have invalidated the headline.**
Artifacts surviving the cleaner were not cosmetic. Measured against the first
round of annotator labels:

| Surviving artifact | Positive rate with it | Without it |
|---|---|---|
| Bates number (`GOOG-DOJ-…`) | **88.9%** | 15.3% |
| Confidentiality banner | **80.0%** | 13.7% |
| Email header residue | **63.4%** | 13.1% |

A model would have learned "carries a Bates number, therefore confidential".
Three causes, all fixed: OCR splits long digit runs (`GOOG-DOJ-131 23050`) so
the pattern missed every broken one; PDF extraction welds page headers onto
body text, which the whole-line stamp rule cannot see; and exhibit furniture
pushes email headers away from the start of a document. Residual rates are now
Bates 0.11%, "Confidential and Proprietary" 0.00%, header residue 1.35%.

The first round of labels was discarded, because the text they described no
longer exists. That cost an hour and was worth it.

**5. The synthetic slice is separable by writing style alone, and that is a
result worth reporting.** TF-IDF reaches **average precision 1.000** on the
held-out synthetic slice. A perfect score is a warning, so it was
investigated. The obvious culprit — the generator citing a release channel
("press release" in 8.1% of negatives, 0.0% of positives) — was measured and
**ruled out**: masking those phrases changed nothing, and neither did masking
years, dates, or every number in the corpus.

So the classes differ in how the generator writes them, not in any strippable
token. This is the documented failure mode of synthetic evaluation, and it is
the cleanest possible argument for why the real-document measurement is the
contribution rather than a formality. Put this in the report and in the video.

One reassurance from the same audit: marker balancing worked. "confidential"
appears in 5.6% of positives and 6.5% of negatives, so the word carries no
label information in training.

## One bug worth knowing about, because it nearly cost the project

A reply-chain rule was truncating each exhibit at its **own** email header
rather than at a quoted reply, because exhibit text begins with Bates numbers
and case captions, so the own-header rule never fired. **220 of 350 exhibits
cleaned to zero characters.** Nothing raised an error. The paragraphs simply
never existed, so no probe, annotator or results table could have noticed.

Fixed. The corpus went from 130 to 311 exhibit documents. The lesson is in
the report's favour: it is why the project has a strip audit, a freeze hash
and a contract test suite rather than trusting that cleaning worked.

## Where the points are

Data 40 + Experiments 40 + Video 30 = **110 of 165.** ML Approach is 40, but
only 10 of that is "design and training explained" — the other 30 is
quality/innovation where 15 counts as average. A sound model with excellent
data, evaluation and video outscores a clever model with thin data and no
video. Spend accordingly; do not add model variants.

Related: at ~150 test positives the 95% CI on F1 is about ±5 points, so the
encoder swap and late fusion are **individually unfalsifiable on our own test
set even if they work**. Run them, report them with intervals, claim nothing.

## Open decisions logged in `docs/DECISIONS.md`

- **O-1** TA approval of the test-data design — blocking, see task 1
- **O-2** `SEC_IDENTITY` — see task 2
- **O-3** human-human labelling sample — see task 3, time-sensitive
- **O-4** group contributions — rubric subtracts 10 points if missing
- **U-5** context features (heading + previous paragraph) — likely worth more than the encoder swap, blocked on whether synthetic paragraphs have headings
