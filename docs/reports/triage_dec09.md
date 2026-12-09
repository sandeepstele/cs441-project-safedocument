# SafeDocument triage — Dec 9, 01:00 CST

Written by the planning/testing session (cs441-proj-cf) for Sandeep and the
other three sessions. Supersedes the schedule in `SafeDocument project plan.md`,
which was written for a nine-day run starting Dec 4.

**Clock: 4 days 23 hours to the Dec 13 23:59 deadline. No late days.**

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

That is **9–12 hours of irreducible human time** inside a window where Sandeep
also sleeps. Everything below is organised around protecting it.

**Consequence for every agent: produce artifacts that paste directly into the
report and slides.** A results table that needs a human to reformat has cost
more than it saved. Every number goes to `results/tables/` as a committed CSV
*and* a markdown block.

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
costs 15 minutes. *Owner: Sandeep. Deadline: first thing Dec 9.*

**B2 — Schedule the human–human labelling subsample, today.** Cohen's kappa
between two LLM annotators at temperature 0 is not a reliability coefficient —
there is no sampling variability for it to measure, so it reports divergence
between two prompt configurations, not the reliability of the labelling
process. `labelling_guideline.md` §5 currently commits to exactly that design.
Fix: **50 paragraphs, two humans, independent, on the frozen guideline.** Then
the report leads with human–human agreement as the reliability claim, and
LLM–human agreement separately as evidence the annotators track the guideline.
It cannot be reconstructed after the labelling round closes.
*Owner: Sandeep + one teammate. Deadline: before the labelling round, Dec 10.*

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
| 3 | Minimal-pair ("twin") share beyond a token set | Loses some ML-approach innovation credit |
| 4 | Gradio demo | Zero rubric points directly; only the optional +1 min of video |
| 5 | SetFit / local-LLM zero-shot row | Loses a comparison row |
| 6 | Encoder swap ablation | One line of code; cut only if the clock is gone |
| 7 | Second and third exhibit collections | Only if one collection already yields ~150 positives |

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
