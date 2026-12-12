# Labelling run: what to do

**For the three people doing the reliability labelling. About an hour, start to
finish, including reading this.**

## What you are doing and why it matters

You are labelling 60 paragraphs as confidential or not. Two or three of you do
it independently, and the agreement between you is the number the report
quotes as inter-annotator reliability.

It has to be humans. `docs/labelling_guideline.md` §5 is blunt about why:

> Agreement between two LLM annotators at temperature 0 is *not* an
> inter-annotator reliability statistic and must never be reported as one.
> Reliability measures how much a judgment varies across independent judges;
> two deterministic decoders have no sampling variability to measure.

Right now the report has a reliability claim with no measurement behind it.
Until this is done, that section is quoting a machine-machine figure under a
human-agreement heading, which is a violation of our own frozen guideline.

**The sample cannot be redrawn.** Once anyone has seen it next to a model's
prediction, independence is gone and the number is unrecoverable. That is why
several steps below look fussier than they need to be.

## Step 0 — get the sample file

You need `RELIABILITY_SAMPLE_test_real_internal.csv`. It is **not in git**: it
holds the paragraph text, and that text contains real people's names and
contact details, so it stays out of the repository. `data/interim/` is
gitignored precisely so nobody commits it by accident.

Ask the project owner. It is probably already in the project Drive folder you have, at
`data/interim/`. Put it at that path in your own checkout.

Do not post it in a group chat, do not attach it to anything, and delete your
copy when the run is over.

## Step 1 — read the guideline

Ten minutes on `docs/labelling_guideline.md`. The whole task is one question:

> At the moment this paragraph was written, would its author's organisation
> have been harmed by this paragraph becoming public?

Yes is **1**. No is **0**. Judge each paragraph on its own.

Two traps the guideline calls out, which are worth knowing before you see
them:

- **Not** "is it marked confidential?" A paragraph can carry
  `CONFIDENTIAL — DO NOT FORWARD` and disclose nothing. One IBM study of
  internal documents that *all* carried such a cue found the phrase alone gave
  only 57% precision.
- **Not** "is this public today?" These documents became public through
  litigation. Judge the status *when it was written*. An unreleased Q3 figure
  from 2014 is confidential even though the annual report published it later.

Everything you need is reproduced on the tool's first screen, so you will not
need a second window open.

## Step 2 — practise on the pilot

```bash
python tools/make_label_page.py --pilot --person 1
```

Use **your own** number: 1, 2 or 3. Agree who is who before anyone starts, and
do not change it halfway.

That opens a page with twelve invented paragraphs. No real company, no real
person, nothing sensitive. It takes five minutes and exists so your first
real paragraph is not also your first ever paragraph.

Controls: `0` and `1` to answer. When you answer `1`, keys `1`–`7` pick the
category. `S` skips a paragraph whose OCR is unreadable. `←` goes back.

## Step 3 — compare your pilot answers, then stop comparing

This is the one moment you are *allowed* to discuss paragraphs, and you
should. Guideline §4 step 1 asks for exactly this: compare, and talk through
every disagreement.

Pay attention to three of the twelve in particular — a boilerplate email
disclaimer, a paragraph whose only sensitive content is a personal phone
number and home address, and a paragraph carrying a CONFIDENTIAL marker above
an all-hands agenda. All three are **0**. If any of you said 1, that is worth
five minutes now rather than a wrecked kappa later.

After this conversation, you do not discuss paragraphs again until every file
is pushed.

## Step 4 — the real pass

```bash
python tools/make_label_page.py --real --person 1 --i-am-labelling-for-real
```

The long flag is deliberate. `--pilot` is the default, so a mistyped command
practises rather than spending the real sample.

60 paragraphs, roughly 30–45 minutes. Most are two or three sentences; a few
are much longer. Your progress saves as you go, so closing the tab or shutting
the laptop costs nothing — reopen and you are where you left off.

While you label:

- **Do not talk to the other labellers about any paragraph.** Not "what did
  you put for the one about the acquisition", not a hint, not a face.
- **Do not look at any model prediction**, any file under `results/`, or any
  other labeller's export.
- If you genuinely cannot read a paragraph, skip it with `S`. The sample is
  sized at 60 to absorb a few and still clear the guideline's floor of 50.

## Step 5 — push your labels

Press **Export**. You get `RELIABILITY_LABELS_person_<N>.csv`, holding your
paragraph IDs and your answers and **no document text** — which is why it is
safe to commit.

The done screen prints these with your own number filled in:

```bash
mv ~/Downloads/RELIABILITY_LABELS_person_1.csv data/human_labels/
git add data/human_labels/RELIABILITY_LABELS_person_1.csv
git commit -m "Human reliability labels, person 1"
git pull --rebase
git push
```

Then say you have pushed — **but not what you labelled.**

## What happens next

Once at least two files are in, anyone can run:

```bash
.venv/bin/python scripts/49_human_reliability.py
```

It writes `results/tables/human_reliability.{csv,md}` and a provenance
manifest. Two labellers give one kappa; three give all three pairs, each with
a document-level bootstrap interval. They are reported separately, not pooled,
because pairs whose base rates differ should not be averaged.

**Expect kappa between 0.5 and 0.75.** Published work on comparable
judgements reports 0.33 to 0.67 — expert UK government sensitivity reviewers
reached 0.55, two FOIA-expert attorneys reached 0.67, and twelve trained law
students on a similar construct reached 0.30. So a figure in that band is a
normal result and not a failure.

Above 0.75 is worth a second look. On a judgement this contested it usually
means the labellers converged on a simpler rule than the guideline describes,
rather than that the guideline is unusually clear.

## Things that would cost us the measurement

- Committing `RELIABILITY_SAMPLE_*.csv`. It has the text in it.
- Moving a generated page out of `tools/local/`. Those embed the text too, and
  `tools/local/` is gitignored for that reason.
- Comparing answers before every file is pushed.
- Editing an export by hand. Export again instead; script 49 checks the
  columns and stops rather than computing a kappa over the wrong one.
- Labelling after seeing a model prediction on the same paragraphs.

## If something goes wrong

**The command says a sample is missing.** The file is not at
`data/interim/RELIABILITY_SAMPLE_test_real_internal.csv`. See step 0.

**The page opens but says "Choose the sample file".** You opened the committed
`tools/label.html` rather than your generated copy in `tools/local/`. Run the
command in step 2 or 4 and use the page it opens.

**You picked the wrong person number.** Run the command again with the right
one and relabel. Progress is stored per person, so nothing is mixed up, and
delete the wrong export if you already made one.

**`git push` is rejected.** Someone else pushed first. `git pull --rebase`,
then push again.
