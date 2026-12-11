# Human reliability labels

This folder collects one CSV per labeller. It is tracked by git, unlike the
rest of `data/`, because these files hold paragraph IDs and labels and no
document text.

## Why this exists

`docs/labelling_guideline.md` v1.1 §5 requires that **two human team members
independently double-label at least 50 paragraphs** from the real-internal
slice, blind to each other and to the model labels. Cohen's kappa on that
sample is the only inter-annotator reliability figure the report is allowed to
quote. Agreement between the two LLM annotators is a consistency check and the
guideline says it "must never be reported as one."

The sample was drawn on 2026-12-09 and sat unfilled. Until it is filled, the
report has a reliability claim with no measurement behind it.

## What each labeller does

You need two files: `tools/label.html` from this repository, and the sample
itself, `RELIABILITY_SAMPLE_test_real_internal.csv`.

**The sample does not come from git.** It lives in `data/interim/`, which is
ignored, because it contains the document text and that text includes real
people's names and contact details. Get it from Sandeep directly. Do not
commit it, and do not post it anywhere.

1. Open `tools/label.html` in a browser. No server, no install.
2. Choose the sample file and say which labeller number you are. Agree the
   numbers between you beforehand and do not change yours halfway.
3. Label all 60 paragraphs. `0` and `1` on the keyboard; when you answer `1`,
   `1`-`7` picks the category. `S` skips a paragraph whose OCR is unreadable.
   Roughly 30-45 minutes. Progress saves as you go, so closing the tab is safe.
4. Export. You get `RELIABILITY_LABELS_person_<N>.csv`, holding only your own
   two columns.
5. Move it here and push:

```bash
mv ~/Downloads/RELIABILITY_LABELS_person_1.csv data/human_labels/
git add data/human_labels/RELIABILITY_LABELS_person_1.csv
git commit -m "Human reliability labels, person 1"
git pull --rebase
git push
```

Then say you have pushed — **but not what you labelled.** If any two of you
compare answers before every file is in, the agreement figure stops measuring
anything, and the sample cannot be redrawn.

## Reading the guideline first

Spend ten minutes on `docs/labelling_guideline.md` before you start. The whole
question is one sentence:

> At the moment this paragraph was written, would its author's organisation
> have been harmed by this paragraph becoming public?

The guideline's §3 settles the cases that would otherwise split you: already
announced information is 0, boilerplate confidentiality notices are 0,
personal data on its own is 0. The labelling tool reproduces all of it
on screen, so you do not need a second window open.

## Once the files are in

```bash
.venv/bin/python scripts/49_human_reliability.py
```

That writes `results/tables/human_reliability.{csv,md}` and a provenance
manifest. With two labellers it reports one kappa; with three it reports all
three pairs separately, each with a document-level bootstrap interval. It does
not pool them, because pairs whose base rates differ should not be averaged.

Expect kappa between 0.5 and 0.75. Published work on comparable tasks reports
0.33 to 0.67, so a figure in that band is normal and not a problem. Above 0.75
is worth a second look: on a judgement this contested it more often means the
two of you converged on a simpler rule than the guideline describes.

## What not to put here

- `RELIABILITY_SAMPLE_*.csv` — holds the text.
- Anything with paragraph text in it, in any form.
- A file edited by hand. Export again from the tool instead; script 49 checks
  the columns and will stop rather than compute a kappa over the wrong one.
