# Human reliability labels

**Doing the labelling? The instructions are in [`LABELLING.md`](../../LABELLING.md)
at the repository root. This file only explains what lands here and why.**

## What lands here

One CSV per labeller, exported by the labelling tool:

```
RELIABILITY_LABELS_person_1.csv
RELIABILITY_LABELS_person_2.csv
RELIABILITY_LABELS_person_3.csv
```

Each holds `para_id`, `doc_id`, that labeller's `label_person_<N>` and
`category_person_<N>`, and nothing else.

## Why this folder is tracked when the rest of `data/` is not

`.gitignore` excludes `data/raw/`, `data/interim/` and `data/processed/`,
because those hold document text and the corpus contains real employees'
names, emails and phone numbers. CLAUDE.md keeps that text off the
repository; what may be published is document IDs, paragraph offsets, labels
and download scripts.

The exports here are exactly that: IDs and labels, no text. So they travel
through git, while the sample they were made from does not. That asymmetry is
the whole data-handling design of this run — the sample reaches a labeller
privately, and only their answers come back.

## What must never be put here

- `RELIABILITY_SAMPLE_*.csv` — holds the paragraph text.
- A generated page from `tools/local/` — embeds the text as well.
- Anything containing paragraph text, in any form.
- A hand-edited export. Export again from the tool;
  `scripts/49_human_reliability.py` checks the columns and stops rather than
  computing a kappa over the wrong one.

## What consumes them

```bash
.venv/bin/python scripts/49_human_reliability.py
```

Writes `results/tables/human_reliability.{csv,md}` and
`data/manifests/human_reliability.json`. It is the only script in the
repository that passes `is_reliability=True` to `agreement_report`; scripts 45
and 58 both pass `False`, because they compare two LLM annotators and
`docs/labelling_guideline.md` §5 forbids reporting that as a reliability
coefficient.
