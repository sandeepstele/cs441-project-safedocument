"""Synthetic corpus generation: fact sheets, attribute grid, generators, judge.

What this package produces
--------------------------
- `data/manifests/synthetic_factsheets.json` — the fact-sheet universe (the
  ground truth every synthetic label is derived from), written by
  `factsheets.write_manifest`.
- `data/processed/synthetic_train.parquet` and
  `data/processed/synthetic_test.parquet` — canonical `safedoc.schema.Paragraph`
  rows, written by `scripts/20_generate_synthetic.py` (`--stage bulk` / `test`).
  `--stage pilot` writes `data/interim/synthetic_pilot.parquet`, which is
  deliberately *not* merged into training.
- `data/processed/synthetic_judge_labels.parquet`,
  `data/interim/synthetic_disagreements.jsonl` and
  `results/tables/synthetic_judge_agreement.{json,md}`, written by
  `scripts/21_judge_synthetic.py`.
- `results/logs/generation_log.jsonl` — every attempt, prompt and failure
  (`generate.GenerationLogger`), which is what makes the report's disclosure
  paragraph writable.

What it reads
-------------
Nothing from disk except its own fact-sheet manifest (`factsheets.load_manifest`)
and, in the judge pass, the parquet files above. No real document text is read
here, by design: see the hard constraint in `CLAUDE.md`.

Modules
-------
- `factsheets` — fictional companies with public/secret facts; the label rule.
- `attributes` — the per-document attribute grid and its reproducible draw.
- `generate` — provider clients, prompts, validation, conversion to the schema.
- `judge` — blind cross-family relabelling and the agreement report.

Who calls it
------------
`scripts/20_generate_synthetic.py` and `scripts/21_judge_synthetic.py` only.
Nothing in `models/` or `eval/` imports this package; they read the parquet.

# why: the two decisions a reader should not have to reconstruct — the label is
# derived from a fact sheet rather than asserted by the generator, and the judge
# is always the *other* model family — are documented at the top of
# `factsheets.py` and `judge.py` respectively. Results measured on this corpus
# live in `docs/DECISIONS.md` R-2, R-4 and R-5; R-2 and R-5 in particular say
# this corpus cannot carry a headline number.
"""
