# Comparing model predictions with individual reviewers

The three reviewers labeled a blind sample of 60 paragraphs from the
existing internal test set. Their answers provide separate reference labels
for the same documents. The team used these labels for human reliability
analysis. Model training and threshold calibration used other data.

The [81 comparisons](../../results/tables/human_model_comparison.csv)
pair each reviewer with 24 archived configurations at their published
cutoffs and three additional cutoffs for real-only MiniLM. Each comparison
uses the reviewer's completed answers. A true positive means both the
reviewer and the model flagged the paragraph.

| Reviewer | Answered | Labeled positive | Real-only TF-IDF F1 | MiniLM F1 at 0.0042 | MiniLM F1 at 0.207 | MiniLM F1 at 0.230 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 60 | 27 | 69.0% | 61.3% | 60.4% | 60.4% |
| 2 | 59 | 24 | 55.6% | 58.6% | 53.1% | 53.1% |
| 3 | 58 | 22 | 54.9% | 50.9% | 60.9% | 60.9% |

Reviewer 1 agreed most closely with real-only TF-IDF by Cohen's kappa
(0.402). For reviewer 2 the keyword rule had the highest kappa (0.260).
For reviewer 3 the length baseline (0.356) and MiniLM at 0.207 and 0.230
(0.352) gave similar results. These are descriptive comparisons on a
small, shared sample. The 95% Wilson intervals for accuracy assume
independent paragraphs and may be too narrow where documents contribute
multiple paragraphs. Human reliability is reported separately in
[the pairwise table](../../results/tables/human_reliability.md).

The [run manifest](../../data/manifests/human_model_comparison.json)
records the archived scores, label inputs and access to frozen data at
commit 0cbb963. Predictions were matched by paragraph ID and classified
positive at or above each cutoff.

Results commit `4a4423a`. The local analysis ran
`reports/human-comparison/evaluate.py --include-human-and-frozen` against
scores from `scripts/55_training_mix.py` at `593e31d`. The manifest records
the local script digest and the subsequent accuracy interval calculation.

## Reproduction

From the repository root with the project environment, run the following
command with the original five archive parts in `human-label-safe-doc-team-share/`
or supply their directory with `--share-dir PATH`.

```sh
.venv/bin/python scripts/74_human_model_comparison.py --include-frozen-test --include-human-labels
```

The script joins the archived scores to the tracked exports, computes the
Wilson intervals and writes CSV, Markdown and a manifest under `reports/`
in a fresh directory. The manifest records both access flags.
