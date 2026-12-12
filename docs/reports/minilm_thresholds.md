# MiniLM threshold trade-offs

On 1,100 previously evaluated exhibit paragraphs, lowering the cutoff from
0.230 to 0.0042 caught 49 additional positives and raised 161 additional
false alarms. The reference labels came from the project's LLM annotation
pipeline. Of 376 positives, reaching 90% recall required 339 catches.
The lower cutoff caught 337.

| Cutoff | Calibration recall | Exhibit precision | Exhibit recall | Exhibit F1 | Public filings flagged | UCSF negatives flagged |
|---|---:|---:|---:|---:|---:|---:|
| 0.0042 | 93.8% | 48.7% | 89.6% | 63.1% | 32.0% | 36.3% |
| 0.207 | 90.6% | 59.1% | 76.6% | 66.7% | 10.2% | 14.7% |
| 0.230 | 87.5% | 59.8% | 76.6% | 67.1% | 9.2% | 14.1% |

The [comparison](../../results/tables/minilm_threshold_comparison.csv) uses
the original archived real-only MiniLM scores at the exact cutoffs shown.
The public and UCSF samples contain 3,576 and 518 negatives respectively.
UCSF includes only negatives agreed on by both annotators. The project
had already evaluated these documents, so these comparisons are exploratory.
A cutoff selected from this table needs independent validation.

## How the demo uses these results

The three candidates were fixed for the archived comparison. All three
remain in the table above. The demo menu was simplified after the comparison
(commit `b708404`). It retains 0.0042 and 0.230 alongside the original
calibrated MiniLM cutoff. These are user choices, with no claim that the
retained settings are optimal.

The archived metrics count a score at or above the cutoff as positive.
The demo marks paragraphs with scores close to the cutoff for human review
([R-50](../DECISIONS.md#r-50-local-model-selection-and-threshold-display)).
The table does not measure how often that happens, how many disclosures
are marked Clear, or how accurately a person resolves those cases.

## Why the cutoff changes so sharply

The [sweep](../../results/tables/minilm_threshold_sweep.csv) used a five-seed
refit at `0cbb963` of the real-only model trained by
`scripts/55_training_mix.py` at `593e31d`. It trained on 590 paragraphs and scored 283 calibration paragraphs
from 41 separate documents. All five final losses matched the original run
to four decimal places. The sweep evaluated 2,561 cutoffs including every
distinct score. A score equal to the cutoff counts as positive.

Only 32 calibration paragraphs were positive. The third and fourth lowest
positive scores were about 0.00422 and 0.20746. Moving from 0.207 to 0.0042
caught one extra positive and added eight false alarms on calibration.
The cost of that change differed substantially on the exhibit test set.

[Refit and sweep settings](../../data/manifests/minilm_threshold_sweep.json) ·
[Archived score comparison](../../data/manifests/minilm_threshold_comparison.json)

## Reproducibility of the website model

We [compared the website’s MiniLM refit](../../scripts/76_verify_minilm_calibration.py)
at checkout `7ae8383` with the original scores from `593e31d` on all 283
calibration paragraphs. The [largest absolute score difference](../../data/manifests/minilm_calibration_agreement.json)
was 2.75 × 10⁻⁶. Both models made identical binary decisions at the original
cutoff and all three cutoffs above, so calibration precision, recall and F1
were unchanged at each cutoff. This check used no frozen test examples.

## Provenance

Results commit `4a4423a`. The local script `reports/minilm-calibration/sweep.py`
produced the calibration scores. A separate inline calculation applied the
grid in the sweep manifest. For each cutoff, count scores at or above it
among positives and negatives to obtain catches and false alarms.
The local `reports/minilm-calibration/compare.py --include-frozen-test`
used archived scores for all four slices. The public tables contain
aggregate counts.

## Reproduction

Run from the repository root with the project environment and the five
original archive parts in `human-label-safe-doc-team-share/`. Use
`--share-dir PATH` to select a different directory. Each invocation writes
CSV, Markdown and a run manifest in a fresh directory under `reports/`.

```sh
.venv/bin/python scripts/72_minilm_threshold_sweep.py
.venv/bin/python scripts/73_minilm_threshold_comparison.py --include-frozen-test
```

Script 72 needs the base MiniLM weights and writes a private calibration.csv.
To repeat just the sweep, supply `--calibration-csv PATH` to script 72.
The original refit scores reproduce the published grid exactly. A fresh fit
can yield small numerical differences, particularly at score boundaries.
Script 73 uses the archived scores directly.
