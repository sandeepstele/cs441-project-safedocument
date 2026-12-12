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

## Why the cutoff changes so sharply

The [sweep](../../results/tables/minilm_threshold_sweep.csv) used a five-seed
refit of the real-only model from the training-mix experiment at commit
0cbb963. It trained on 590 paragraphs and scored 283 calibration paragraphs
from 41 separate documents. All five final losses matched the original run
to four decimal places. The sweep evaluated 2,561 cutoffs including every
distinct score. A score equal to the cutoff counts as positive.

Only 32 calibration paragraphs were positive. The third and fourth lowest
positive scores were about 0.00422 and 0.20746. Moving from 0.207 to 0.0042
caught one extra positive and added eight false alarms on calibration.
The cost of that change differed substantially on the exhibit test set.

[Refit and sweep settings](../../data/manifests/minilm_threshold_sweep.json) ·
[Archived score comparison](../../data/manifests/minilm_threshold_comparison.json)
