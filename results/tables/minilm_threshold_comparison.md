Archived real-only MiniLM predictions at three fixed cutoffs. Dashes indicate metrics omitted for negative-only samples.

| dataset | threshold | n | caught | missed | false_alarms | correct_negatives | precision | recall | false_positive_rate | f1 |
|---|---|---|---|---|---|---|---|---|---|---|
| calibration | 0.0042 | 283 | 30 | 2 | 28 | 223 | 0.5172 | 0.9375 | 0.1116 | 0.6667 |
| calibration | 0.207 | 283 | 29 | 3 | 20 | 231 | 0.5918 | 0.9062 | 0.0797 | 0.7160 |
| calibration | 0.23 | 283 | 28 | 4 | 18 | 233 | 0.6087 | 0.8750 | 0.0717 | 0.7179 |
| test_real_internal | 0.0042 | 1100 | 337 | 39 | 355 | 369 | 0.4870 | 0.8963 | 0.4903 | 0.6311 |
| test_real_internal | 0.207 | 1100 | 288 | 88 | 199 | 525 | 0.5914 | 0.7660 | 0.2749 | 0.6674 |
| test_real_internal | 0.23 | 1100 | 288 | 88 | 194 | 530 | 0.5975 | 0.7660 | 0.2680 | 0.6713 |
| edgar_test | 0.0042 | 3576 | 0 | 0 | 1145 | 2431 | — | — | 0.3202 | — |
| edgar_test | 0.207 | 3576 | 0 | 0 | 363 | 3213 | — | — | 0.1015 | — |
| edgar_test | 0.23 | 3576 | 0 | 0 | 328 | 3248 | — | — | 0.0917 | — |
| ucsf_negatives | 0.0042 | 518 | 0 | 0 | 188 | 330 | — | — | 0.3629 | — |
| ucsf_negatives | 0.207 | 518 | 0 | 0 | 76 | 442 | — | — | 0.1467 | — |
| ucsf_negatives | 0.23 | 518 | 0 | 0 | 73 | 445 | — | — | 0.1409 | — |
