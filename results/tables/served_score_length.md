**How much of the served model's ranking is paragraph length? tfidf+lr [real-only] at threshold 0.338, scored on the held-out calibration half of val_real. Residualising length out of the score is a LINEAR fit on log word count, so the surviving AUC is a floor on non-length ranking, not an estimate. Bands with too few of a class are listed anyway, because where the positives are absent is part of the finding.**

| scope         | n_paragraphs   | n_positive   | prevalence   | spearman_score_vs_words   | spearman_p   | auc_score   | auc_word_count   | auc_score_length_residualised   |
|:--------------|:---------------|:-------------|:-------------|:--------------------------|:-------------|:------------|:-----------------|:--------------------------------|
| overall       | 283            | 32           | 0.113        | 0.482                     | 0.000        | 0.960       | 0.945            | 0.787                           |
| 0-40 words    | 221            | 2            | 0.009        |                           |              |             |                  |                                 |
| 40-91 words   | 22             | 3            | 0.136        |                           |              |             |                  |                                 |
| 91-250 words  | 14             | 8            | 0.571        |                           |              | 0.667       | 0.604            |                                 |
| 250-inf words | 26             | 19           | 0.731        |                           |              | 0.985       | 0.594            |                                 |
