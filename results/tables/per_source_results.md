**Precision and recall by source case, tfidf+lr [real-only]. Prevalence sits beside precision because the two move together.**

| source                  | n_paragraphs   | n_positive   | prevalence   | tp   | fp   | fn   | precision   | recall   | precision_lift_over_floor   |
|:------------------------|:---------------|:-------------|:-------------|:-----|:-----|:-----|:------------|:---------|:----------------------------|
| exhibit_doj_google_2020 | 256            | 88           | 0.344        | 77   | 89   | 11   | 0.464       | 0.875    | 1.349                       |
| exhibit_doj_google_2023 | 588            | 272          | 0.463        | 249  | 189  | 23   | 0.568       | 0.915    | 1.229                       |
| exhibit_ftc_microsoft   | 256            | 16           | 0.062        | 10   | 94   | 6    | 0.096       | 0.625    | 1.538                       |
