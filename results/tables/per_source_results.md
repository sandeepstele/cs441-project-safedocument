**Precision and recall by source case, tfidf+lr [real-only]. Prevalence sits beside precision because the two move together.**

| source                  | n_paragraphs   | n_positive   | prevalence   | tp   | fp   | fn   | precision   | recall   | precision_lift_over_floor   |
|:------------------------|:---------------|:-------------|:-------------|:-----|:-----|:-----|:------------|:---------|:----------------------------|
| exhibit_doj_google_2020 | 256            | 88           | 0.344        | 75   | 78   | 13   | 0.490       | 0.852    | 1.426                       |
| exhibit_doj_google_2023 | 588            | 272          | 0.463        | 241  | 180  | 31   | 0.572       | 0.886    | 1.237                       |
| exhibit_ftc_microsoft   | 256            | 16           | 0.062        | 8    | 87   | 8    | 0.084       | 0.500    | 1.347                       |
