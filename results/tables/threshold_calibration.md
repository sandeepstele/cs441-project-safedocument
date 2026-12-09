**Operating point per model. Calibrated by RCPS on real validation paragraphs, except the trivial baselines (fixed by definition) and the keyword rule (hand-set at 'any marker present'; see ANY_MARKER_THRESHOLD).**

| model                                | threshold   |
|:-------------------------------------|:------------|
| all-negative                         | 0.500       |
| all-positive                         | 0.500       |
| embed+mlp [mixed]                    | 0.046       |
| embed+mlp [real+edgar [exploratory]] | 0.148       |
| embed+mlp [real-only]                | 0.301       |
| embed+mlp [synthetic-only]           | 0.000       |
| keyword-rule                         | 0.000       |
| length-only                          | 39.000      |
| tfidf+lr [mixed]                     | 0.241       |
| tfidf+lr [real+edgar [exploratory]]  | 0.096       |
| tfidf+lr [real-only]                 | 0.338       |
| tfidf+lr [synthetic-only]            | 0.170       |
