**Operating point per model. Calibrated by RCPS on real validation paragraphs, except the trivial baselines (fixed by definition) and the keyword rule (hand-set at 'any marker present'; see ANY_MARKER_THRESHOLD).**

| model                                                  | threshold   |
|:-------------------------------------------------------|:------------|
| all-negative                                           | 0.500       |
| all-positive                                           | 0.500       |
| embed+mlp [mixed]                                      | 0.045       |
| embed+mlp [real+edgar [exploratory]]                   | 0.092       |
| embed+mlp [real-only]                                  | 0.355       |
| embed+mlp [synthetic-only]                             | 0.000       |
| finetune+minilm [mixed]                                | 0.005       |
| finetune+minilm [real+edgar [exploratory]]             | 0.005       |
| finetune+minilm [real-only]                            | 0.003       |
| finetune+minilm [synthetic-only]                       | 0.001       |
| finetune+minilm head256 [mixed]                        | 0.005       |
| finetune+minilm head256 [real+edgar [exploratory]]     | 0.005       |
| finetune+minilm head256 [real-only]                    | 0.003       |
| finetune+minilm head256 [synthetic-only]               | 0.001       |
| finetune+minilm headtail256 [mixed]                    | 0.005       |
| finetune+minilm headtail256 [real+edgar [exploratory]] | 0.005       |
| finetune+minilm headtail256 [real-only]                | 0.003       |
| finetune+minilm headtail256 [synthetic-only]           | 0.001       |
| keyword-rule                                           | 0.000       |
| length-only                                            | 39.000      |
| tfidf+lr [mixed]                                       | 0.248       |
| tfidf+lr [real+edgar [exploratory]]                    | 0.095       |
| tfidf+lr [real-only]                                   | 0.354       |
| tfidf+lr [synthetic-only]                              | 0.169       |
