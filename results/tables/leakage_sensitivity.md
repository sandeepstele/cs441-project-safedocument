**Every arm re-scored on the 1048 frozen test paragraphs with NO production-ID residue, at unchanged thresholds. 52 paragraphs excluded; their prevalence is 0.692 against 0.324.**

| model                                                  | n_paragraphs   | n_positive   | prevalence   | precision   | recall   | average_precision   |
|:-------------------------------------------------------|:---------------|:-------------|:-------------|:------------|:---------|:--------------------|
| all-negative                                           | 1048           | 340          | 0.324        |             | 0.000    | 0.324               |
| all-positive                                           | 1048           | 340          | 0.324        | 0.324       | 1.000    | 0.324               |
| embed+mlp [mixed]                                      | 1048           | 340          | 0.324        | 0.398       | 0.912    | 0.622               |
| embed+mlp [real+edgar [exploratory]]                   | 1048           | 340          | 0.324        | 0.351       | 0.971    | 0.636               |
| embed+mlp [real-only]                                  | 1048           | 340          | 0.324        | 0.359       | 0.985    | 0.669               |
| embed+mlp [synthetic-only]                             | 1048           | 340          | 0.324        | 0.343       | 0.965    | 0.426               |
| finetune+minilm [mixed]                                | 1048           | 340          | 0.324        | 0.403       | 0.947    | 0.704               |
| finetune+minilm [real+edgar [exploratory]]             | 1048           | 340          | 0.324        | 0.363       | 0.974    | 0.756               |
| finetune+minilm [real-only]                            | 1048           | 340          | 0.324        | 0.337       | 0.994    | 0.754               |
| finetune+minilm [synthetic-only]                       | 1048           | 340          | 0.324        | 0.325       | 0.976    | 0.441               |
| finetune+minilm head256 [mixed]                        | 1048           | 340          | 0.324        | 0.402       | 0.944    | 0.705               |
| finetune+minilm head256 [real+edgar [exploratory]]     | 1048           | 340          | 0.324        | 0.369       | 0.974    | 0.751               |
| finetune+minilm head256 [real-only]                    | 1048           | 340          | 0.324        | 0.337       | 0.994    | 0.724               |
| finetune+minilm head256 [synthetic-only]               | 1048           | 340          | 0.324        | 0.324       | 0.997    | 0.391               |
| finetune+minilm headtail256 [mixed]                    | 1048           | 340          | 0.324        | 0.403       | 0.947    | 0.708               |
| finetune+minilm headtail256 [real+edgar [exploratory]] | 1048           | 340          | 0.324        | 0.369       | 0.974    | 0.748               |
| finetune+minilm headtail256 [real-only]                | 1048           | 340          | 0.324        | 0.337       | 0.994    | 0.720               |
| finetune+minilm headtail256 [synthetic-only]           | 1048           | 340          | 0.324        | 0.325       | 0.971    | 0.383               |
| keyword-rule                                           | 1048           | 340          | 0.324        | 0.678       | 0.174    | 0.396               |
| length-only                                            | 1048           | 340          | 0.324        | 0.469       | 0.726    | 0.501               |
| tfidf+lr [mixed]                                       | 1048           | 340          | 0.324        | 0.400       | 0.915    | 0.668               |
| tfidf+lr [real+edgar [exploratory]]                    | 1048           | 340          | 0.324        | 0.395       | 0.974    | 0.629               |
| tfidf+lr [real-only]                                   | 1048           | 340          | 0.324        | 0.465       | 0.847    | 0.685               |
| tfidf+lr [synthetic-only]                              | 1048           | 340          | 0.324        | 0.349       | 0.982    | 0.449               |
