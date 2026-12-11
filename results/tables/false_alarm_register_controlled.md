**Flag rate on 518 UCSF paragraphs that TWO independent annotators both labelled negative, from 220 documents, at the same frozen thresholds as the headline. These are internal business memos, so this holds REGISTER constant where the EDGAR slice does not -- the difference between the two tables separates 'flags public prose' from 'flags formal filing prose'. A FLOOR, not a point estimate: agreement-only labels exclude the 73 disagreements and so bias the negative set toward easy negatives. Dispersion columns are deliberately absent (about 2.4 paragraphs per document here against ~99 per EDGAR filing, so they would not be comparable).**

| model                                                  | threshold   | n_paragraphs   | n_documents   | n_flagged   | flag_rate   | flag_rate_ci   |
|:-------------------------------------------------------|:------------|:---------------|:--------------|:------------|:------------|:---------------|
| all-negative                                           | 0.500       | 518            | 220           | 0           | 0.000       | [0.000, 0.000] |
| all-positive                                           | 0.500       | 518            | 220           | 518         | 1.000       | [1.000, 1.000] |
| embed+mlp [mixed]                                      | 0.045       | 518            | 220           | 173         | 0.334       | [0.288, 0.381] |
| embed+mlp [real+edgar [exploratory]]                   | 0.092       | 518            | 220           | 431         | 0.832       | [0.795, 0.866] |
| embed+mlp [real-only]                                  | 0.355       | 518            | 220           | 350         | 0.676       | [0.637, 0.714] |
| embed+mlp [synthetic-only]                             | 0.000       | 518            | 220           | 414         | 0.799       | [0.760, 0.837] |
| finetune+minilm [mixed]                                | 0.005       | 518            | 220           | 188         | 0.363       | [0.312, 0.416] |
| finetune+minilm [real+edgar [exploratory]]             | 0.005       | 518            | 220           | 414         | 0.799       | [0.758, 0.837] |
| finetune+minilm [real-only]                            | 0.003       | 518            | 220           | 450         | 0.869       | [0.841, 0.896] |
| finetune+minilm [synthetic-only]                       | 0.001       | 518            | 220           | 467         | 0.902       | [0.874, 0.927] |
| finetune+minilm head256 [mixed]                        | 0.005       | 518            | 220           | 188         | 0.363       | [0.312, 0.416] |
| finetune+minilm head256 [real+edgar [exploratory]]     | 0.005       | 518            | 220           | 414         | 0.799       | [0.758, 0.837] |
| finetune+minilm head256 [real-only]                    | 0.003       | 518            | 220           | 450         | 0.869       | [0.841, 0.896] |
| finetune+minilm head256 [synthetic-only]               | 0.001       | 518            | 220           | 503         | 0.971       | [0.957, 0.984] |
| finetune+minilm headtail256 [mixed]                    | 0.005       | 518            | 220           | 188         | 0.363       | [0.312, 0.416] |
| finetune+minilm headtail256 [real+edgar [exploratory]] | 0.005       | 518            | 220           | 414         | 0.799       | [0.758, 0.837] |
| finetune+minilm headtail256 [real-only]                | 0.003       | 518            | 220           | 450         | 0.869       | [0.841, 0.896] |
| finetune+minilm headtail256 [synthetic-only]           | 0.001       | 518            | 220           | 467         | 0.902       | [0.874, 0.927] |
| keyword-rule                                           | 0.000       | 518            | 220           | 1           | 0.002       | [0.000, 0.006] |
| length-only                                            | 39.000      | 518            | 220           | 73          | 0.141       | [0.109, 0.174] |
| tfidf+lr [mixed]                                       | 0.248       | 518            | 220           | 216         | 0.417       | [0.371, 0.464] |
| tfidf+lr [real+edgar [exploratory]]                    | 0.095       | 518            | 220           | 419         | 0.809       | [0.770, 0.846] |
| tfidf+lr [real-only]                                   | 0.354       | 518            | 220           | 71          | 0.137       | [0.109, 0.167] |
| tfidf+lr [synthetic-only]                              | 0.169       | 518            | 220           | 451         | 0.871       | [0.839, 0.900] |
