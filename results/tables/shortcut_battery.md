**Crippled baselines on 873 labelled val_real paragraphs from 81 documents**

| probe                 | asks                                  | auc   | auc_rank_wordcount   | coverage   | passes   | note                                                           |
|:----------------------|:--------------------------------------|:------|:---------------------|:-----------|:---------|:---------------------------------------------------------------|
| length_only           | does length alone predict the label   | 0.735 | 0.794                |            | nan      | nan                                                            |
| keyword_only          | how far obvious vocabulary gets alone | 0.601 |                      | 0.034      | nan      | nan                                                            |
| label_shuffle_control | does the harness leak (must be ~0.5)  | 0.473 |                      |            | True     | AUC must sit near 0.5; anything higher means the harness leaks |
