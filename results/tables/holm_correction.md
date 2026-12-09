**Holm step-down over the five pre-declared comparisons. Two were cut before unblinding and enter at p = 1.0, which keeps the family size as declared.**

| comparison                       | p_raw   | holm_threshold   | p_adjusted   | significant   |
|:---------------------------------|:--------|:-----------------|:-------------|:--------------|
| tfidf_vs_keyword_rule            | 0.000   | 0.010            | 0.001        | True          |
| embedding_vs_tfidf               | 0.429   | 0.013            | 1.000        | False         |
| mixed_vs_synthetic_only_training | 0.488   | 0.017            | 1.000        | False         |
| fusion_vs_best_single            | 1.000   | 0.025            | 1.000        | False         |
| bge_small_vs_minilm              | 1.000   | 0.050            | 1.000        | False         |
