**Paired document-bootstrap intervals on the AVERAGE PRECISION difference. Threshold-free, so unaffected by the keyword rule's hand-set operating point.**

| comparison                       | model_a               | model_b                   | ap_difference   | ci_low   | ci_high   | excludes_zero   | n_valid_resamples   | in_holm_family   |
|:---------------------------------|:----------------------|:--------------------------|:----------------|:---------|:----------|:----------------|:--------------------|:-----------------|
| embedding_vs_tfidf               | embed+mlp [real-only] | tfidf+lr [real-only]      | -0.023          | -0.101   | 0.052     | False           | 10000               | True             |
| mixed_vs_synthetic_only_training | tfidf+lr [mixed]      | tfidf+lr [synthetic-only] | 0.208           | 0.143    | 0.270     | True            | 10000               | True             |
| tfidf_vs_keyword_rule            | tfidf+lr [real-only]  | keyword-rule              | 0.281           | 0.216    | 0.352     | True            | 10000               | True             |
| tfidf_vs_length_only             | tfidf+lr [real-only]  | length-only               | 0.189           | 0.065    | 0.278     | True            | 10000               | False            |
