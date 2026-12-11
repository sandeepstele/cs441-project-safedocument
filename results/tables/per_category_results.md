**Per-category counts and rates on the frozen test slice, tfidf+lr [real-only]. Descriptive; not Holm-corrected.**

| model                | category              | n_positive   | n_documents   | n_recalled   | recall   | note                                 | share_of_positives   |
|:---------------------|:----------------------|:-------------|:--------------|:-------------|:---------|:-------------------------------------|:---------------------|
| tfidf+lr [real-only] | unreleased_financials | 53           | 37            | 49           | 0.925    |                                      | 0.141                |
| tfidf+lr [real-only] | strategy_ma           | 120          | 67            | 106          | 0.883    |                                      | 0.319                |
| tfidf+lr [real-only] | legal                 | 26           | 23            | 24           | 0.923    |                                      | 0.069                |
| tfidf+lr [real-only] | personnel             | 7            | 7             | 6            | 0.857    | few positives; interval will be wide | 0.019                |
| tfidf+lr [real-only] | product_ip            | 104          | 48            | 79           | 0.760    |                                      | 0.277                |
| tfidf+lr [real-only] | deal_terms            | 66           | 44            | 60           | 0.909    |                                      | 0.176                |
