**Per-category counts and rates on the frozen test slice, tfidf+lr [real-only]. Descriptive; not Holm-corrected.**

| model                | category              | n_positive   | n_documents   | n_recalled   | recall   | note                                 | share_of_positives   |
|:---------------------|:----------------------|:-------------|:--------------|:-------------|:---------|:-------------------------------------|:---------------------|
| tfidf+lr [real-only] | unreleased_financials | 53           | 37            | 49           | 0.925    |                                      | 0.141                |
| tfidf+lr [real-only] | strategy_ma           | 120          | 67            | 108          | 0.900    |                                      | 0.319                |
| tfidf+lr [real-only] | legal                 | 26           | 23            | 24           | 0.923    |                                      | 0.069                |
| tfidf+lr [real-only] | personnel             | 7            | 7             | 7            | 1.000    | few positives; interval will be wide | 0.019                |
| tfidf+lr [real-only] | product_ip            | 104          | 48            | 84           | 0.808    |                                      | 0.277                |
| tfidf+lr [real-only] | deal_terms            | 66           | 44            | 64           | 0.970    |                                      | 0.176                |
