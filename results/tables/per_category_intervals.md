**Per-category recall with document-level bootstrap intervals, tfidf+lr [real-only]**

| model                | category              | n_positive   | n_documents   | recall   | ci_low   | ci_high   | ci_width   |
|:---------------------|:----------------------|:-------------|:--------------|:---------|:---------|:----------|:-----------|
| tfidf+lr [real-only] | unreleased_financials | 53           | 37            | 0.925    | 0.833    | 0.984     | 0.151      |
| tfidf+lr [real-only] | strategy_ma           | 120          | 67            | 0.883    | 0.814    | 0.952     | 0.138      |
| tfidf+lr [real-only] | legal                 | 26           | 23            | 0.923    | 0.800    | 1.000     | 0.200      |
| tfidf+lr [real-only] | personnel             | 7            | 7             | 0.857    | 0.571    | 1.000     | 0.429      |
| tfidf+lr [real-only] | product_ip            | 104          | 48            | 0.760    | 0.653    | 0.866     | 0.213      |
| tfidf+lr [real-only] | deal_terms            | 66           | 44            | 0.909    | 0.840    | 0.970     | 0.130      |
