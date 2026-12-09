**Per-category recall with document-level bootstrap intervals, tfidf+lr [real-only]**

| model                | category              | n_positive   | n_documents   | recall   | ci_low   | ci_high   | ci_width   |
|:---------------------|:----------------------|:-------------|:--------------|:---------|:---------|:----------|:-----------|
| tfidf+lr [real-only] | unreleased_financials | 53           | 37            | 0.925    | 0.833    | 0.984     | 0.151      |
| tfidf+lr [real-only] | strategy_ma           | 120          | 67            | 0.900    | 0.839    | 0.960     | 0.121      |
| tfidf+lr [real-only] | legal                 | 26           | 23            | 0.923    | 0.800    | 1.000     | 0.200      |
| tfidf+lr [real-only] | personnel             | 7            | 7             | 1.000    | 1.000    | 1.000     | 0.000      |
| tfidf+lr [real-only] | product_ip            | 104          | 48            | 0.808    | 0.712    | 0.900     | 0.188      |
| tfidf+lr [real-only] | deal_terms            | 66           | 44            | 0.970    | 0.921    | 1.000     | 0.079      |
