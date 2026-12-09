**Document-bootstrap intervals, synthetic test slice**

| model             | threshold   | certified_on_val   | recall               | precision            |
|:------------------|:------------|:-------------------|:---------------------|:---------------------|
| all-positive      | 0.500       |                    | 1.000 [1.000, 1.000] | 0.318 [0.261, 0.375] |
| all-negative      | 0.500       |                    | 0.000 [0.000, 0.000] | nan [nan, nan]       |
| keyword-rule      | 0.000       | True               | 1.000 [1.000, 1.000] | 0.318 [0.261, 0.375] |
| tfidf+lr          | 0.687       | True               | 0.971 [0.933, 1.000] | 0.993 [0.976, 1.000] |
| embed(minilm)+mlp | 0.585       | True               | 0.906 [0.853, 0.953] | 0.862 [0.798, 0.917] |
