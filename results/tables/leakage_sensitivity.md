**Every arm re-scored on the 1048 frozen test paragraphs with NO production-ID residue, at unchanged thresholds. 52 paragraphs excluded; their prevalence is 0.692 against 0.324.**

| model                                | n_paragraphs   | n_positive   | prevalence   | precision   | recall   | average_precision   |
|:-------------------------------------|:---------------|:-------------|:-------------|:------------|:---------|:--------------------|
| all-negative                         | 1048           | 340          | 0.324        |             | 0.000    | 0.324               |
| all-positive                         | 1048           | 340          | 0.324        | 0.324       | 1.000    | 0.324               |
| embed+mlp [mixed]                    | 1048           | 340          | 0.324        | 0.403       | 0.909    | 0.614               |
| embed+mlp [real+edgar [exploratory]] | 1048           | 340          | 0.324        | 0.351       | 0.971    | 0.625               |
| embed+mlp [real-only]                | 1048           | 340          | 0.324        | 0.357       | 0.988    | 0.669               |
| embed+mlp [synthetic-only]           | 1048           | 340          | 0.324        | 0.339       | 0.944    | 0.419               |
| keyword-rule                         | 1048           | 340          | 0.324        | 0.678       | 0.174    | 0.396               |
| length-only                          | 1048           | 340          | 0.324        | 0.468       | 0.726    | 0.501               |
| tfidf+lr [mixed]                     | 1048           | 340          | 0.324        | 0.396       | 0.924    | 0.674               |
| tfidf+lr [real+edgar [exploratory]]  | 1048           | 340          | 0.324        | 0.400       | 0.971    | 0.635               |
| tfidf+lr [real-only]                 | 1048           | 340          | 0.324        | 0.455       | 0.882    | 0.685               |
| tfidf+lr [synthetic-only]            | 1048           | 340          | 0.324        | 0.349       | 0.982    | 0.450               |
