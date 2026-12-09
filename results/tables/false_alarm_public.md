**Flag rate on 3,576 SEC EDGAR filing paragraphs from 36 companies, TRUE PREVALENCE ZERO, at the same frozen thresholds as the headline. Every flag is a false alarm. Precision and recall are undefined here and deliberately absent; never pool this slice with a labelled one.**

| model                                | threshold   | n_paragraphs   | n_documents   | n_flagged   | flag_rate   | flag_rate_ci   |
|:-------------------------------------|:------------|:---------------|:--------------|:------------|:------------|:---------------|
| all-negative                         | 0.500       | 3576           | 36            | 0           | 0.000       | [0.000, 0.000] |
| all-positive                         | 0.500       | 3576           | 36            | 3576        | 1.000       | [1.000, 1.000] |
| embed+mlp [mixed]                    | 0.046       | 3576           | 36            | 2945        | 0.824       | [0.794, 0.848] |
| embed+mlp [real+edgar [exploratory]] | 0.148       | 3576           | 36            | 729         | 0.204       | [0.156, 0.246] |
| embed+mlp [real-only]                | 0.301       | 3576           | 36            | 2881        | 0.806       | [0.738, 0.862] |
| embed+mlp [synthetic-only]           | 0.000       | 3576           | 36            | 3530        | 0.987       | [0.982, 0.991] |
| keyword-rule                         | 0.000       | 3576           | 36            | 37          | 0.010       | [0.006, 0.016] |
| length-only                          | 39.000      | 3576           | 36            | 2435        | 0.681       | [0.647, 0.718] |
| tfidf+lr [mixed]                     | 0.241       | 3576           | 36            | 2744        | 0.767       | [0.734, 0.802] |
| tfidf+lr [real+edgar [exploratory]]  | 0.096       | 3576           | 36            | 149         | 0.042       | [0.026, 0.059] |
| tfidf+lr [real-only]                 | 0.338       | 3576           | 36            | 1458        | 0.408       | [0.354, 0.454] |
| tfidf+lr [synthetic-only]            | 0.170       | 3576           | 36            | 3425        | 0.958       | [0.945, 0.970] |
