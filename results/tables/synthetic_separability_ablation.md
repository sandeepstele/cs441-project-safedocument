**Progressive masking on the synthetic slice, with the trivial all-positive floor. Average precision stays at 1.000 throughout, so separability is in the generator's writing style rather than any surface cue.**

| model                              | n_paragraphs   | n_positive   | prevalence   | precision   | recall   | f2    | average_precision   |
|:-----------------------------------|:---------------|:-------------|:-------------|:------------|:---------|:------|:--------------------|
| all-positive (trivial floor)       | 434            | 138          | 0.318        | 0.318       | 1.000    | 0.700 | 0.318               |
| tfidf+lr, + every number masked    | 434            | 138          | 0.318        | 0.993       | 1.000    | 0.999 | 1.000               |
| tfidf+lr, + years and dates masked | 434            | 138          | 0.318        | 0.986       | 1.000    | 0.997 | 1.000               |
| tfidf+lr, raw text                 | 434            | 138          | 0.318        | 0.979       | 1.000    | 0.996 | 1.000               |
| tfidf+lr, release channels masked  | 434            | 138          | 0.318        | 0.993       | 1.000    | 0.999 | 1.000               |
