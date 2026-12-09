**Progressive masking on the synthetic slice. Average precision stays at 1.000 throughout, so the separability is in the generator's writing style rather than any surface cue.**

| model                       | n_paragraphs   | prevalence   | precision   | recall   | f2    | average_precision   |
|:----------------------------|:---------------|:-------------|:------------|:---------|:------|:--------------------|
| 1. raw text                 | 434            | 0.318        | 0.979       | 1.000    | 0.996 | 1.000               |
| 2. release channels masked  | 434            | 0.318        | 0.993       | 1.000    | 0.999 | 1.000               |
| 3. + years and dates masked | 434            | 0.318        | 0.986       | 1.000    | 0.997 | 1.000               |
| 4. + every number masked    | 434            | 0.318        | 0.993       | 1.000    | 0.999 | 1.000               |
