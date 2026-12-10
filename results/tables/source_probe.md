**Source separability on 3,091 unfrozen paragraphs, raw and with organisations, products, people, emails and URLs masked. Masking is partial by design; see safedoc.text.entities.**

| probe                        | arm             | auc   | top_exhibit_features                                | top_ucsf_features                                                       | auc_drop_from_masking   |
|:-----------------------------|:----------------|:------|:----------------------------------------------------|:------------------------------------------------------------------------|:------------------------|
| source_probe_exhibit_vs_ucsf | raw text        | 0.963 | and, of, google, ravi, revenue, competition, in, ad | mckinsey, purdue, you, mckinsey company, pharma, tomorrow, opioid, will |                         |
| source_probe_exhibit_vs_ucsf | entities masked | 0.955 | and, of, ravi, revenue, in, competition, ad, 2022   | org company, you, tomorrow, opioid, pharma, will, team, meeting         | 0.009                   |
