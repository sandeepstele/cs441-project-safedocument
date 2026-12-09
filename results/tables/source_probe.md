**Source separability on 4,191 unfrozen paragraphs, raw and with organisations, products, people, emails and URLs masked. Masking is partial by design; see safedoc.text.entities.**

| probe                        | arm             | auc   | top_exhibit_features                                | top_ucsf_features                                                        | auc_drop_from_masking   |
|:-----------------------------|:----------------|:------|:----------------------------------------------------|:-------------------------------------------------------------------------|:------------------------|
| source_probe_exhibit_vs_ucsf | raw text        | 0.969 | and, google, of, google com, ad, revenue, adx, ravi | mckinsey, purdue, pharma, you, tomorrow, mckinsey company, opioid, arnie |                         |
| source_probe_exhibit_vs_ucsf | entities masked | 0.960 | and, of, ad, revenue, ravi, search, in, competition | org company, you, opioid, tomorrow, pharma, arnie, rob, meeting          | 0.009                   |
