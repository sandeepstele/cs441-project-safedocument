# Generator-judge agreement on the synthetic corpus

Every paragraph was relabelled **blind** (text only: no fact sheet, no release
status, no generator label, no category, no document context) by the model family
that did **not** write it. Judge temperature: 0.0 where the provider accepts the parameter; the Anthropic
Messages API version in use removed `temperature`, so family A judges at default
sampling with reasoning effort `low`. That asymmetry is a limitation, not a choice.

- paragraphs judged: 4487  (unjudged, provider or parse failures: 0)
- **disagreement rate: 4.2%**  (raw agreement 95.9%)
- Cohen's kappa: 0.9062
- positive-specific agreement: 0.9369
- generator positive rate 0.310 vs judge 0.347
- judge marked uncertain: 0.9%
- judging cost: $0.3360

## Confusion (generator x judge)

| | judge 0 | judge 1 |
|---|---|---|
| generator 0 | 2919 | 177 |
| generator 1 | 9 | 1382 |

## Per category (generator positives only)

| category | n | disagreement | kappa | judge matched category |
|---|---|---|---|---|
| deal_terms | 206 | 0.0% | nan | 206 |
| legal | 206 | 0.5% | 0.0 | 205 |
| personnel | 181 | 0.0% | nan | 181 |
| product_ip | 234 | 3.0% | 0.0 | 227 |
| strategy_ma | 232 | 0.4% | 0.0 | 180 |
| unreleased_financials | 332 | 0.0% | nan | 332 |

## Per generator family

| generator | judged by | n | disagreement | kappa |
|---|---|---|---|---|
| A | B | 2003 | 1.5% | 0.9654 |
| B | A | 2484 | 6.3% | 0.8602 |

## Per slice

| slice | n | disagreement | kappa |
|---|---|---|---|
| test_synthetic | 434 | 6.5% | 0.8584 |
| train | 4053 | 3.9% | 0.9115 |

## Per unit kind

| unit | n | disagreement | kappa |
|---|---|---|---|
| document | 3967 | 4.0% | 0.9058 |
| minimal_pair_batch | 520 | 5.4% | 0.8923 |

Every disagreement is written to `data/interim/synthetic_disagreements.jsonl` with an empty
`adjudicated_label` field for a human reviewer. None are dropped: deleting the hard
examples would raise the corpus's apparent label quality by removing exactly the
paragraphs that test the construct.
