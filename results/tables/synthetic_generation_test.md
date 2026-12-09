# Synthetic generation summary - stage `test`

- units attempted: 45 (ok 45, failed 0)
- units needing a retry: 2 (mean attempts 1.067)
- paragraphs: 434  positive rate 0.318
- companies: 10  groups: 10  templates: 45
- minimal pairs: 20 (14.5% of positives)
- duplicates dropped: 0
- cost: $0.1876

## Label counts by family

| family | label 0 | label 1 |
|---|---|---|
| B | 296 | 138 |

## Confidentiality-banner balance

| | banner | no banner |
|---|---|---|
| label 0 | 13 | 283 |
| label 1 | 20 | 118 |

P(label=1 | banner present) = 0.6061. A value far from 1.0 is the point: the word 'confidential' must not be a free giveaway.

## Category counts

- deal_terms: 19
- legal: 23
- personnel: 15
- product_ip: 24
- strategy_ma: 33
- unreleased_financials: 24

## Validation issues (every one logged to results/logs/generation_log.jsonl)

- pair_wrong_fact: 1
- positive_count_accepted_off_target: 1
- positive_count_off: 2
