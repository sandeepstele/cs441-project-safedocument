# Synthetic generation summary - stage `pilot`

- units attempted: 22 (ok 22, failed 0)
- units needing a retry: 1 (mean attempts 1.091)
- paragraphs: 215  positive rate 0.251
- companies: 22  groups: 22  templates: 22
- minimal pairs: 6 (11.1% of positives)
- duplicates dropped: 0
- cost: $0.0762

## Label counts by family

| family | label 0 | label 1 |
|---|---|---|
| A | 73 | 28 |
| B | 88 | 26 |

## Confidentiality-banner balance

| | banner | no banner |
|---|---|---|
| label 0 | 7 | 154 |
| label 1 | 3 | 51 |

P(label=1 | banner present) = 0.3. A value far from 1.0 is the point: the word 'confidential' must not be a free giveaway.

## Category counts

- deal_terms: 11
- legal: 10
- personnel: 7
- product_ip: 6
- strategy_ma: 10
- unreleased_financials: 10

## Validation issues (every one logged to results/logs/generation_log.jsonl)

- positive_count_accepted_off_target: 1
- positive_count_off: 2
