# Synthetic generation summary - stage `pilot`

- units attempted: 22 (ok 21, failed 1)
- units needing a retry: 4 (mean attempts 1.273)
- paragraphs: 200  positive rate 0.250
- companies: 19  groups: 19  templates: 21
- minimal pairs: 5 (10.0% of positives)
- duplicates dropped: 0
- cost: $0.0767

## Label counts by family

| family | label 0 | label 1 |
|---|---|---|
| A | 82 | 12 |
| B | 68 | 38 |

## Confidentiality-banner balance

| | banner | no banner |
|---|---|---|
| label 0 | 8 | 142 |
| label 1 | 5 | 45 |

P(label=1 | banner present) = 0.3846. A value far from 1.0 is the point: the word 'confidential' must not be a free giveaway.

## Category counts

- deal_terms: 7
- legal: 10
- personnel: 9
- product_ip: 5
- strategy_ma: 8
- unreleased_financials: 11

## Validation issues (every one logged to results/logs/generation_log.jsonl)

- pair_missing_release_marker: 3
- positive_count_off: 2
- provider_error: 3
