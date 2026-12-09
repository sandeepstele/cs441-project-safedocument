# Synthetic generation summary - stage `bulk`

- units attempted: 410 (ok 410, failed 0)
- units needing a retry: 24 (mean attempts 1.071)
- paragraphs: 4053  positive rate 0.309
- companies: 40  groups: 40  templates: 404
- minimal pairs: 240 (19.1% of positives)
- duplicates dropped: 0
- cost: $1.3827

## Label counts by family

| family | label 0 | label 1 |
|---|---|---|
| A | 1382 | 621 |
| B | 1418 | 632 |

## Confidentiality-banner balance

| | banner | no banner |
|---|---|---|
| label 0 | 172 | 2628 |
| label 1 | 102 | 1151 |

P(label=1 | banner present) = 0.3723. A value far from 1.0 is the point: the word 'confidential' must not be a free giveaway.

## Category counts

- deal_terms: 187
- legal: 183
- personnel: 166
- product_ip: 210
- strategy_ma: 199
- unreleased_financials: 308

## Validation issues (every one logged to results/logs/generation_log.jsonl)

- length_out_of_range: 3
- pair_missing_release_marker: 2
- pair_spurious_release_marker: 6
- positive_count_accepted_off_target: 5
- positive_count_off: 11
- schema_invalid: 1
- ungrounded_citation: 5
- unknown_fact_id: 1
