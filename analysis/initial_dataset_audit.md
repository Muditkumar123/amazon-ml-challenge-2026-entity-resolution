# Initial Dataset Audit

Generated from a full streaming pass over all seven provided TSV files.

## File schema and shape

| File | Rows | Columns | Dtypes |
| --- | ---: | --- | --- |
| train_source1 | 2,206,821 | entity_id, business_name, business_address, country | entity_id: string, business_name: string, business_address: string, country: string |
| train_ground_truth | 2,206,821 | source1_entity_id, matched_entity_ids | source1_entity_id: string, matched_entity_ids: string |
| train_source2 | 5,034,616 | entity_id, business_name, business_address, country | entity_id: string, business_name: string, business_address: string, country: string |
| train_source3 | 5,285,603 | entity_id, business_name, business_address, country | entity_id: string, business_name: string, business_address: string, country: string |
| test_source1 | 1,732,544 | entity_id, business_name, business_address, country | entity_id: string, business_name: string, business_address: string, country: string |
| test_source2 | 4,887,273 | entity_id, business_name, business_address, country | entity_id: string, business_name: string, business_address: string, country: string |
| test_source3 | 5,082,316 | entity_id, business_name, business_address, country | entity_id: string, business_name: string, business_address: string, country: string |

## Missing values

- **train_source1:** entity_id=0 (0.0000%), business_name=0 (0.0000%), business_address=0 (0.0000%), country=0 (0.0000%)
- **train_ground_truth:** source1_entity_id=0 (0.0000%), matched_entity_ids=123,247 (5.5848%)
- **train_source2:** entity_id=0 (0.0000%), business_name=0 (0.0000%), business_address=168,967 (3.3561%), country=0 (0.0000%)
- **train_source3:** entity_id=0 (0.0000%), business_name=0 (0.0000%), business_address=175,916 (3.3282%), country=0 (0.0000%)
- **test_source1:** entity_id=0 (0.0000%), business_name=0 (0.0000%), business_address=0 (0.0000%), country=0 (0.0000%)
- **test_source2:** entity_id=0 (0.0000%), business_name=0 (0.0000%), business_address=129,408 (2.6479%), country=0 (0.0000%)
- **test_source3:** entity_id=0 (0.0000%), business_name=0 (0.0000%), business_address=136,098 (2.6779%), country=0 (0.0000%)

## Country distributions

- **train_source1:** India=883,188, US=1,323,633
- **train_source2:** India=2,017,799, US=3,016,817
- **train_source3:** India=2,115,547, US=3,170,056
- **test_source1:** France=259,452, India=809,986, US=663,106
- **test_source2:** France=703,378, India=2,312,565, US=1,871,330
- **test_source3:** France=731,615, India=2,405,000, US=1,945,701

## Ground truth

- Rows: 2,206,821; unique S1 IDs: 2,206,821.
- Singletons: 123,247 (5.5848%).
- Total true pairs: 7,638,365; mean per S1: 3.461253.
- Median / p90 / p95 / max: 3 / 6 / 6 / 11.
- True match-count distribution: {'0': 123247, '1': 119157, '2': 375212, '3': 530841, '4': 484115, '5': 321957, '6': 164868, '7': 63968, '8': 18680, '9': 4205, '10': 534, '11': 37}.
- S1 source patterns: {'both': 1776047, 'none': 123247, 's2_only': 143029, 's3_only': 164498}.
- True pairs by source: {'S2': 3693619, 'S3': 3944746}.
- Integrity checks: duplicate GT S1 rows=0; missing S1 rows=0; unknown GT S1 IDs=0; repeated target IDs within rows=0; targets linked to multiple S1=0; unresolved true-pair targets=0.

## Exact normalized equality on true pairs

Normalization: Unicode NFKC, casefold, replace every non-alphanumeric character with a space, and collapse whitespace; empty-empty is not an exact match.

| Field | Source | Exact / both present | Rate | Exact / all true pairs | Rate |
| --- | --- | ---: | ---: | ---: | ---: |
| business_name | all | 1,668,793 / 7,638,365 | 0.218475 | 1,668,793 / 7,638,365 | 0.218475 |
| business_name | S2 | 792,009 / 3,693,619 | 0.214426 | 792,009 / 3,693,619 | 0.214426 |
| business_name | S3 | 876,784 / 3,944,746 | 0.222266 | 876,784 / 3,944,746 | 0.222266 |
| business_address | all | 631,369 / 7,301,347 | 0.086473 | 631,369 / 7,638,365 | 0.082658 |
| business_address | S2 | 460,928 / 3,528,435 | 0.130632 | 460,928 / 3,693,619 | 0.124790 |
| business_address | S3 | 170,441 / 3,772,912 | 0.045175 | 170,441 / 3,944,746 | 0.043207 |

Runtime: 389.30 seconds.
