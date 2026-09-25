# Independent EXP-003 Validation Audit

Date: 2026-09-26  
Role: Audit (independent validation/audit)  
Machine: 2 x A100 40 GB, 64 physical/128 logical CPU cores, 251 GiB RAM

## Migration audit

- Operational project state survived: source, tests, notebook, all seven TSVs,
  normalized caches, split manifest, pair caches, EXP-002/003 models and reports,
  and test outputs are present and readable.
- `Decision.md` contained all append-only entries through DEC-013 and ADVICE-002
  before this audit. The repository has no `.git` directory, so Git commit/file
  history did not migrate and cannot be audited here.
- The notebook is valid nbformat 4.5 with 39 cells (21 code, 18 markdown). Its saved
  execution counts are cleared, although the decision log records a prior successful
  top-to-bottom run.
- Dataset line counts including headers are unchanged: train ground truth 2,206,822;
  train S1 2,206,822; train S2 5,034,617; train S3 5,285,604; test S1 1,732,545;
  test S2 4,887,274; test S3 5,082,317.
- All 26 unit tests pass in the migrated pinned environment. The organizer validator
  also passes with `--check-ids` enabled over 1,732,544 test S1 rows and 9,969,589
  valid test target IDs.
- Active code derives paths from `src/config.py` and resolves to this repository.
  Historical JSON metadata still records the old `C:/Users/<user>/...` paths in five
  provenance/cache files, but runtime code does not consume them as paths.

Migration verdict: operationally usable with two caveats: Git history is absent and
historical metadata contains stale, non-operative absolute paths.

## Independent metric check

The audit rebuilt every validation label from raw `train_ground_truth.tsv`; it did
not import either project metric implementation.

| Metric | Independent | Pipeline | Difference |
| --- | ---: | ---: | ---: |
| Macro F0.5 | 0.954851540319303 | 0.954851540319303 | 0 |
| Blocking recall | 0.957773790229220 | 0.957773790229220 | 0 |
| Pair precision | 0.985871064014658 | 0.985871064014658 | 0 |
| Pair recall | 0.906338272748321 | 0.906338272748321 | 0 |
| Macro precision | 0.976465658730159 | 0.976465658730159 | 0 |
| Macro recall | 0.908933801587302 | 0.908933801587302 | 0 |
| Singleton accuracy | 0.936887921653972 | 0.936887921653972 | 0 |

Counts: 172,760 true pairs; 165,465 retrieved true pairs; 158,823 predicted pairs;
156,579 true positives; 2,244 false positives; 16,181 false negatives. There were
zero saved-label disagreements and zero duplicate candidate pairs.

## Validation and leakage audit

| Stage | Classification | Evidence |
| --- | --- | --- |
| S1 split | SAFE | Full 2,206,821-S1 manifest is stratified and entity-disjoint. |
| Sampling before split | SAFE | It does not occur; 100k/50k dev samples are drawn after the full 80/20 split. |
| Candidate generation | SAFE | Retrieval is deterministic and label-free for a fixed configuration. |
| Blocking configuration selection | LEAKAGE | Config A was selected using the same 50,000 val-dev S1 labels later used for the headline metric; 133 frontier configurations were examined. |
| TF-IDF fitting | SAFE | IDF uses only the complete per-country/source target corpus, without labels, with the same transductive procedure at inference. |
| Pair-feature generation | SAFE | Labels are attached after retrieval/features; IDs and country values are excluded as model features. |
| Context features | SAFE | Computed only within each S1/source candidate neighborhood, without labels, identically at inference. |
| Model training | SAFE | Uses only 100,000 fit-dev S1s; 89,990 train the booster and 10,010 are an entity-disjoint early-stopping subset. |
| Threshold tuning | LEAKAGE for headline score | Threshold 0.72 is selected and scored on all 50,000 val-dev S1s. The threshold-cross-fitted score is 0.954505701576, but blocking was still selected on all 50,000. |
| Final metric reporting | LEAKAGE | Numerically correct, but 0.954851540319 is not an untouched final estimate. |

Exact S1 accounting: total 2,206,821; full fit fold 1,765,458; full validation fold
441,363; fit-dev 100,000; threshold tuning 50,000; final scored 50,000; unused
2,056,821. The same 50,000 S1s are used for threshold tuning and final reporting.

Calling this experiment "80/20" is misleading without qualification. The manifest
is 80/20, but EXP-003 uses only 150,000 S1s (6.7971% of training): 100,000 for model
development and 50,000 for tuning/reporting, an effective 2:1 sampled design.

## Blocking generalization

Measured independently on the 100,000 fit-dev S1s, which were outside the 50,000-S1
blocking-selection study (although they were used for classifier fitting):

| Measure | Value |
| --- | ---: |
| Global blocking recall | 0.957620120120120 |
| India blocking recall | 0.926248569104169 |
| US blocking recall | 0.978628007771634 |
| S2 blocking recall | 0.957392405668268 |
| S3 blocking recall | 0.957833143317014 |
| Mean candidates/S1 | 26.85907 |
| Median candidates/S1 | 27 |
| P95 candidates/S1 | 34 |

This close replication reduces concern that Config A's recall was overfit to the
selection sample, but it does not make the final model metric independent.

## Uniqueness invariant

Complete ground truth contains 7,638,365 match edges and 7,638,365 unique S2/S3
target IDs. Zero targets link to multiple S1s; maximum S1 owners per target is 1.
There are no duplicate targets within a ground-truth row.

Independent test-output screening found 37,654 distinct colliding target IDs,
46,809 assignments in excess of one owner, 84,463 assignments involving a collision,
and 57,444 affected S1s. Maximum predicted owners for one target is 26. Thus at least
46,809 predicted pairs (0.852563%) must be false under the measured train invariant.
The earlier decision-log phrase "46,809 distinct IDs" conflates distinct colliding
targets (37,654) with excess assignments (46,809).

## Error analysis

Group A contains 8,886 true pairs retrieved but scored below 0.72. Group B contains
7,295 true pairs never retrieved. Counts by country/source are:

| Group | India S2 | India S3 | US S2 | US S3 | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| A: below threshold | 1,942 | 2,054 | 2,418 | 2,472 | 8,886 |
| B: not retrieved | 2,478 | 2,592 | 1,064 | 1,161 | 7,295 |

Conservative textual signals below are non-exclusive; uncertain pairs remain in
`other/unclear`. No transliteration label is assigned without a transliteration
comparison; Indic/Latin mismatch is the evidence-backed proxy.

| Signal | A all | A India | B all | B India |
| --- | ---: | ---: | ---: | ---: |
| Indic-script vs Latin-script name | 1,317 | 1,317 | 2,858 | 2,858 |
| Business-name abbreviation | 102 | 72 | 104 | 88 |
| Same-script typo/noise | 5,047 | 1,760 | 3,193 | 1,553 |
| Severe name corruption | 1,688 | 615 | 780 | 370 |
| Partial address | 578 | 498 | 2,160 | 2,146 |
| Address reordering | 624 | 437 | 954 | 925 |
| Numeric-token disagreement | 1,974 | 584 | 434 | 312 |
| One address missing | 2,397 | 713 | 2,669 | 1,016 |
| Other/unclear | 262 | 100 | 91 | 52 |

For Group A, 5,635/8,886 scores are below 0.50 and only 1,234 lie in 0.65-0.72.
Only 945 have a false candidate scoring higher, and only 224 have a false candidate
above threshold. The main classifier-FN pattern is therefore genuinely weak model
confidence on noisy true pairs, not merely threshold placement or ambiguous neighbors.

Group B is concentrated in India: 5,070/7,295 misses. Indic/Latin names occur in
2,858 and partial addresses in 2,146 India misses. US blocking misses are dominated
by a missing target address (1,653/2,225), exposing the lack of a searched name-only
fallback in Config A.

Counterfactual macro F0.5 values isolate the validation error budget:

| Counterfactual | Macro F0.5 | Gain |
| --- | ---: | ---: |
| Current | 0.954851540319 | 0 |
| Remove all current false positives | 0.966917244649 | +0.012065704330 |
| Recover all retrieved true pairs | 0.972596601622 | +0.017745061303 |
| Recover all unretrieved true pairs | 0.971831959595 | +0.016980419275 |
| Perfect classifier within current candidates | 0.984574623460 | +0.029723083141 |

## Server-scale recommendation

Optimize **A: more S1 training data first**, with a locked untouched audit set. The
classifier-side ceiling gap is larger than the blocking gap, the booster reached its
2,000-round cap, and 93.2029% of train S1s were unused. Run a one-variable scale ladder
(100k -> 500k -> 1M fit S1s) with Config A/features/model parameters fixed, tune on the
existing val-dev set, and score the frozen winner once on a predeclared subset of the
391,363 currently unused validation-fold S1s.

Priority after that is **C**, specifically an India cross-script/transliteration
channel plus a capped exact/name-only fallback for records with weak or missing
addresses. **B** remains mandatory to validate globally because the test collision
lower bound is structural and precision-relevant; it should not be deployed without
cross-fitted ownership scoring because choosing the wrong owner can reduce recall.
There is not yet evidence to prioritize LightGBM capacity alone or embeddings/neural
models, and the GPUs do not change that error-budget conclusion.

Machine-readable evidence and conservative examples are in
`analysis/independent_exp003_audit.json`; the reproducible audit is
`analysis/independent_exp003_audit.py`.
