# Amazon ML Challenge — Decision Log

## Project Principles

- Optimize and validate the competition's entity-level macro F0.5, not pair accuracy.
  False merges are expensive, and a correct empty prediction for a true singleton
  scores 1.0.
- Split validation primarily by Source-1 entity. Never randomly split candidate-pair
  rows belonging to the same S1 entity.
- Treat country as an open-set string. France is absent from training, so no method
  may hard-code only US and India.
- Candidate generation sets the recall ceiling and must be evaluated separately from
  the matching classifier. The final `candidate_pairs.tsv` must be the exact set the
  inference model scores.
- Use only the supplied data. External business lookup, geocoding, identity databases,
  and external data augmentation are prohibited.
- Run controlled experiments with one material change per experiment, record negative
  results, and never report unmeasured metrics.
- Preserve this file as append-only shared reasoning memory.

## Current Best Pipeline

No scored pipeline exists yet. The current reproducible foundation is:

1. Full streaming dataset audit in `analysis/initial_dataset_audit.py`.
2. Interactive EDA and experiment driver in
   `notebooks/01_eda_and_baseline.ipynb`.
3. Competition-aligned metric implementation in `validation/metrics.py`.
4. Proposed EXP-001 candidate union: conservative normalized exact blocks plus
   top-k character 3–5 gram TF-IDF retrieval on name and address. This proposal has
   not been executed or scored.

**Update 2026-09-25 (pipeline):** first scored pipeline is EXP-002 (val-dev macro F0.5
0.9553). Production code lives in `src/` (see `src/README.md`); model artefacts in
`models/EXP-002/`. Pipeline: norm-v1 → seeded S1 split manifest → per-(country,
source) hashed TF-IDF retrieval (config A, DEC-009) → feat-v1 pair features →
LightGBM → global threshold 0.69 → submission writer + organizer validator.

**Update 2026-09-25 (pipeline):** EXP-003 (identical config, sharded retrieval,
deterministic ties; val-dev macro F0.5 0.9549, threshold 0.72) is the model used
for the first test submission (`models/EXP-003/`), because its candidate signature
matches the current blocking code.

**Update 2026-09-25 (pipeline):** first test submission generated with EXP-003:
`output/matching_results.tsv` and `output/candidate_pairs.tsv`, 1,732,544 rows
each. Organizer validator: PASS (107,286 empty predictions; 10 S1s with no
candidates; no matches outside candidates). All 5,490,387 matched IDs exist in test
S2/S3. Test candidates/S1: France 25.4, India 27.0, US 25.4. Predicted matches/S1:
France 3.28, India 3.05, US 3.27. Empty-prediction rate: France 5.6%, India 6.7%,
US 5.8%. Inference runtime 4,526 s (see `output/inference_report.json`). No
leaderboard score is known to the pipeline.

**Update 2026-09-26 (pipeline):** project migrated to a Linux server (DEC-015). This
server copy of `Decision.md` is the canonical log from now on. EXP-003 was
reproduced on the server (EXP-003-SERVER-CHECK): every validation metric is identical,
and the normalized data, split manifest and all candidate pairs/features are
bitwise identical. EXP-003-SERVER-CHECK is the same-machine reference for later
experiments. The submission (EXP-003, `output/`) is unchanged. The repository is
now under git (baseline commit `d4f87ca` = migrated EXP-003 state).

**Update 2026-09-26 (pipeline, hybrid ensemble):** the best pipeline at ablation scale (250k FIT S1)
is ret-v2 retrieval → feat-v2 (52 classical + 15 retrieval + 14 target-competition) + bge-m3 cosines →
Stage-1 LightGBM + XGBoost (3-fold OOF) → Stage-2 LightGBM (collective features) → threshold 0.68.
LEGACY_DEV_V1 0.97687, +0.0153 vs EXP-005F. It is not yet trained at full FIT scale, not run on test, and
not evaluated on AUDIT_V2 (closed). EXP-005F remains the verified reference and submission (`output/EXP-005F/`).

## Experiment Leaderboard

| ID | Date | Agent | Change | Validation Setup | Blocking Recall | Precision | Recall | Macro F0.5 | Runtime | Verdict |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| EXP-001 | 2026-09-25 | Audit | Proposed exact-normalized + char 3–5 gram TF-IDF candidate union | Planned entity-level S1 split; not run | — | — | — | — | — | Proposed, not executed |
| EXP-001 (executed) | 2026-09-25 | Pipeline | Retrieval-only study of the audit's A→D sequence plus word/combined channels, per-source k ∈ {5,10,20,30} grid (`src/blocking_study.py`) | val-dev 50,000 S1 (seed 2026) vs full per-country S2/S3 corpus | Audit D@k=10: 0.9392 @ 44.2 cands/S1; D@30: 0.9601 @ 120.9; frontier config A: 0.9578 @ 26.8 | — | — | — | ≈27 min (retrieval of 5 channels + exact) | Config A adopted (DEC-009); char-gram address channel not run (cost, DEC-009) |
| EXP-002 | 2026-09-25 | Pipeline | First end-to-end baseline: norm-v1, config-A blocking, feat-v1 (52 features), LightGBM, global threshold | fit-dev 100,000 S1 train / val-dev 50,000 S1 score, seed 2026; threshold tuned on val-dev, cross-fitted check | 0.9578 (26.9 cands/S1; oracle macro F0.5 0.9846) | pair 0.9848 / macro 0.9758 | pair 0.9101 / macro 0.9123 | **0.9553** @ t=0.69 (cross-fitted 0.9553; @0.5: 0.9515); singleton acc 0.9333; India 0.9345 / US 0.9691 | candidates+features 1,506 s; train+score 415 s | Baseline accepted; model hit 2,000-round cap |
| EXP-003 | 2026-09-25 | Pipeline | Engineering only: cache-sharded exact top-k search (131,072 docs/shard) + deterministic (score desc, doc asc) tie order; blocking/feature/model config unchanged | same as EXP-002 | 0.9578 (26.8 cands/S1; oracle 0.9846) | pair 0.9859 / macro 0.9765 | pair 0.9063 / macro 0.9089 | 0.9549 @ t=0.72 (cross-fitted 0.9545; @0.5: 0.9517); singleton acc 0.9369; India 0.9340 / US 0.9687 | candidates+features 503 s (vs 1,506 s); train+score 496 s | Accepted for speed. −0.0005 vs EXP-002 comes from ≈0.3% of candidate pairs changing with tie order plus retraining; within run-to-run noise, not claimed as better or worse. Model used for first test submission |
| EXP-003-SERVER-CHECK | 2026-09-26 | Pipeline | Reproducibility only: EXP-003 config on the Linux server (AMD EPYC 7452, Python 3.10.20, identical pinned packages). (a) Model retrained + rescored on the laptop pair cache, LightGBM 8 threads as on the laptop; (b) full chain (norm-v1 → split → candidates/features) rebuilt from raw TSVs into scratch and compared with the laptop caches | same as EXP-003 | 0.9578 (26.84 cands/S1; identical 1,342,144 val pairs; oracle 0.9846) | pair 0.9859 / macro 0.9765 | pair 0.9063 / macro 0.9089 | 0.9549 @ t=0.72 (cross-fitted 0.9545; @0.5: 0.9517); singleton acc 0.9369; India 0.9340 / US 0.9687 — identical to EXP-003 in every reported digit | normalize 167 s (16 proc); candidates+features 226 s (16 threads) vs 503 s laptop; train 152 s vs 424 s, train+score 166 s vs 496 s (8 threads both) | Reproduced. Normalized data (24.2M records), split manifest, and all 4,028,051 candidate pairs × 57 columns bitwise identical. LightGBM scores differ only in float rounding across machines (max abs diff 1.1e-3, 99.93% of rows < 1e-6, 0 decisions change at t=0.72); a second server run is bitwise identical. Server reference for later comparisons |
| EXP-004A | 2026-09-26 | Pipeline | Post-processing screen only: unique-target exclusivity (each S2/S3 target kept only for its highest-scoring predicted S1; no ties occurred) on EXP-003 val-dev predictions at t=0.72; no retraining (`src/conflict_study.py`) | val-dev 50,000 S1; only val-dev S1s compete for targets (≈2.3% of train S1 density); paired bootstrap over S1, 10,000 reps | unchanged | pair 0.98587 → 0.98601 / macro 0.97647 → 0.97659 | pair 0.90634 → 0.90631 / macro 0.90893 → 0.90891 | 0.954852 → 0.954937 (Δ +0.000085, 95% CI [+0.000043, +0.000134]); singleton acc 0.93689 → 0.93689; India Δ +0.000100 [+0.000024, +0.000191]; US Δ +0.000076 [+0.000028, +0.000134] | 25 s | Positive but tiny, because conflicts are rare at val-dev density: 27 conflicting targets (S2 11, S3 16), 27 pairs removed (22 false, 5 true), 23 S1 affected (0.046%; 19 better, 4 worse). Test predictions show ≈50× the conflict rate. Not adopted for test; needs realistic-density validation (ADVICE-002/003) |
| EXP-005R | 2026-09-26 | Pipeline | Control: EXP-003 settings (100k = historical fit-dev S1s, 2,000-round cap) through the all-S1 cache path at 32 threads; measures plumbing noise (row order under bagging + thread rounding) | fit: nested FIT_POOL sample (manifest v2), 10% entity-hash early stopping inside it; eval: LEGACY_DEV_V1 50,000 S1 (threshold tuned there; model-selection bias applies); all-S1 cache 0e2d73f71daa; LightGBM DEC-011 params, 32 threads | 0.9578 (unchanged candidates) | pair 0.9841 / macro 0.9753 | pair 0.9108 / macro 0.9129 | 0.95508 @ t=0.68 (cross-fitted 0.95491); singleton 0.9325; India 0.9343 / US 0.9688; best iter 1,995 (cap hit) | train 128 s; peak RAM 4.9 GB | Plumbing noise ≈ +0.0002 vs EXP-003 (0.95485); not a model change |
| EXP-005A | 2026-09-26 | Pipeline | Ladder 100k S1 (= fit-dev), round cap 6,000 | fit: nested FIT_POOL sample (manifest v2), 10% entity-hash early stopping inside it; eval: LEGACY_DEV_V1 50,000 S1 (threshold tuned there; model-selection bias applies); all-S1 cache 0e2d73f71daa; LightGBM DEC-011 params, 32 threads | 0.9578 | pair 0.9836 / macro 0.9751 | pair 0.9128 / macro 0.9145 | **0.95540** @ t=0.68 (cross-fitted 0.95527); singleton 0.9307; India 0.9350 / US 0.9689; best iter 2,998 (early-stopped) | train 194 s; peak RAM 5.2 GB | Ladder base. Raising the cap alone: +0.0003 vs EXP-005R |
| EXP-005B | 2026-09-26 | Pipeline | Ladder 250k S1 (⊃ 100k) | fit: nested FIT_POOL sample (manifest v2), 10% entity-hash early stopping inside it; eval: LEGACY_DEV_V1 50,000 S1 (threshold tuned there; model-selection bias applies); all-S1 cache 0e2d73f71daa; LightGBM DEC-011 params, 32 threads | 0.9578 | pair 0.9869 / macro 0.9781 | pair 0.9134 / macro 0.9154 | **0.95812** @ t=0.71 (cross-fitted 0.95807); singleton 0.9402; India 0.9387 / US 0.9710; best iter 5,085 | train 634 s; peak RAM 7.9 GB | Δ vs 005A +0.00273 [95% CI +0.00221, +0.00323]; India +0.00376 / US +0.00205 |
| EXP-005C | 2026-09-26 | Pipeline | Ladder 500k S1 (⊃ 250k) | fit: nested FIT_POOL sample (manifest v2), 10% entity-hash early stopping inside it; eval: LEGACY_DEV_V1 50,000 S1 (threshold tuned there; model-selection bias applies); all-S1 cache 0e2d73f71daa; LightGBM DEC-011 params, 32 threads | 0.9578 | pair 0.9871 / macro 0.9785 | pair 0.9162 / macro 0.9182 | **0.95927** @ t=0.70 (cross-fitted 0.95907); singleton 0.9438; India 0.9401 / US 0.9720; best iter 6,000 (**cap hit**) | train 1,322 s; peak RAM 13.7 GB | Δ vs 005A +0.00387 [+0.00333, +0.00439]; India +0.00506 / US +0.00308. Cap binds, so the effect of scale is understated |
| EXP-005D | 2026-09-26 | Pipeline | Ladder 1M S1 (⊃ 500k) | fit: nested FIT_POOL sample (manifest v2), 10% entity-hash early stopping inside it; eval: LEGACY_DEV_V1 50,000 S1 (threshold tuned there; model-selection bias applies); all-S1 cache 0e2d73f71daa; LightGBM DEC-011 params, 32 threads | 0.9578 | pair 0.9878 / macro 0.9791 | pair 0.9176 / macro 0.9196 | **0.96024** @ t=0.70 (cross-fitted 0.96003); singleton 0.9456; India 0.9411 / US 0.9729; best iter 5,994 (**cap hit**) | train 2,805 s; peak RAM 24.3 GB | Δ vs 005A +0.00484 [+0.00427, +0.00539]; India +0.00608 / US +0.00403. Δ vs 005C +0.00097 [+0.00056, +0.00138], which meets the pre-declared EXP-005E rule |
| EXP-005E | 2026-09-26 | Pipeline | Ladder full FIT_POOL 1,765,458 S1 (⊃ 1M); run because EXP-005D − 005C met the pre-declared rule | fit: full FIT_POOL (manifest v2), 10% entity-hash early stopping inside it; eval: LEGACY_DEV_V1 (threshold tuned there); all-S1 cache 0e2d73f71daa; LightGBM DEC-011 params, 32 threads | 0.9578 | pair 0.9866 / macro 0.9784 | pair 0.9220 / macro 0.9235 | **0.96081** @ t=0.66 (cross-fitted 0.96051); singleton 0.9394; India 0.9424 / US 0.9730; best iter 6,000 (**cap hit**) | train 4,857 s (EXP-006 GPU runs using 8 CPU threads each overlapped ≈25 min); peak RAM 40.1 GB | Δ vs 005A +0.00541 [+0.00483, +0.00598]; India +0.00745 / US +0.00406; Δ vs 005D +0.00057 [+0.00019, +0.00095]. Best rung. The lower tuned threshold trades singleton accuracy for recall |
| EXP-005F | 2026-09-26 | Pipeline | Capacity-only: EXP-005E with round cap 6,000 → 10,000 (nothing else changed; logging-only iteration recorder) | full FIT_POOL (same 1,588,551 fit + 176,907 early-stopping S1 as 005E); LEGACY_DEV_V1 threshold tuning; all-S1 cache 0e2d73f71daa; 32 threads | 0.9578 | pair 0.9888 / macro 0.9803 | pair 0.9186 / macro 0.9208 | **0.96153** @ t=0.71 (cross-fitted 0.96139); singleton 0.9503; India 0.9433 / US 0.9736; best iter 10,000, stop reason **round_cap** (early-stopping logloss 0.01476 vs 0.01523 for 005E) | train 8,008 s (≈22 min overlapped EXP-005E test inference); peak RAM 40.3 GB | Δ vs 005E **+0.00072** [95% CI +0.00037, +0.00106]; India +0.00090 / US +0.00061; 445 S1 better, 674 worse. The gain comes through precision (pair P +0.0022, singleton +0.011) at a higher tuned threshold; pair recall −0.0034. DEC-023 outcome **C** |
| EXP-005G | 2026-09-26 | Pipeline | Capacity-only: EXP-005F with round cap 10,000 → 20,000 (same lr 0.05 and all else) | full FIT_POOL (same entities as 005E/F); LEGACY_DEV_V1 only (AUDIT_V2 closed, DEC-026); 32 threads | 0.9578 | pair 0.9897 / macro 0.9811 | pair 0.9175 / macro 0.9200 | 0.96193 @ t=0.73 (cross-fitted 0.96173); singleton 0.9547; India 0.9436 / US 0.9741; best iter **13,444**, stop reason **early_stopping** (logloss 0.01456 vs 0.01476) | train 11,564 s (contended by Track C embedding/feature jobs); peak RAM 40.3 GB | Δ vs 005F **+0.00040** [95% CI +0.00017, +0.00064]; India +0.00028 / US +0.00047; 258 S1s better, 311 worse. Capacity saturates (early stopping before the cap); gain very small, so capacity experimentation stops (DEC-026 rule) |
| EXP-006A | 2026-09-26 | Pipeline | Shootout LightGBM reference = EXP-005D (reused, not retrained) | as EXP-005D | 0.9578 | pair 0.9878 / macro 0.9791 | pair 0.9176 / macro 0.9196 | 0.96024 @ t=0.70 | train 2,805 s (CPU 32 threads); LEGACY_DEV inference 72 s at 8 threads, measured while EXP-005E was training | Reference |
| EXP-006B | 2026-09-26 | Pipeline | XGBoost 3.2 baseline (GPU hist, lossguide max_leaves 63, eta 0.05, subsample/colsample 0.8, λ 1, cap 6,000, ES 50) | same 1M nested FIT sample, early-stopping entities and all-S1 candidates as EXP-005D; LEGACY_DEV_V1 threshold tuning; env ber310-shootout; ran concurrently with EXP-005E (8 CPU threads each) | 0.9578 | pair 0.9882 / macro 0.9794 | pair 0.9162 / macro 0.9184 | 0.96006 @ t=0.71; singleton 0.9481; India 0.9413 / US 0.9725; best iter 5,993 (cap) | train 471 s (1 × A100); inference 1.4 s; peak RAM 19.5 GB | Δ vs LightGBM −0.00018 [95% CI −0.00056, +0.00019], so tied. Scores correlate 0.9994; LightGBM-only-correct 893 vs XGBoost-only-correct 713 pairs. Not complementary; 6× faster to train |
| EXP-006C | 2026-09-26 | Pipeline | CatBoost 1.2.10 baseline (GPU, depth 8, lr 0.05, l2 3, 254 borders, cap 6,000, od_wait 50) | same 1M nested FIT sample, early-stopping entities and all-S1 candidates as EXP-005D; LEGACY_DEV_V1 threshold tuning; env ber310-shootout; ran concurrently with EXP-005E (8 CPU threads each) | 0.9578 | pair 0.9877 / macro 0.9787 | pair 0.9107 / macro 0.9133 | 0.95790 @ t=0.71; singleton 0.9478; India 0.9384 / US 0.9708; best iter 6,000 (cap) | train 664 s (1 × A100); inference 0.9 s; peak RAM 18.0 GB | Δ vs LightGBM −0.00234 [−0.00282, −0.00186]. Worse; not expanded |
| EXP-006D | 2026-09-26 | Pipeline | MLP on feat-v1 (NaN median-fill + 4 missing indicators, standardised; BN-256-128-64 GELU, dropout 0.1; 56,179 weights; BCE pos_weight √(neg/pos) ≈ 2.7; AdamW 2e-3, batch 8,192, ES patience 3) | same 1M nested FIT sample, early-stopping entities and all-S1 candidates as EXP-005D; LEGACY_DEV_V1 threshold tuning; env ber310-shootout; ran concurrently with EXP-005E (8 CPU threads each) | 0.9578 | pair 0.9870 / macro 0.9783 | pair 0.9078 / macro 0.9111 | 0.95695 @ t=0.85; singleton 0.9518 (best of all models); India 0.9366 / US 0.9704; best epoch 6 of 9; ECE 0.0045 | train 171 s (1 × A100); inference 0.6 s; peak RAM 29.0 GB | Δ vs LightGBM −0.00329 [−0.00389, −0.00266]. The most complementary model: MLP-only-correct 1,520 pairs, both wrong 7,381 (lowest), and it recovers 954 of 6,936 true pairs LightGBM scores below threshold. Candidate for EXP-008 hybrid |
| AUDIT_V2-001 | 2026-09-26 | Pipeline | First AUDIT_V2 read: frozen finalists EXP-005A (100k, t=0.68) and EXP-005E (full FIT_POOL, t=0.66), hashes recorded before the read; nothing tuned | AUDIT_V2 100,000 S1 (2,684,024 candidate pairs); paired S1 bootstrap, 10,000 reps; FINAL_GATE_V2 untouched | 0.9578-level (same Config A) | 005A pair 0.9841 / macro 0.9747; 005E pair 0.9870 / macro 0.9787 | 005A pair 0.9114 / macro 0.9133; 005E pair 0.9209 / macro 0.9227 | **005E 0.96074** vs 005A 0.95487: Δ **+0.00587** [+0.00545, +0.00630]; India 0.94187 vs 0.93421 (+0.00766); US 0.97334 vs 0.96867 (+0.00467); singleton 0.9340 vs 0.9208 | 43 s | Confirms the scale gain on an S1 set with no selection bias. The LEGACY_DEV_V1 estimate for 005E (0.96081) matches AUDIT_V2 (0.96074). EXP-005E is the promotion candidate |
| SUB-EXP-005E | 2026-09-26 | Pipeline | Test submission with EXP-005E (full FIT_POOL, t=0.66; frozen norm-v1, Config A, feat-v1; no exclusivity) in `output/EXP-005E/` (EXP-003 files untouched) | Test 1,732,544 S1 (no labels); validator `--check-ids` **PASS** | candidate_pairs.tsv byte-identical to EXP-003 (sha256 9ffab751…) | — | — | not scored; 5,572,574 edges (EXP-003: 5,490,387); empty 104,694 = 6.04% (6.19%); mean 3.216 matches/S1 (3.169), median 3, p95 6, max 16. By country, empty % / mean matches (EXP-003 → EXP-005E): US 5.75 → 5.62 / 3.267 → 3.315; India 6.75 → 6.50 / 3.054 → 3.121; France 5.58 → 5.67 / 3.277 → 3.263 | 1,294 s (32 threads, concurrent with EXP-005F training) | 165,541 S1s changed prediction; edge Jaccard 0.968 (49,610 only in EXP-003, 131,797 only in EXP-005E). Colliding targets 37,463 / excess assignments 45,320 (EXP-003: 37,654 / 46,809). France moves the other way from US/India (slightly more empties, fewer edges); diagnostic only, threshold unchanged (DEC-022). matching_results sha256 1186c4fd… |
| AUDIT_V2-002 | 2026-09-26 | Pipeline | Second AUDIT_V2 read: frozen EXP-005F only (sha256 103e8f92…, t=0.71), paired with the saved EXP-005E AUDIT_V2-001 predictions; nothing tuned | AUDIT_V2 100,000 S1; paired S1 bootstrap 10,000 reps; FINAL_GATE_V2 untouched | same Config A | pair 0.9892 / macro 0.9806 | pair 0.9176 / macro 0.9203 | **005F 0.96146** vs 005E 0.96074: Δ **+0.00073** [+0.00051, +0.00095]; India 0.94310 (+0.00124) / US 0.97373 (+0.00039); singleton 0.9433 | < 1 min | Confirms the LEGACY_DEV_V1 gain (+0.00072) on an S1 set with no selection bias. EXP-005F becomes the reference |
| SUB-EXP-005F | 2026-09-26 | Pipeline | Test submission with EXP-005F (full FIT_POOL, 10,000 rounds, t=0.71; frozen norm-v1, Config A, feat-v1; no exclusivity or France-specific changes) in `output/EXP-005F/` (EXP-003 and EXP-005E kept) | Test 1,732,544 S1 (no labels); validator `--check-ids` **PASS** | candidate_pairs.tsv byte-identical to EXP-003/005E | — | — | not scored; 5,533,477 edges (005E: 5,572,574); empty 106,661 = 6.16% (6.04%); mean 3.194 matches/S1, median 3, p95 6, max 16. Empty % / mean matches (005E → 005F): US 5.62 → 5.69 / 3.315 → 3.298; India 6.50 → 6.65 / 3.121 → 3.095; France 5.67 → 5.80 / 3.263 → 3.236 | 2,794 s (32 threads; overlapped GPU-embedding data loads) | 45,384 S1s changed vs 005E; edge Jaccard 0.992 (42,783 only in 005E, 3,686 only in 005F); 2,107 S1s became empty, 140 became non-empty. Colliding targets 31,863 / excess assignments 37,943 (005E: 37,463 / 45,320). All three countries move the same way (higher threshold, more precision). matching_results sha256 491c8cb4… |
| EXP-007A/baseline | 2026-09-26 | Pipeline | Track C pilot classical control (52 features) | pilot: 250k nested FIT S1 (= EXP-005B sample), LEGACY_DEV_V1; identical candidate pairs and early-stopping entities; LightGBM EXP-005F params, 10,000 cap, 32 threads; threshold per DEC-012 | 0.9578 | pair 0.9869 / macro 0.9781 | pair 0.9134 / macro 0.9154 | 0.95812 @ t=0.71; India 0.9387 / US 0.9710; best iter 5,085 | train 720 s | Reproduces EXP-005B bitwise (all LEGACY scores identical) |
| EXP-007A/e5-small | 2026-09-26 | Pipeline | + 3 cosines (name, address, combined) from multilingual-e5-small (MIT, 118M) | pilot: 250k nested FIT S1 (= EXP-005B sample), LEGACY_DEV_V1; identical candidate pairs and early-stopping entities; LightGBM EXP-005F params, 10,000 cap, 32 threads; threshold per DEC-012 | 0.9578 | — | — | 0.96132 @ t=0.70; India 0.9448 / US 0.9722; best iter 4,392 | train 562 s | Δ vs baseline +0.00320 [95% CI +0.00265, +0.00375]; India +0.0061 / US +0.0013. LOCO: US→India +0.0040 [+0.0025, +0.0056]; India→US −0.0034 [−0.0046, −0.0022] at the transferred threshold (+0.0003, n.s., target-tuned) |
| EXP-007A/bge-m3 | 2026-09-26 | Pipeline | + 3 cosines from BAAI/bge-m3 dense (MIT, 568M) | pilot: 250k nested FIT S1 (= EXP-005B sample), LEGACY_DEV_V1; identical candidate pairs and early-stopping entities; LightGBM EXP-005F params, 10,000 cap, 32 threads; threshold per DEC-012 | 0.9578 | — | — | 0.96229 @ t=0.74; India 0.9474 / US 0.9721; best iter 4,353 | train 730 s | Δ vs baseline **+0.00417** [+0.00357, +0.00478]; India +0.0087 / US +0.0012. **LOCO positive in both directions:** US→India +0.0069 [+0.0053, +0.0085]; India→US +0.0034 [+0.0023, +0.0045] (transferred threshold). Selected for C2 (DEC-027) |
| EXP-007A/labse | 2026-09-26 | Pipeline | + 3 cosines from sentence-transformers/LaBSE (Apache-2.0, 471M) | pilot: 250k nested FIT S1 (= EXP-005B sample), LEGACY_DEV_V1; identical candidate pairs and early-stopping entities; LightGBM EXP-005F params, 10,000 cap, 32 threads; threshold per DEC-012 | 0.9578 | — | — | 0.96276 @ t=0.74; India 0.9492 / US 0.9717; best iter 5,051 | train 730 s | Δ vs baseline +0.00463 [+0.00404, +0.00522]; India +0.0104 / US +0.0008. vs bge-m3 +0.00047 [−0.00002, +0.00097] (n.s.). LOCO: US→India +0.0012 [−0.0002, +0.0025] (n.s.); India→US −0.0031 [−0.0042, −0.0020] |
| HYB-R4a | 2026-09-26 | Pipeline | Model-level retrieval check: ret-v2 candidates, 52 feat-v1 features only | ablation scale: 250k nested FIT S1, LEGACY_DEV_V1 (threshold tuned there), EXP-005F LightGBM params, 10k cap, 32 threads; ret-v2 cache bef744a47c83 (88.0M pairs) | **0.98362** (39.9 cands/S1) | pair 0.9858 / macro 0.9792 | pair 0.9222 / macro 0.9243 | 0.96173 @ t=0.70; singleton 0.9343; India 0.9466 / US 0.9717 | train 1,149 s; 11.3 GB | Δ vs ret-v1 control (EXP-007A/baseline 0.95812) **+0.00360** [95% CI +0.00293, +0.00427]; India +0.0079 / US +0.0008; singleton −0.0058 |
| HYB-R4b | 2026-09-26 | Pipeline | ret-v2 candidates + 15 retrieval features (reverse rank/score/margin/top-1/top-3, fallback and mapped rank/score, provenance) | ablation scale: 250k nested FIT S1, LEGACY_DEV_V1 (threshold tuned there), EXP-005F LightGBM params, 10k cap, 32 threads; ret-v2 cache bef744a47c83 (88.0M pairs) | 0.98362 | pair **0.9925** / macro 0.9862 | pair **0.9367** / macro 0.9378 | **0.97123** @ t=0.75 (cross-fitted 0.97076); singleton 0.9641; India 0.9613 / US 0.9778 | train 945 s; 13.8 GB | Δ vs ret-v1 control **+0.01310** [+0.01224, +0.01396]; India +0.0226 / US +0.0068; singleton +0.0239. Δ vs R4a +0.00950 [+0.00873, +0.01029]. ret-v2 KEEP |
| HYB-C1B | 2026-09-26 | Pipeline | EXP-C1: R4b + 14 target-competition features (per target over ALL train S1 candidates: count, best/second similarity, margin, rank, gap, name/address best/margin/rank, high-similarity competitors, ambiguity; label-free) | ablation scale: 250k nested FIT S1, LEGACY_DEV_V1 (threshold tuned there), EXP-005F LightGBM params, 10k cap, 32 threads; ret-v2 cache bef744a47c83 (88.0M pairs); competition features transductive over all 2.2M train S1 | 0.98362 | pair 0.9921 / macro 0.9865 | pair 0.9437 / macro 0.9440 | **0.97332** @ t=0.70 (cross-fitted 0.97323); singleton 0.9587; India 0.9651 / US 0.9788 | train 843 s; 15.9 GB | Δ vs R4b **+0.00209** [+0.00161, +0.00259]; India +0.0037 / US +0.0010; singleton −0.0054 (lower threshold). Top gain feature: tgt_sim_rank. KEEP |
| HYB-D1w2 | 2026-09-26 | Pipeline | EXP-D1: hard negatives (label-0 pairs where the S1 is the target's most similar or reverse top-1, name token-set ≥ 90, or address cosine ≥ 0.9; label-free definition) weighted ×2 in training | ablation scale (250k FIT, LEGACY_DEV_V1), feat-v2 (81), ret-v2; identical to C1B except training weights | 0.98362 | pair 0.9924 / — | pair 0.9433 / — | 0.97357 @ t=0.61; singleton 0.9605; India 0.9654 / US 0.9790 | train ≈15 min | Δ vs C1B +0.00025 [95% CI −0.00007, +0.00057] (n.s.). FP rate on predicted ambiguous-target pairs 6.44% vs 6.55%. REJECT |
| HYB-D1w4 | 2026-09-26 | Pipeline | EXP-D1 with hard negatives weighted ×4 | ablation scale (250k FIT, LEGACY_DEV_V1), feat-v2 (81), ret-v2; identical to C1B except training weights | 0.98362 | pair 0.9922 / — | pair 0.9434 / — | 0.97347 @ t=0.50; singleton 0.9608; India 0.9654 / US 0.9788 | train ≈15 min | Δ vs C1B +0.00015 [−0.00020, +0.00051] (n.s.). FP rate on ambiguous-target pairs 7.47%. REJECT |
| HYB-S1-XGB | 2026-09-26 | Pipeline | Stage-1 GPU XGBoost on feat-v2 (EXP-006B params, 10k cap) trained on the 250k sample | ablation scale (250k FIT, 3 S1 folds), LEGACY_DEV_V1; ret-v2, feat-v2 (81); every pair out-of-sample scored (OOF for the sample, full-sample model otherwise) | 0.98362 | pair 0.9921 / macro 0.9866 | pair 0.9442 / macro 0.9446 | 0.97353 @ t=0.70; singleton 0.9576; India 0.9657 / US 0.9787 | fit ≈100 s/fold on 1 A100 | vs Stage-1 LightGBM (C1B) +0.00021 [95% CI −0.00012, +0.00053] (n.s.); score correlation 0.9994; LGB-only-correct 529 / XGB-only-correct 617 pairs. Stage-1 mean: +0.00029 [+0.00007, +0.00052] |
| HYB-STACK2 | 2026-09-26 | Pipeline | Stage-2 LightGBM: feat-v2 + 29 Stage-2 features (p_lgb/p_xgb and their agreement; target best/second/margin/rank; S1 best/second/margin/counts; sibling max/mean; confident-source diversity), trained only on OOF rows, cross-fitted | ablation scale (250k FIT, 3 S1 folds), LEGACY_DEV_V1; ret-v2, feat-v2 (81); every pair out-of-sample scored (OOF for the sample, full-sample model otherwise) | 0.98362 | pair **0.9930** / macro 0.9868 | pair **0.9483** / macro 0.9492 | **0.97527** @ t=0.71 (cross-fitted 0.97522); singleton **0.9757**; India 0.9683 / US 0.9799 | 4 Stage-2 fits ≈110 s each (best iteration ≈400–530) | vs Stage-1 LGB **+0.00195** [+0.00148, +0.00244]; India +0.0033 / US +0.0011; singleton +0.0171. vs Stage-1 mean +0.00166 [+0.00119, +0.00214]. Stage-2-only-correct 1,545 pairs (353 FP + 1,192 FN fixed) vs Stage-1-only-correct 597. KEEP |
| HYB-ASSIGN | 2026-09-26 | Pipeline | Global target assignment on Stage-2 scores, full-population competition: A independent, B winner-takes-all, C margin-gated, D confidence + margin | ablation scale (250k FIT, 3 S1 folds), LEGACY_DEV_V1; ret-v2, feat-v2 (81); every pair out-of-sample scored (OOF for the sample, full-sample model otherwise); t and m tuned on LEGACY_DEV_V1 (cross-fitted reported) | — | A pair 0.99302 | A pair 0.94833 | A 0.97527 (cross-fitted 0.97522); B 0.97528 (0.97505); C 0.97529 @ m=0.05 (0.97506); D 0.97535 @ t=0.63, m=0.5 (0.97519) | 3.5 min | vs A: B +0.00000, C +0.00001, D +0.00007 [−0.00019, +0.00033] (all n.s.). Under A only **82 targets** across all 88M train pairs are claimed by >1 S1, so Stage-2 already resolves ownership. REJECT as a separate component |
| HYB-N1 | 2026-09-26 | Pipeline | Phase 12: feat-v2 + 3 bge-m3 cosines (name, address, combined; raw text; MIT, 568M; 358,304 missing ret-v2 targets embedded) — Stage-1 LightGBM | ablation scale (250k FIT), LEGACY_DEV_V1; ret-v2; identical to C1B except the added columns | 0.98362 | — | — | **0.97535** @ t=0.72; India 0.9692 / US 0.9795 | train ≈15 min | Δ vs C1B **+0.00203** [95% CI +0.00157, +0.00249]; India +0.0041 / US +0.0007; singleton +0.0047. KEEP (stacked variant running) |
| HYB-LOCO-v2 | 2026-09-26 | Pipeline | Leave-one-country-out on ret-v2: train, early-stop and tune the threshold on one country (250k-sample S1s of that country; LEGACY S1s of that country), score the other; classical feat-v2 vs feat-v2 + bge-m3 | same features as C1B / N1 | — | — | — | **US→India: classical 0.85199, neural 0.90675, Δ +0.05476 [+0.05213, +0.05738]** (target-tuned +0.04794 [+0.04559, +0.05034]). India→US: classical 0.94126, neural 0.93736, Δ −0.00390 [−0.00487, −0.00295] (target-tuned −0.00052 [−0.00136, +0.00030], n.s.) | 4 runs ≈10 min each | Neural features make the model far less country-specific when moving to a different script/language (US→India). The small India→US loss is threshold calibration. ret-v2 classical also transfers better than the ret-v1 pilot (0.852 vs 0.828; 0.941 vs 0.930) |
| HYB-STACK-N | 2026-09-26 | Pipeline | Neural stack: Stage-1 LightGBM + XGBoost on feat-v2 + 3 bge-m3 cosines (3-fold OOF) → Stage-2 LightGBM (+29 collective features) → independent threshold | ablation scale (250k FIT), LEGACY_DEV_V1; every pair out-of-sample scored | 0.98362 (39.9 cands/S1) | pair 0.9931 / macro 0.9876 | pair 0.9519 / macro 0.9527 | **0.97687** @ t=0.68 (cross-fitted 0.97675); singleton **0.9771**; India **0.9713** / US 0.9806 | Stage-1 ≈20 min, Stage-1 predict (88M pairs) ≈20 min, Stage-2 ≈15 min | vs neural Stage-1 LGB +0.00152 [+0.00105, +0.00198]; **vs classical stack-v1 +0.00159 [+0.00117, +0.00202]** (India +0.0030 / US +0.0007); **vs EXP-005F (full-FIT reference) +0.01534 [+0.01444, +0.01625]** (India +0.0280 / US +0.0070 / singleton +0.0268). Global assignment on it: D +0.0001 [+0.00001, +0.00019], negligible; 137 colliding targets under A. BEST CURRENT PIPELINE |
| HYB-STACK-NCE | 2026-09-27 | Pipeline | Neural stack + hard-pair cross-encoder (bge-reranker-v2-m3, Apache-2.0, 568M; 3-fold OOF on 566,603 hard pairs; 3 Stage-2 features) | 250k FIT, LEGACY_DEV_V1; ret-v2 | 0.98362 | pair **0.9984** / macro 0.9950 | pair 0.9644 / macro 0.9656 | **0.98635** @ t=0.74 (cross-fitted 0.98632); singleton **0.9906**; India 0.98278 / US 0.98871 | CE ≈25 min/fold (1 A100) | vs stack-n **+0.00948** [+0.00892, +0.01006]; 2,293 of 5,488 missed true pairs recovered (134 lost); FP 1,143 → 259. LOCO (Stage-1 + source-only CE) vs neural: US→India +0.0257, India→US +0.0037 (DEC-038). KEEP |
| HYB3-N1 | 2026-09-27 | Pipeline | ret-v3 model-level check: Stage-1 LightGBM with N1 features on the ret-v3 cache (36d0ed0845b2, 107.4M pairs) | 250k FIT, LEGACY_DEV_V1 | **0.99132** (48.6 cands/S1) | pair 0.9928 / macro 0.9890 | pair 0.9538 / macro 0.9542 | **0.97837** @ t=0.70 (cross-fitted 0.97830); singleton 0.9648; India 0.9758 / US 0.9801 | train 973 s; 19.4 GB | vs ret-v2 N1 (0.97535) **+0.00302** [+0.00254, +0.00353]; India +0.0066 / US +0.0006; singleton +0.0015. ret-v3 KEEP |
| HYB-FULL-1 | 2026-09-27 | Pipeline | Full FIT_POOL (1,765,458 S1) hybrid on ret-v2: Stage-1 LightGBM (feat-v2 + bge-m3, 3-fold S1 OOF; non-FIT S1s = mean of fold models) → Stage-2 LightGBM (LightGBM-only collective features; XGBoost dropped, DEC-038). No cross-encoder | LEGACY_DEV_V1; no AUDIT_V2 | 0.98362 (39.9 cands/S1) | pair 0.9951 / macro 0.9901 | pair 0.9549 / macro 0.9558 | **0.97978** @ t=0.71 (cross-fitted 0.97955); singleton 0.9844; India 0.97505 / US 0.98291. Stage-1 LGB alone 0.97781 @ t=0.75 | Stage-1 folds 5,618 / 5,936 / 7,902 s (best iter 5,147 / 5,554 / 7,008); Stage-2 4,034 s (best iter 2,775, 70.4M rows), peak 104 GB; OOF sides 2.6 GB | vs 250k stack-n +0.00291 [+0.00250, +0.00333] (India +0.0038 / US +0.0024); vs EXP-005F **+0.01825** [+0.01738, +0.01913] (India +0.0317 / US +0.0093). The stage1_xgb / stage1_mean rows in `evaluation.json` are empty placeholders (no XGBoost) |
| SUB-HYB-FULL-1 | 2026-09-27 | Pipeline | Test submission with frozen HYB-FULL-1 (ret-v2 test cache; Stage-1 = mean of 3 fold models; stage2_full; t=0.71) in `output/HYB-FULL-1/` (EXP-003/005E/005F kept); user-approved under DEC-040 | Test 1,732,544 S1 (no labels); validator `--check-ids` **PASS** | test cache 69,401,555 pairs, 40.06 cands/S1, 0 S1 without candidates | — | — | not scored locally; 5,779,463 edges, 3.34 matches/S1, empty 6.05% (LEGACY at t=0.71: 3.32/S1, empty 5.94%, truth 3.40/S1); France 3.34/S1, empty 6.02%; vs EXP-005F: 5,450,677 common edges, 82,800 dropped, 328,786 added (Jaccard 0.930); targets claimed by >1 S1: 31,863 → 6 | ≈2.5 h wall (embeddings 30 min/field on 2 GPUs, cache 25 min, Stage-1 51 min) | matching_results.tsv sha256 289fd10bab39d42e… |
| HYB-FULL-V3 | 2026-09-27 | Pipeline | Full FIT_POOL hybrid on ret-v3: Stage-1 LightGBM (90 feats, 3-fold OOF) + full-scale hard-pair cross-encoder (3 folds, 1M pairs each) + 3-fold Stage-2 LightGBM; raw scores, global threshold (calibration / expected-F n.s.) | LEGACY_DEV_V1; no AUDIT_V2 | 0.99132 (48.6 cands/S1) | pair 0.99857 / macro 0.99653 | pair 0.97311 / macro 0.97420 | **0.99014** @ t=0.67 (cross-fitted 0.9901); India 0.98949 / US 0.99057; vs HYB-FULL-1 +0.01036 [+0.00973, +0.01097]; LOCO V3+CE US→India 0.94011, India→US 0.93718 | Stage-1 2.0–2.7 h/fold; CE ≈1.4 h/fold; Stage-2 35 min | DEC-041 |
| SUB-HYB-FULL-V3-OWN | 2026-09-27 | Pipeline | Test submission HYB-FULL-V3 (t=0.67) + winner-takes-all target ownership in `output/HYB-FULL-V3-OWN/` (independent decode kept in `output/HYB-FULL-V3/`) | Test 1,732,544 S1; validator `--check-ids` **PASS** | 88,700,966 test pairs (51.2/S1) | — | — | not scored locally; 5,856,684 edges, 3.38/S1, empty 5.75%; France 3.39/S1; WTA removed 12,034 claims (98.5% France); 0 multi-claimed targets | CE test scoring ≈48 min/model | sha256 2cf2e7b8ae3027da… — public LB **0.984** |
| SUB-HYB-FULL-V3.1-ROBUST | 2026-09-27 | Pipeline | Frozen V3 scores + CE-disagreement gate (Stage-1 < 0.5 ⇒ Stage-2 ≥ 0.87) + drop-contested ownership, in `output/HYB-FULL-V3.1-ROBUST/` (V3-OWN untouched) | Test 1,732,544 S1; validator `--check-ids` **PASS** | same ret-v3 test cache | LEGACY macro 0.99668 | LEGACY macro 0.97293 | LEGACY 0.98991 (−0.00025 vs V3-OWN); LOCO US→India 0.94362 (+0.0034), India→US 0.94612 (+0.0089); test: 5,843,248 edges, France −0.70% / India −0.12% / US −0.17% edges vs V3-OWN | minutes (post-hoc) | sha256 88dd2eeb8bcd2749… — DEC-042; public LB **0.985** |
| SUB-HYB-FULL-V3.2-FR | 2026-09-27 | Pipeline | V3.1-ROBUST + generic Latin-diacritic folding of the CE input (484,438 test band pairs re-scored) in `output/HYB-FULL-V3.2-FR/` | Test; validator `--check-ids` **PASS** | same | — | — | LEGACY −0.0000016 (n.s.); accent stress +0.00216; 2,096 edges changed vs V3.1-ROBUST | ≈30 min | sha256 66061b9bc52d8ad7… — DEC-044 |
| SUB-HYB-FULL-V4-DIRECT-ROBUST | 2026-09-27 | Pipeline | Frozen V3 + direct-evidence specialist LR blend (Stage-2 + BGE + p_direct) in the CE band, t=0.65, V3.1 gate, drop-contested ownership, in `output/HYB-FULL-V4-DIRECT-ROBUST/` | Test; validator `--check-ids` **PASS** | same | LEGACY macro 0.99670 | LEGACY macro 0.97384 | LEGACY 0.99019 (+0.00028 vs V3.1-ROBUST); LOCO US→India 0.94506 / India→US 0.94127 (+0.0026 / +0.0026 vs V3.1 rule) | ≈3 h incl. MiniLM | sha256 c4e4d8b4599f55bd… — **recommended**; DEC-043/044 |
| HYB-FULL-V3-F/B | 2026-09-27 | Pipeline | + semantic target competition (7: best/second/margin/rank of bge-m3 combined cosine per target, name best/margin, strong competitors) + retrieval agreement (4: channels agreeing, best/mean rank, reverse top-5) | 250k FIT, LEGACY_DEV_V1, ret-v3 cache; Stage-1 LightGBM; control HYB3-N1 (0.97837) | 0.99132 | — | — | 0.97810 @ t=0.72; India 0.9750 / US 0.9801 | ≈16 min | Δ vs N1 −0.00028 [−0.00063, +0.00007]. REJECT |
| HYB-FULL-V3-F/C | 2026-09-27 | Pipeline | B + cross-field (7: S1 name↔target address and target name↔S1 address token-set / partial ratio, bge-m3 name·addr cosines, max) | 250k FIT, LEGACY_DEV_V1, ret-v3 cache; Stage-1 LightGBM; control HYB3-N1 (0.97837) | 0.99132 | — | — | 0.97829 @ t=0.69; India 0.9757 / US 0.9800 | ≈16 min | Δ vs N1 −0.00008 [−0.00044, +0.00027]; vs B +0.00020 [−0.00013, +0.00053]. REJECT |

## Decision History

### DEC-001 — Entity-Level Validation Split

**Role:** Audit  
**Status:** accepted  
**Context:**
Random candidate-pair splitting would place pairs for one S1 entity in both fit and
validation data and overstate generalization.

**Options considered:**

- Random pair-row split.
- Random S1-entity split.
- S1-entity split stratified by country, singleton status, match-count band, and S2/S3
  source pattern, plus a secondary leave-one-training-country-out stress test.

**Decision:**
Use a deterministic S1-entity split as the primary validation design, stratified where
cell sizes permit by country, singleton/non-singleton status, match-count band, and
match-source pattern. Keep every candidate pair for an S1 in one fold. Add a secondary
country-holdout stress test for robustness, but do not treat it as a substitute for
the primary validation score.

**WHY:**
This matches the macro evaluation unit, preserves singleton prevalence, and prevents
direct pair-group leakage. Stratification reduces score variance across important
entity types.

**Evidence:**
The full audit found 2,206,821 unique training S1 entities with exactly one ground-
truth row each. No S2/S3 target ID was linked to multiple S1 entities, so the known
positive graph has no cross-S1 target collision. Candidate-level target reuse must
still be measured once blocking exists.

**Risks / assumptions:**
France has no labeled training analogue. Unsupervised TF-IDF fitting on a validation or
test candidate corpus is only acceptable if the identical transductive procedure is
used at inference. Raw IDs must never be model features. Candidate overlap across S1
folds could still enable memorization in an overly flexible model.

**Next validation step:**
Implement a persisted seeded split manifest and report fold distributions plus S2/S3
candidate-ID overlap after EXP-001 candidate generation.

### DEC-002 — Competition Metric Semantics

**Role:** Audit  
**Status:** accepted  
**Context:**
Macro F0.5 must reproduce the special treatment of entities with no true matches.

**Options considered:**

- Pair-level micro F0.5.
- Macro F0.5 with conventional undefined empty-set handling.
- Per-S1 macro F0.5 with empty truth and empty prediction scored as 1.0.

**Decision:**
Use per-S1 F0.5 with beta 0.5 and score empty/empty as 1.0. Report pair precision and
recall only as supporting diagnostics; also report singleton accuracy and
non-singleton macro F0.5.

**WHY:**
This follows the stated competition behavior and prevents large entities from
dominating the score.

**Evidence:**
`validation/metrics.py` passes six unit tests, including the README example (F0.5 =
5/7), correct singletons, singleton false merges, missed matches, and macro averaging.

**Risks / assumptions:**
The public scorer implementation is unavailable, so formatting and universe handling
must be rechecked if the organizers publish executable scoring code.

**Next validation step:**
Cross-check against any official scorer or organizer-provided worked examples if they
become available.

### DEC-003 — Conservative Initial Normalization

**Role:** Audit  
**Status:** accepted  
**Context:**
An auditable normalization is needed for initial exact-match diagnostics without
prematurely encoding country-specific assumptions.

**Options considered:**

- Raw string equality.
- Unicode NFKC, casefolding, punctuation-to-space, and whitespace collapse.
- Aggressive legal-suffix removal, transliteration, abbreviation expansion, and
  country-specific address parsing.

**Decision:**
Use the conservative Unicode normalization for initial diagnostics. Evaluate every
aggressive rule as a separate experiment before adoption.

**WHY:**
It is deterministic, script-preserving, country-agnostic, and less likely to merge
distinct businesses than aggressive canonicalization.

**Evidence:**
Across 7,638,365 true pairs, conservative normalized name equality is 21.8475%.
Address equality is 8.6473% among pairs with both addresses present and 8.2658% over
all true pairs. The low coverage shows exact equality is useful but insufficient.

**Risks / assumptions:**
NFKC plus alphanumeric tokenization may still normalize meaningful punctuation and
does not solve transliteration or abbreviations.

**Next validation step:**
Measure candidate recall and false-candidate counts for name exact, address exact, and
their union before testing any more aggressive normalization.

### DEC-004 — Notebook as Interactive Analysis Driver

**Role:** Audit  
**Status:** accepted  
**Context:**
The team needs one reproducible notebook for understanding data and running controlled
experiments without duplicating the future production system.

**Options considered:**

- Put all future production code in a notebook.
- Create several specialized notebooks immediately.
- Start with one memory-conscious notebook that imports reusable analysis and metric
  functions.

**Decision:**
Use `notebooks/01_eda_and_baseline.ipynb` as the only notebook for now. It loads
deterministic samples for interactive inspection, consumes full streaming-audit
results, imports the reusable metric, and keeps the proposed candidate baseline
explicitly gated until EDA is reviewed.

**WHY:**
The seven TSVs total roughly 2.52 GB and over 26 million data rows, so loading every
table simultaneously is unnecessarily fragile. A streaming audit plus sampled
interactive views provides full measurements and usable exploration.

**Evidence:**
The notebook contains all 16 requested sections, validates as nbformat v4, and all 21
code cells executed successfully from top to bottom on 2026-09-25.

**Risks / assumptions:**
Sampled difficult-pair examples are exploratory and must not be confused with full-
dataset rates. The notebook's builder script must be rerun after edits to the source
template.

**Next validation step:**
Review the full EDA findings, then implement and execute only EXP-001 in the candidate
baseline section.

### DEC-005 — Initial Candidate Baseline Proposal

**Role:** Audit  
**Status:** proposed  
**Context:**
Exact normalized equality covers only a minority of true pairs, so a high-recall
classical retrieval baseline is required before classifier experiments.

**Options considered:**

- Exact normalized name/address blocks only.
- Character n-gram TF-IDF retrieval only.
- Union of exact blocks and top-k character 3–5 gram TF-IDF retrieval for name and
  address, with country compatibility applied generically.

**Decision:**
Propose the union approach for EXP-001. Hold the classifier, learned pair features,
and score threshold out of this experiment so it measures candidate generation alone.

**WHY:**
Exact blocks provide cheap high-precision candidates; character n-grams tolerate
typos, punctuation, abbreviations, and partial strings. The union lets blocking recall
be measured before candidate precision is optimized.

**Evidence:**
Measured exact name agreement is 21.85% of true pairs. Measured address agreement is
13.06% among present S2 addresses but only 4.52% among present S3 addresses, indicating
material source-specific address noise. No candidate experiment has yet been run.

**Risks / assumptions:**
Top-k search over millions of records may be memory-intensive. Country filtering can
cause false negatives if country labels are noisy. France behavior is unmeasured.

**Next validation step:**
Run k and retrieval-channel ablations on the fixed entity split, reporting blocking
recall, candidate-count quantiles, runtime, memory, singleton coverage, and results by
country/source.

### DEC-006 — Production Pipeline Architecture

**Role:** Pipeline
**Status:** accepted

**Context:**
A reusable, reproducible pipeline is needed that runs the identical code path for
validation and test, fits a 16 GB laptop (≈2.4 GB free at start of session), and
handles 10M+ Source-2/3 records per split.

**Options considered:**
- Notebook-driven pipeline.
- One monolithic script.
- Modular `src/` package: `preprocessing` → `split` → `blocking` (`generate_candidates`)
  → `features` (`build_pair_features`) → `train` → `inference`
  (`score_candidates`, `select_matches`) → `metrics` (`evaluate_entity_level`) →
  submission, with one `config.py` and a CLI (`python -m src.pipeline ...`).

**Decision:**
Modular `src/` package. Unit of work is one (country, source) pair; queries are
processed in blocks so memory is bounded. Normalized text is cached once as parquet;
candidate pairs + features are cached under a signature of
(normalization, split, blocking, feature version) so model-only experiments reuse
them. `pairs.iter_unit_pairs` is shared by the experiment and test inference.

**WHY:**
Identical candidate/feature code for validation and test removes train/serve skew.
Per-(country, source) units bound memory and make country an open-set key. The
cache signature prevents silently mixing candidates from different configs.

**Evidence:**
EXP-002 ran end to end (1,506 s candidates+features for 150k S1, 415 s training +
scoring). 25 unit tests pass (`python -m unittest discover -s tests`), including a
cross-check of `src/metrics.py` against the audit's `validation/metrics.py` on 50 random
cases (agreement to 1e-12).

**Risks / assumptions:**
`src/metrics.py` duplicates the audit's metric so the submission package is
self-contained; the cross-check test guards divergence. The pipeline added
dependencies (rapidfuzz 3.14.5, lightgbm 4.7.0, both MIT) and upgraded numba
0.57.1 → 0.60.0 because 0.57.1 could not import with the installed numpy 1.25.2.

**Next validation step:**
Full test inference with the organizer validator (pending the retrieval speed-up).

### DEC-007 — Production Normalization norm-v1

**Role:** Pipeline
**Status:** accepted

**Context:**
DEC-003's diagnostic normalizer (NFKC, casefold, every non-`isalnum` char → space)
is the starting point. Sampled true pairs show random accent injection ("Léarning",
"Dynámic"), apostrophes ("Winni's"), dotted abbreviations ("M.D.", "S.No"), leading
zeros in house numbers ("0701" vs "701") and Indic-script names.

**Options considered:**
- Keep DEC-003 normalizer unchanged.
- norm-v1: DEC-003 plus (a) strip diacritics from Latin letters only, (b) `&` →
  "and", (c) delete apostrophes, (d) delete a dot between two letters, (e) keep
  Unicode combining marks, (f) strip leading zeros from digit-initial tokens.
- Aggressive: legal-suffix removal, abbreviation expansion, transliteration.

**Decision:**
norm-v1 (`src/preprocessing.py`). No legal-suffix removal, abbreviation expansion or
transliteration — those are separate experiments. Corpus IDF (fitted per country and
source) down-weights legal suffixes and street words generically, including for
France.

**WHY:**
Each rule targets an observed noise pattern and is script/country-agnostic. Finding
for the audit: `str.isalnum()` is False for Indic vowel signs (category Mc/Mn), so the
DEC-003 normalizer splits Devanagari words at every matra (e.g. "राम" → "र म"). norm-v1
keeps combining marks; audit exact-match rates for Indic text may be slightly
understated.

**Evidence:**
Unit tests cover the listed cases, determinism and idempotence. Normalizing all 24M
records takes ≈6.5 min with 8 processes. Not yet ablated against DEC-003 for end
metric.

**Risks / assumptions:**
"winnispizzapartners.com" → "winnispizzapartnerscom" (dot rule joins the TLD); the
char-3 channel is insensitive to this. Leading-zero stripping could merge distinct
identifiers such as "05" and "5".

**Next validation step:**
Controlled ablation norm-v1 vs DEC-003 normalizer on the fixed split (blocking recall
and macro F0.5).

### DEC-008 — Country-Keyed Retrieval Units; Country Not a Feature

**Role:** Pipeline
**Status:** accepted

**Context:**
Test contains France, unseen in training. Retrieval over all countries at once is
more expensive and admits cross-country false candidates.

**Options considered:**
- Retrieve across all countries.
- Retrieve within the exact country string, with no hard-coded list.
- Additionally one-hot country as a model feature.

**Decision:**
Retrieval runs per (country string, source) unit, discovered from the data. Country
is not a model feature. IDF is fitted per unit, so France gets its own statistics.

**WHY:**
Restricting to the same country string loses no measured true pair and cuts
retrieval cost. A country feature cannot generalize to France.

**Evidence:**
10,305 / 10,305 sampled true pairs (3,000 S1) share the country string. EXP-002
blocking recall: India 0.9262, US 0.9786.

**Risks / assumptions:**
If test labels were noisy across countries, those pairs are unreachable. France
behaviour is unmeasured (no labels).

**Next validation step:**
Full-data check that every labelled pair shares the country string (audit could
add this cheaply).

### DEC-009 — Blocking: Config A (Word + Combined Name/Address Retrieval)

**Role:** Pipeline
**Status:** accepted

**Context:**
EXP-001 (audit proposal) executed as a retrieval-only study on val-dev (50,000 S1,
172,760 true pairs) with channels at k ≤ 30 per source, stored ranks, and a grid over
per-channel k (`src/blocking_study.py`, `artifacts/cache/blocking_study/report.json`).

**Options considered (recall, candidates per S1 — both sources):**
- sequence: A exact name 0.2620 @ 9.1; B +exact address 0.3322 @ 9.4;
  C +name char-3 @10 0.6540 @ 26.6; D +address word @10 0.9392 @ 44.2
  (D@20 0.9542 @ 82.4; D@30 0.9601 @ 120.9).
- Single channels @10 per source (20 cands): char3⊕addr 0.9405; name⊕addr word
  0.8716; addr word 0.8471; name char-3 0.5741; name word 0.5461.
- Frontier unions: char3⊕addr@5 0.9231 @ 10.0; addr@5 + name⊕addr@5 + char3⊕addr@5
  0.9513 @ 19.0; **config A** addr@5 + name⊕addr@5 + char3⊕addr@10 **0.9578 @ 26.8**;
  addr@10 + name⊕addr@10 + char3⊕addr@10 0.9633 @ 42.0; all channels @30 0.9759 @ 167.9.
  Retrieved by any channel at any k ≤ 30: 0.9765.

**Decision:**
Config A. Per (country, source): hashed TF-IDF (sublinear tf, corpus IDF, L2);
top-5 address-word, top-5 name-word⊕address-word, top-10 name-char3⊕address-word
(⊕ = equal-weight concatenation, cosine = mean of component cosines); terms with
df > 1% of the unit corpus are skipped in the inverted index; union of channels.
Exact-match channels are dropped (subsumed). Char-gram address retrieval (audit
EXP-001D) was not run: name char-3 alone costs 1.3–2.7 ms/query and addresses are
≈3× longer; address words were used instead.

**WHY:**
Combined channels rank candidates that agree on name and address, which is what true
matches do, so they reach high recall with few candidates. Config A is the knee of the
measured frontier: +0.55 pp recall to the next point costs +57% candidates.

**Evidence:**
EXP-002 reproduced config A: recall 0.9578; candidates per S1 mean 26.9, median 27,
p90 32, p95 34, max 40; S2 0.9575 / S3 0.9580; India 0.9262 / US 0.9786; no S1 with
zero candidates; oracle macro F0.5 0.9846; 87.8% of non-singletons fully covered.
df-cap sweep on char3⊕addr recall@10 (ms/query, 8 threads): India S2 1% 0.8951
(1.72), 0.5% 0.8977 (0.68), 0.3% 0.8807 (0.31); US S3 1% 0.9678 (3.24), 0.5% 0.9493
(1.31), 0.3% 0.9311 (0.61). Pruning only the char-3 component at 0.5%: US S3 0.9510,
India S2 0.9079. So US loses recall from name-trigram pruning while India gains.

**Risks / assumptions:**
India recall (0.926) is the weakest segment; Indic-script names (≈17% of India true
pairs in a sample) rely on the address part. Retrieval is ≈3–5 ms/query on US units,
projecting ≈3.5 h for full test retrieval; a cache-friendly sharded search is being
implemented as a pure engineering change (identical candidates up to tie order).

**Next validation step:**
(1) Sharded search with deterministic tie-breaking; confirm identical recall and
measure speed. (2) Country-adaptive or component-specific df caps as a controlled
experiment. (3) Indic-script transliteration channel for India recall.

### DEC-010 — Pair Feature Set feat-v1

**Role:** Pipeline
**Status:** accepted (baseline)

**Context:**
The matcher needs features that generalize to unseen countries and are computable
for ≈50M test pairs.

**Options considered:**
- String similarities only.
- String similarities + TF-IDF cosines + numeric-token agreement + retrieval ranks +
  within-S1 context features.
- Learned embeddings (deferred per baseline-first rule).

**Decision:**
52 features (`src/features.py`): TF-IDF cosines (name char-3, name word, address
word); token counts, overlap and containment; retrieval ranks per channel; rapidfuzz
ratio / token-sort / token-set / partial / Jaro-Winkler / space-stripped ratio on
names and ratio / token-set / partial on addresses; lengths and ratios; exact
equality; missing address; non-Latin name flags; numeric-token count, overlap,
Jaccard, coverage, first-number equality; S3 indicator; and within (S1, source)
context: group size, gap to best, and rank for 5 key similarities. No IDs, no
country value, no label statistics.

**WHY:**
Context features let the model prefer the best candidate(s) of each S1, which helps
precision. Numeric agreement targets house-number noise.

**Evidence:**
EXP-002 top gain features: rank_char3_addr, num_jaccard, name_token_sort,
cos_addr_word, addr_token_set, cos_name_char3, num_q_coverage. Feature cost
≈15 µs/pair.

**Risks / assumptions:**
Context features depend on the candidate set; changing blocking requires retraining.
No per-feature ablation yet.

**Next validation step:**
feature-family ablation (drop context, drop ranks, drop numeric) on cached
pairs.

### DEC-011 — Model: LightGBM on Blocked Candidates

**Role:** Pipeline
**Status:** accepted (provisional — family comparison pending)

**Context:**
A classical supervised pair classifier is required for the baseline.

**Options considered:**
Logistic regression, HistGradientBoosting, LightGBM, XGBoost, CatBoost.

**Decision:**
LightGBM binary (lr 0.05, 63 leaves, min 100 per leaf, feature/bagging fraction 0.8,
seed 2026, deterministic). Training rows are all blocked candidates of the fit-dev
S1s (no random negatives, no subsampling): 2,693,666 rows, 331,648 positives. Early
stopping on a 10% S1-hash hold-out of fit-dev.

**WHY:**
Negatives are exactly the hard negatives the model sees at inference. GBDT handles
NaN ranks and non-linear interactions without scaling. The family has **not** been
chosen from evidence yet; a logistic-regression comparison is required by the
baseline-first rule.

**Evidence:**
Early-stopping AUC 0.99942, logloss 0.01965 at 2,000 rounds (cap reached, still
improving).

**Risks / assumptions:**
The round cap bound the model; more rounds or a higher learning rate may help.
Fit-dev is 100k of 1.77M fit S1s.

**Next validation step:**
EXP: logistic regression on the same cached pairs; EXP: raise the round cap / learning
rate; EXP: scale fit-dev to more S1s.

### DEC-012 — Decision Rule: Global Threshold Tuned on Val-Dev

**Role:** Pipeline
**Status:** accepted (baseline)

**Context:**
F0.5 favours precision; 0.5 is not assumed optimal.

**Options considered:**
Fixed 0.5; global threshold sweep; per-source thresholds; top-score margins;
singleton-specific logic; target exclusivity.

**Decision:**
Predict every candidate with probability ≥ t; t swept 0.05–0.95 (step 0.01) on
val-dev. Report a cross-fitted estimate (tune on one S1 half, score the other). An S1
with no candidate above t gets an empty prediction. `select_matches` already accepts
per-source thresholds for later experiments.

**WHY:**
It is the simplest rule; more complex rules must beat it on validation first.

**Evidence:**
EXP-002: t = 0.69 → 0.9553; t = 0.5 → 0.9515. Both cross-fit halves chose 0.69
(0.9550 / 0.9557), so tuning optimism is negligible.

**Risks / assumptions:**
The threshold is tuned on US/India only; France's score distribution may differ.

**Next validation step:**
Test per-source thresholds and the target-exclusivity rule (ADVICE-002).

### DEC-013 — Cache-Sharded Exact Retrieval With Deterministic Ties

**Role:** Pipeline
**Status:** accepted

**Context:**
Retrieval dominated runtime: 1,416 of 1,506 s in EXP-002, projecting to ≈3.5 h for
test. The inverted-index kernel was memory-latency bound, because each thread
random-accessed a score accumulator as large as the corpus (≈3M docs).

**Options considered:**
- Tighter df pruning (changes candidates; costs US recall — DEC-009 evidence).
- Approximate nearest neighbours (new dependency, changes candidates).
- Exact search over contiguous doc shards small enough that accumulators stay in
  cache, merging per-shard top-k lists under one total order.

**Decision:**
Sharded exact search (`topk_search_sharded`, `shard_docs = 131,072`). Ties resolve
by the lower doc index everywhere, so results are identical for any shard size.
`shard_docs` and `query_block` are excluded from the cache signature; the signature
gained `blocking_code = blk-v2` because tie order changed.

**WHY:**
It is a pure speed-up with provably identical candidates for a given tie rule. It
also makes the candidate set deterministic.

**Evidence:**
US S3 char3⊕addr, 30,080 queries: unsharded 3.634 ms/query; shards of 262k 0.786,
131k 0.582, 65k 0.598, 32k 0.694. All produced top-k identical to the unsharded
search. Unit test checks equality across shard sizes 1–1,000 on tie-heavy data.
EXP-003 candidates+features 503 s vs 1,506 s; blocking recall 0.95777 vs 0.95776.

**Risks / assumptions:**
Optimal shard size depends on the CPU cache; results do not.

**Next validation step:**
Record full test retrieval runtime in the inference report.

## Advice Needed

### ADVICE-001

**Asked by:** Audit  
**Question:**
For model-promotion decisions, should the secondary leave-one-training-country-out
stress test be a hard gate, a weighted component of validation, or a diagnostic only,
given that test includes unseen France but training contains only US and India?

**Current evidence:**
France accounts for 259,452 of 1,732,544 test S1 entities (14.98%). There are no France
labels. Exact normalized address behavior differs sharply between S2 and S3 even on
known countries, while the proposed baseline is intended to remain language- and
country-agnostic.

**Options:**
A. Use the standard stratified S1 validation score as the only promotion metric and
treat country holdout as diagnostic.  
B. Require a minimum leave-country-out score as a hard robustness gate.  
C. Combine standard and country-holdout scores with a predeclared weight.

**Audit leaning:**
Option B with a modest floor, while ranking passing experiments by primary macro F0.5.
This protects against country-specific overfitting without pretending India/US holdout
is a calibrated proxy for France.

**What decision is blocked:**
The formal experiment-promotion rule for normalization, retrieval, and classifier
changes before EXP-001 is used as the baseline for later modeling.

### ADVICE-002

**Asked by:** Pipeline

**Question:**
The training labels link every S2/S3 record to at most one S1 (0 collisions over
7,638,365 true pairs). Should inference enforce target exclusivity (each S2/S3 record
assigned only to its highest-scoring S1), and if so, which validation protocol gives a
trustworthy estimate, given that the dev evaluation scores only 150k of 2.2M training
S1s and therefore under-represents the competing S1s present at test time?

**Why this matters:**
Precision drives F0.5. A record retrieved by its true S1 can also be retrieved by
similar S1s nearby. Exclusivity could remove those false merges at test time, where
all 1.73M S1s compete, but the dev subset cannot show how often this happens.

**Evidence currently available:**
EXP-002 val-dev macro F0.5 0.9553, pair precision 0.9848, singleton accuracy 0.9333.
Test has 1,732,544 S1 and ≈9.97M S2/S3 records (train: 2.21M / 10.3M), so the
S1-to-corpus density is similar. The structural property comes from training labels
only; no test labels are used.

**Options:**
A. Skip exclusivity; keep independent per-S1 thresholding.
B. Validate by scoring the entire training S1 set (2.2M) with K-fold cross-fitted
   models (each S1 scored by a model not trained on it), apply exclusivity globally,
   and measure on val. This costs about one test-scale inference per fold.
C. Validate on the full val fold (441k S1) only, applying exclusivity among val S1s.
   This is cheaper but still under-counts competitors (fit S1s are absent).
D. Adopt exclusivity at test time without validation, on structural grounds.

**Evidence update (2026-09-25, after first test inference):** in the EXP-003 test
predictions, 46,809 distinct S2/S3 IDs are matched to more than one S1 (out of
5,490,387 predicted pairs). Since no training target belongs to two S1s, at least
46,809 predicted pairs (≈0.85%) must be false merges, affecting ≈2.7% of test S1s.
This is a structural property of our own predictions, not a test label. It makes
exclusivity worth measuring properly.

**Current leaning:**
B with K = 2 or 3, once the sharded retrieval makes full-scale scoring affordable;
A until then. D is rejected because the effect on recall is unmeasured: the true S1
may lose a target it shares with a higher-scoring wrong S1.

**What will change depending on the answer:**
Whether to build cross-fitted full-train scoring infrastructure next, versus
spending that effort on India recall (transliteration) and model capacity.

## Independent Audit History

### AUDIT-001 — Migration and EXP-003 Metric Reproduction

**Role:** Audit  
**Date:** 2026-09-26  
**Status:** completed

**Scope:**
Independent migration audit and recomputation from the migrated raw ground truth,
saved EXP-003 validation predictions, split manifest, and candidate cache. Neither
project metric implementation was imported for the numeric recomputation.

**Migration findings:**
- Source, tests, notebook, all seven datasets, normalized/split/pair caches,
  EXP-002/003 artifacts, reports, and test outputs are present and readable.
- `Decision.md` retained all append-only content through DEC-013 and ADVICE-002.
  This directory has no `.git`, so Git history did not migrate and cannot be audited.
- Active paths derive from `src/config.py` and resolve to the SSH repository. Old
  `C:/Users/<user>/...` strings remain only in five historical JSON/cache provenance
  files and are not used by runtime code.
- All 26 unit tests pass in the pinned `ber310` environment. The organizer validator
  passes with `--check-ids` over all 1,732,544 test S1 rows and 9,969,589 target IDs.

**Independent EXP-003 result:**
Macro F0.5 0.954851540319303; blocking recall 0.957773790229220; pair precision
0.985871064014658; pair recall 0.906338272748321; macro precision
0.976465658730159; macro recall 0.908933801587302; singleton accuracy
0.936887921653972. Every discrepancy from the pipeline's saved report is exactly zero.

**Supporting counts:**
172,760 true pairs; 165,465 retrieved true pairs; 158,823 predicted pairs; 156,579
TP; 2,244 FP; 16,181 FN. Rebuilt labels disagree with zero saved labels, and there
are zero duplicate validation candidate pairs.

**Artifacts:**
`analysis/independent_exp003_audit.py`,
`analysis/independent_exp003_audit.json`, and
`analysis/independent_exp003_audit.md`.

### AUDIT-002 — Validation Protocol and Blocking Generalization

**Role:** Audit  
**Date:** 2026-09-26  
**Status:** leakage found; reported numbers are correct but not untouched estimates

**Stage classifications:**
- S1 split: **SAFE**.
- Sampling before split: **SAFE**; the full split precedes dev sampling.
- Candidate generation for a fixed configuration: **SAFE** and label-free.
- Blocking configuration selection: **LEAKAGE**. Config A was selected on the same
  50,000 val-dev S1 labels used for final reporting (133 frontier configurations in
  the saved study).
- TF-IDF fitting: **SAFE** under the documented transductive protocol; it uses only
  the complete target text corpus without labels, identically at inference.
- Pair-feature generation: **SAFE**; labels are attached afterward.
- Context features: **SAFE**; they are within-S1/source, label-free, and train/serve
  consistent.
- Model training: **SAFE** relative to val-dev; only fit-dev S1s are used.
- Threshold tuning: **LEAKAGE for the headline score**. The same 50,000 S1s select
  threshold 0.72 and receive the final score. Threshold cross-fit is 0.954505701576,
  but it does not undo blocking-selection reuse.
- Final metric reporting: **LEAKAGE** as a final estimate, despite exact arithmetic.

**Exact S1 accounting:**
TOTAL_TRAIN_S1 2,206,821; full fit fold 1,765,458; full val fold 441,363;
FIT_DEV_S1 100,000 (89,990 booster fit + 10,010 early stopping);
THRESHOLD_TUNING_S1 50,000; FINAL_SCORED_S1 50,000; UNUSED_S1 2,056,821.
The tuning and final-scored S1 sets are identical.

The manifest is genuinely 80/20, but EXP-003 uses only 150,000 S1s (6.7971% of
training) in an effective 100k/50k development design. Calling the scored experiment
"80/20" without this qualification is misleading.

**Out-of-selection blocking check:**
On 100,000 fit-dev S1s not used in the blocking study: global recall
0.957620120120120; India 0.926248569104169; US 0.978628007771634; S2
0.957392405668268; S3 0.957833143317014; mean/median/P95 candidates
26.85907/27/34. This reproduces blocking behavior outside the selection sample but
does not make the final model metric independent.

**Validation decision:**
Create a locked audit subset from the 391,363 validation-fold S1s not in val-dev.
Freeze candidate configuration, model, and threshold before scoring it. Keep val-dev
as a tuning set and do not promote future experiments on repeated audit-set feedback.

### AUDIT-003 — Ownership Invariant and EXP-003 Error Budget

**Role:** Audit  
**Date:** 2026-09-26  
**Status:** completed

**Ownership invariant, measured over complete ground truth:**
TOTAL_MATCH_EDGES 7,638,365; UNIQUE_S2_S3_TARGET_IDS 7,638,365;
TARGET_IDS_LINKED_TO_MULTIPLE_S1 0; MAX_S1_PER_TARGET 1; duplicate IDs within a
ground-truth row 0.

**Test prediction collision correction:**
EXP-003 has 37,654 distinct target IDs assigned to multiple S1s and 46,809 assignments
in excess of one owner, involving 84,463 assignments and 57,444 S1s. At least 46,809
predicted pairs (0.852563%) must therefore be false under the measured invariant.
The ADVICE-002 phrase "46,809 distinct IDs" conflates distinct colliding targets
(37,654) with excess assignments (46,809); the false-pair lower bound remains 46,809.

**False-negative groups:**
- A, retrieved but score < 0.72: 8,886 (India 3,996; US 4,890).
- B, not retrieved: 7,295 (India 5,070; US 2,225).

Conservative non-exclusive signals for A: same-script typo/noise 5,047; missing one
address 2,397; numeric disagreement 1,974; severe name corruption 1,688; Indic/Latin
name mismatch 1,317. Scores are genuinely weak: 5,635 are below 0.50, only 1,234 are
in [0.65, 0.72), only 945 have a higher-scoring false neighbor, and only 224 have a
false neighbor above threshold.

For B, India dominates. India blocking misses include 2,858 Indic/Latin name
mismatches, 2,146 partial-address signals, 1,016 missing-address signals, and 925
address-reordering signals. US misses include 1,653/2,225 with one address missing,
exposing the lack of a searched name-only fallback. Transliteration was not assigned
as a separate category without an independent transliteration comparison.

**Counterfactual validation error budget:**
Current 0.954851540319; remove all current FP 0.966917244649 (+0.012065704330);
recover all retrieved true pairs 0.972596601622 (+0.017745061303); recover all
unretrieved true pairs 0.971831959595 (+0.016980419275); perfect classification
within current candidates 0.984574623460 (+0.029723083141).

### DEC-014 — Server-Scale Optimization Priority

**Role:** Audit  
**Date:** 2026-09-26  
**Status:** proposed

**Decision:**
Optimize **A, more S1 training data**, first after establishing the locked audit
score. Run a one-change scale ladder (100k -> 500k -> 1M fit S1s) with Config A,
feat-v1, LightGBM parameters, and tuning protocol fixed. Tune on val-dev and score a
frozen winner once on the locked audit S1s.

**WHY:**
The classifier-side candidate-oracle gap (+0.02972) exceeds the perfect-blocking-only
counterfactual gain (+0.01698), the baseline hit its 2,000-round cap, and 93.2029% of
training S1s were unused. The server's CPU/RAM directly enables this experiment; GPU
availability does not make embeddings the evidence-based first move.

**Next priorities:**
1. **C:** India cross-script/transliteration retrieval plus a capped exact/name-only
   fallback for weak or missing addresses.
2. **B:** globally cross-fitted target exclusivity. The structural collision lower
   bound makes it important, but unvalidated winner-takes-all can steal a target from
   its true lower-scoring S1.
3. **D/E:** LightGBM-capacity and embedding/neural experiments only after the data
   scale, targeted retrieval, and exclusivity baselines establish their gains.

**Open questions:**
- Should the locked audit protocol use one fixed 100k subset and reserve the remaining
  291,363 untouched val-fold S1s for a final gate, or use a predeclared multi-fold
  promotion rule?
- For target exclusivity, should assignment permit abstention/margin constraints
  rather than unconditional highest-score ownership when all competing scores are
  weak or close?

### DEC-015 — Server Environment and Reproducibility Baseline

**Role:** Pipeline
**Status:** accepted

**Context:**
The project moved from a Windows laptop (Python 3.10.0, 8 threads) to a shared Linux
server: AMD EPYC 7452 (2 × 32 cores, 128 threads), 251 GiB RAM, 2 × A100 40 GB,
126 GB `/dev/shm`, ≈1.3 TB free disk. Base Python here is 3.13 with none of the
pipeline packages. The pinned numpy 1.25.2 / scipy 1.9.3 have no 3.13 wheels.

**Options considered:**
- Upgrade the pins for Python 3.13 (changes numerics; breaks comparability).
- Reuse another existing conda environment (not ours; unknown contents).
- A dedicated Python 3.10 environment with `requirements.txt` unchanged.

**Decision:**
Conda env `ber310` (Python 3.10.20) with every pinned version installed unchanged.
Git initialised; baseline commit `d4f87ca` is the migrated EXP-003 state. Untracked
large artifacts (models, caches, submission) are pinned by sha256 in
`ARTIFACT_CHECKSUMS.sha256`. EXP-003-SERVER-CHECK is the same-machine reference.
Thread policy for new work: 32 threads for numba and LightGBM, never all 128.
Changing LightGBM's thread count changes float rounding, so the first model
experiment at 32 threads must also re-run the reference config at 32 threads.

**WHY:**
Identical package versions isolate machine effects. The benchmarks (DEC-017) show 64
threads give ≤4% more LightGBM speed and slower retrieval than 32.

**Evidence (EXP-003-SERVER-CHECK; `models/EXP-003-SERVER-CHECK/repro_check.json`,
`repro_rebuild.json`):**
26/26 unit tests pass. Normalized data (all 6 files, 24.2M records), the split
manifest, and all 4,028,051 candidate pairs × 57 columns are bitwise identical to the
laptop caches. Every validation metric is identical to EXP-003 in every reported
digit (macro F0.5 0.954851540319303 @ 0.72, cross-fitted 0.954505701576). LightGBM
scores differ only in float rounding: the first leaf difference is 9e-16 in tree 245.
It cascades into different late splits in 28 of 1,999 trees. Score max abs diff is
1.1e-3, and 99.93% of pairs differ by < 1e-6. 0 decisions change at t = 0.72, and 1
pair flips in the whole 0.05–0.95 grid (at 0.49). A second server run is bitwise
identical (model.txt and scores). AUDIT-001 independently reproduces the
metrics. Runtimes (server vs laptop): normalization 167 s (16 processes) vs ≈390 s;
candidates+features 226 s (16 threads) vs 503 s; train 152 s vs 424 s and train+score
166 s vs 496 s (8 LightGBM threads both).

**Risks / assumptions:**
Laptop LightGBM results cannot be matched bitwise (MSVC vs GCC build and/or Intel vs
AMD). Decisions near a threshold could flip across machines. The server is shared,
so runtimes vary with load (load average 1–6 during these runs).

**Next validation step:**
Re-baseline the reference config at 32 LightGBM threads alongside the first model
experiment.

### DEC-016 — Validation Protocol v2: FIT → DEV → Locked FINAL HOLDOUT

**Role:** Pipeline
**Status:** proposed (awaiting ADVICE-003; does not replace benchmark v1 yet)

**Context:**
The audit (this session, consistent with AUDIT-002) shows that val-dev
(50,000 S1) influenced:
- **Blocking:** yes. The EXP-001 frontier and the DEC-009 df-cap sweep used val-dev
  queries (the 30,080 US / 19,920 India val-dev S1s).
- **Feature choices:** no, not by val-dev scores. feat-v1 was designed from generic
  EDA samples that are not split-aware (first-N-row samples plus full-train audit
  statistics), and no feature ablation was run.
- **Model hyperparameters:** no; they were fixed a priori.
- **Early stopping:** no; it uses 10,010 fit-dev S1s chosen by entity hash.
- **Threshold:** yes.
- **Post-processing:** yes. Per-source thresholds were rejected on val-dev, and
  EXP-004A was screened on it.
- **Final reported score:** yes, on the same 50,000 S1s.

Measured optimism: 0.00035 from threshold selection (0.95485 vs cross-fitted
0.95451). Optimism from blocking selection is unmeasured. The audit's out-of-selection
check (fit-dev recall 0.95762 vs 0.95777) suggests it is small for recall.
Current use: TOTAL_TRAIN_S1 2,206,821; FIT_S1 100,000 (89,990 + 10,010 early
stopping); THRESHOLD_TUNING_S1 = FINAL_SCORING_S1 = the same 50,000;
UNUSED_S1 2,056,821 (1,665,458 fit fold + 391,363 val fold).

**Options considered:**
- A. Keep val-dev as the only benchmark.
- B. audit (AUDIT-002 / DEC-014 question): lock a 100k audit subset from the untouched
  val remainder and reserve the other 291,363 for a final gate.
- C. DEV = val-dev + DEV_EXT; one locked FINAL_HOLDOUT from the untouched val
  remainder.
- D. A multi-fold promotion rule.

**Decision (proposed, option C):**
- Keep the fold assignment and val-dev exactly as they are (seed-2026 manifest, bitwise
  verified). Every historical row stays comparable as "benchmark v1 (val-dev,
  tuning-reused)".
- Add a new manifest file, `split_seed2026_v2.parquet`, rather than changing the cached
  one. It adds a `role` column; all roles are by S1 entity and stratified with the
  existing strata:
  - FIT: the 1,765,458 fit-fold S1s. Early stopping uses the 10% entity hash of the FIT
    S1s used in a run.
  - DEV: val-dev 50,000 + DEV_EXT 191,363 = 241,363. Blocking, features,
    hyperparameters, thresholds and post-processing are chosen here.
  - FINAL_HOLDOUT: 200,000, seeded, drawn from the 391,363 untouched val-fold S1s.
- Holdout gate:
  - Scored only for a frozen model directory (config, threshold and post-processing
    fixed).
  - Every read is logged as an EXP row whatever the outcome.
  - A read is never used to choose between candidates, and there is at most one read
    per submission candidate.
- Every experiment reports DEV, plus val-dev v1 for continuity.
- Test-like density for target exclusivity: every train S1 needs a score from a model
  not trained on it. FIT S1s are scored out-of-fold (K-fold by S1), and DEV/HOLDOUT
  S1s by the FIT model. Exclusivity is applied over all S1s of a country and then
  measured on DEV (for tuning) and on HOLDOUT (for the final estimate).
- Corpus IDF fitted on all S2/S3 text, including holdout targets, stays allowed. It is
  label-free and identical at test time (DEC-001; AUDIT-002 SAFE).

**WHY:**
The per-S1 F0.5 SD is 0.131, so the macro-F0.5 SE is 0.00059 at 50k, 0.00027 at
241k and 0.00029 at 200k. Paired comparisons are far tighter (EXP-004A bootstrap
SD 0.000023). A single large locked holdout gives one clean final estimate, and a
larger DEV reduces selection noise and gives India more samples.

**Risks / assumptions:**
France is absent from every local set. The holdout comes only from the val fold (same
strata). Out-of-fold FIT scores come from models trained on 1 − 1/K of FIT, so they
are slightly weaker than full-FIT scores.

**Next validation step:**
After ADVICE-003, build manifest v2. Verify that folds and val-dev are unchanged, then
score DEV with the reference model.

### DEC-017 — Training-Scale Analysis and Split-Independent Pair Cache

**Role:** Pipeline
**Status:** proposed

**Context:**
EXP-003 trains on 100k of 1.77M fit S1s. Why:
- The laptop had 16 GB RAM with ≈2.4 GB free (DEC-006). The training loader holds
  ≈930 B/row (measured on the server: 2.32 GB RSS for 2.69M rows; three object ID
  columns), so 100k S1 is already ≈2.3 GB.
- Retrieval before DEC-013 took 1,416 s per 150k S1, or ≈6 h for all train S1s.
- The pair-cache signature includes the split subset sizes, so every size change
  regenerates all candidates.

**Measurements (server, `artifacts/benchmarks/{lgb,unit}_scaling.json`):**
- LightGBM, EXP-003 params, seconds per round at 8 / 16 / 32 / 64 threads:
  - 2.42M rows: 0.093 / 0.061 / 0.067 / 0.101.
  - 9.67M rows: 0.339 / 0.278 / 0.232 / 0.219.
  - 19.3M rows: 0.740 / 0.596 / 0.437 / 0.420.
  - That is ≈0.021 s per million rows per round at 32 threads.
- Candidates + features for the largest unit (US S3, 3.17M docs), total seconds at
  8 / 16 / 32 / 64 threads:
  - 90k queries: 63.7 / 50.4 / 52.6 / 54.4.
  - 360k queries: 143.1 / 104.7 / 91.5 / 106.7.
  - That is ≈40 s fixed per unit plus 0.144 ms per query at 32 threads.
  - The feature stage costs 5.8 µs/pair and does not scale with threads.

**Estimates (32 threads; per S1: 3.32 positives, 23.54 negatives; 65 B/row on disk;
`artifacts/benchmarks/scale_estimates.json`):**

| S1 | Pos pairs | Neg pairs | Float32 matrix | Loaded frame | Train peak RAM | Pair cache | Candidates | Features | LGB s/round | 2,000 rounds | 6,000 rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100k | 0.33M | 2.35M | 0.5 GB | 2.3 GB | 3.5 GB | 0.16 GB | 172 s | 16 s | 0.078 | 2.6 min | 7.8 min |
| 250k | 0.83M | 5.89M | 1.3 GB | 5.8 GB | 8.8 GB | 0.41 GB | 191 s | 39 s | 0.155 | 5.2 min | 15.5 min |
| 500k | 1.66M | 11.77M | 2.6 GB | 11.6 GB | 17.6 GB | 0.81 GB | 224 s | 78 s | 0.283 | 9.4 min | 28.3 min |
| 1M | 3.32M | 23.54M | 5.2 GB | 23.2 GB | 35.2 GB | 1.63 GB | 290 s | 157 s | 0.539 | 18.0 min | 53.9 min |
| 1,765,458 (full fit fold) | 5.86M | 41.56M | 9.2 GB | 41.0 GB | 62.2 GB | 2.87 GB | 390 s | 277 s | 0.932 | 31.1 min | 93.2 min |
| 2,206,821 (all train S1) | 7.32M | 51.95M | 11.5 GB | 51.2 GB | 77.7 GB | 3.59 GB | 448 s | 346 s | 1.159 | 38.6 min | 115.9 min |

**Main bottleneck:**
LightGBM training time per model experiment. It grows linearly with rows and stops
improving above 32 threads. EXP-003 already hit its 2,000-round cap, so full scale
probably needs more rounds (≥1.5 h per model). Secondary bottlenecks are loader RAM
(≈62 GB peak at the full fit fold; limits parallel runs) and the split-size-keyed
cache. Candidate generation is no longer a bottleneck: ≈15 min one-time and
≈3.6 GB of disk for all 2.2M train S1s.

**Decision (proposed):**
1. Build one split-independent pair cache for all 2,206,821 train S1s, keyed only by
   normalization + blocking + features. Every subset or protocol becomes a filter,
   which removes the `make_split_manifest` size pitfall. Candidates and features are
   per-query functions: IDF depends only on the corpus, and context features are
   within-S1. A unit test will assert that a subset's features equal its rows in the
   full cache.
2. Training loader: read only the feature, label and S1-hash columns, as float32
   (≈0.3 KB/row instead of ≈0.93).
3. Scale ladder, in agreement with DEC-014: 100k → 250k → 500k → 1M → full fit
   fold, one change per experiment, with the round cap changed only in its own
   experiment.
4. The GPU stays unused for now. LightGBM CUDA is an option only if CPU training
   becomes the binding constraint.

**Risks / assumptions:**
The row-scaling benchmark replicated the 2.4M rows. Real data at scale may grow
deeper trees or need more rounds. The feature-stage cost is flat in threads, so it
could be parallelised across units if it becomes large.

**Next validation step:**
Build the all-train cache and confirm that its val-dev rows are bitwise equal to
`b1ce91b4dd87`.

## Advice Needed (continued)

### ADVICE-003

**Asked by:** Pipeline

**Question:**
1. Which validation protocol v2 should we use (DEC-016)? The options are C (DEV
   241,363 = val-dev + 191,363; one locked 200k FINAL_HOLDOUT), the audit's B (100k locked
   audit set + 291,363 reserved), or D (multi-fold)?
2. EXP-004A is positive but tiny at val-dev density. Should realistic-density
   exclusivity validation use K-fold out-of-fold scoring of all FIT S1s (DEC-016) on
   the all-train cache (DEC-017), and with which K?
3. Order of work: the training-scale ladder (DEC-014) and cross-fitted
   exclusivity need the same all-train cache. Should the ladder run first?

**Evidence:**
- EXP-004A (val-dev, t = 0.72): macro F0.5 +0.000085, 95% CI [+0.000043,
  +0.000134]; India +0.000100; US +0.000076.
- 27 conflicting targets: highest-score ownership removed 22 false and 5 true pairs;
  19 S1s improved and 4 got worse.
- Test predictions: 37,654 colliding targets / 46,809 excess assignments (AUDIT-003),
  i.e. 0.853% of predicted pairs, vs 0.017% on val-dev (≈50×). The S1-to-corpus
  density ratio test vs val-dev is ≈36×.
- Full-fit-fold training costs ≈31 min per 2,000 rounds (DEC-017).

**Options:**
1. Protocol: A / B / C / D, as listed in DEC-016.
2. Exclusivity validation: K = 2, 3, 4 or 5; or val-fold-only density (441k S1,
   ADVICE-002 option C); or add margin/abstention variants (DEC-014 question).
3. Order: scale ladder first, exclusivity first, or both on the same infrastructure.

**Current leaning:**
1. Option C.
2. K = 4: each fold model trains on 1.32M S1s, ≈23 min per 2,000 rounds. Test plain
   highest-score ownership first, and margin variants as separate one-change
   experiments.
3. Build the all-train cache first (≈15 min), then the scale ladder, then cross-fitted
   exclusivity at the chosen scale.

**What will change depending on the answer:**
The manifest v2 split sizes, and the order and infrastructure of the next three
experiments.

**Resolution (2026-09-26, reviewer via user):** resolved by DEC-018 (protocol: the B
variant, LEGACY_DEV_V1 + AUDIT_V2 100k + FINAL_GATE_V2 291,363; the pipeline's option C is
not adopted), DEC-019 (order: all-S1 cache → scale ladder → 3-fold OOF exclusivity)
and DEC-020 (model-family shootout after the ladder).

### DEC-018 — Validation Protocol V2 (adopted)

**Role:** Pipeline (recording the reviewer resolution of ADVICE-003)
**Status:** accepted; supersedes the DEC-016 proposal

**Context:**
LEGACY_DEV_V1 (the 50,000 val-dev S1s) chose the blocking configuration and the
threshold, and it also carries the reported score. Its score is therefore affected by
**validation contamination / model-selection bias**. No label-feature leakage has
been found (AUDIT-002), and that term must not be used unless actual leakage is found.

**Options considered:**
DEC-016 options A–D. The reviewer resolution chose a locked 100k audit set plus a
sealed final gate.

**Decision:**
Roles, all by S1 entity. Folds and val-dev are unchanged from the seed-2026 v1
manifest (sha256 `71bbcc5c…`, verified on build):
- **FIT_POOL:** 1,765,458 S1 (fit fold). Used for training samples and early
  stopping.
- **LEGACY_DEV_V1:** 50,000 S1 (= val-dev). Used for routine experimentation and
  threshold tuning. It is no longer reported as an unbiased final validation.
- **AUDIT_V2:** 100,000 S1. Promotion evaluation only. Candidate generation, features,
  model and threshold must all be frozen before it is scored, and nothing is tuned
  on it.
- **FINAL_GATE_V2:** 291,363 S1. Sealed until near-final pipeline evaluation.
  `split.role_ids` raises `PermissionError` unless it is explicitly unlocked.

AUDIT_V2 and FINAL_GATE_V2 come from the 391,363 val-fold S1s outside val-dev. The
split is stratified by the existing strata (country × match-count band, where band 0
= singleton, × source-match pattern; 22 strata), with a largest-remainder quota and
seed [2026, 2]. FIT_POOL also has a nested training order `fit_rank`. Ranks 0–99,999
are exactly the historical fit-dev S1s (so a 100k run matches EXP-003's training
S1s), and the remaining fit-fold S1s follow in systematic stratified order. A sample
of size n is `fit_rank < n`, which gives 100k ⊂ 250k ⊂ 500k ⊂ 1M ⊂ full.

**Manifest files (immutable; rebuilding only verifies them):**
`manifests/split_v2_seed2026.parquet` (sha256
`972d5ca38deb904e6f3e871e42984cb65082baa42ec0a6b34833ceeacb869283`),
`.sha256`, and `.summary.json`.

**Evidence:**
Balance check (US share / singleton rate / mean true matches):

| Role | US share | Singleton rate | Mean true matches |
| --- | ---: | ---: | ---: |
| FIT_POOL | 0.5998 | 0.05585 | 3.4612 |
| LEGACY_DEV_V1 | 0.6016 | 0.05514 | 3.4552 |
| AUDIT_V2 | 0.5996 | 0.05594 | 3.4633 |
| FINAL_GATE_V2 | 0.5996 | 0.05594 | 3.4621 |

Ladder prefixes (US share / singleton rate):

| Prefix | US share | Singleton rate |
| --- | ---: | ---: |
| 100k | 0.5992 | 0.05562 |
| 250k | 0.5995 | 0.05578 |
| 500k–full | 0.5998 | 0.0558–0.0559 |

**WHY:**
- AUDIT_V2 gives an estimate free of selection bias for up to two frozen finalists
  per decision (SE ≈ 0.0004 unpaired).
- FINAL_GATE_V2 stays unused so it can support one near-final estimate.
- LEGACY_DEV_V1 keeps every historical row comparable.

**Risks / assumptions:**
- Repeated AUDIT_V2 reads would gradually introduce selection bias, so each read is
  logged as an EXP row.
- France is absent from every local set.
- Labels for FINAL_GATE_V2 S1s exist in the ground-truth file and the pair cache.
  Only the role guard keeps them sealed.

**Next validation step:**
EXP-005 ladder on LEGACY_DEV_V1, then AUDIT_V2 for at most 2 frozen finalists.

### DEC-019 — Order of Work, All-S1 Pair Cache and Training-Scale Ladder Protocol

**Role:** Pipeline (recording the reviewer resolution of ADVICE-003)
**Status:** accepted

**Context:**
DEC-014 (audit) and DEC-017 (pipeline) both put the scale ladder first. ADVICE-003
asked in what order to run the ladder and the exclusivity study.

**Options considered:**
Ladder first; exclusivity first; both together on shared infrastructure.

**Decision:**
**Order:**
1. Build the all-S1 candidate+feature cache.
2. Verify it against the EXP-003 cache.
3. Run the EXP-005 ladder.
4. Select the scale/model.
5. Run 3-fold OOF exclusivity.

The global uniqueness study does not run before step 5.

**All-S1 cache:**
- `src/pair_cache.py`, one cache for all 2,206,821 train S1s.
- The signature covers only the layout, normalization, blocking and feature
  versions; there is no split term.
- Training and evaluation samples are row filters. No per-scale caches are built.

**Ladder (`src/ladder.py`):**
- Rungs:
  - EXP-005A: 100k (= historical fit-dev S1s).
  - EXP-005B: 250k.
  - EXP-005C: 500k.
  - EXP-005D: 1M.
  - EXP-005E: full FIT_POOL, only if B–D justify it.
- All samples are nested.
- Held constant: norm-v1, Config A, feat-v1 (52 features), the LightGBM structural
  parameters of DEC-011, the threshold procedure of DEC-012, and the evaluation
  populations.
- Round cap 6,000 with early stopping (50 rounds; binary_logloss and AUC as before).
  Early stopping uses the 10% entity-hash subset of the current sample, the same
  policy at every scale.
- 32 LightGBM threads (DEC-015).
- Recorded per rung: best iteration, rounds run, train time and peak RAM (VmHWM).
- Evaluation: every rung on LEGACY_DEV_V1 with the threshold tuned there. Then at most
  2 frozen finalists on AUDIT_V2.

**Future uniqueness study (set now, not run):**
K = 3 OOF folds across FIT_POOL, so every S1 is scored by a model not trained on it.
Compare at least A (unconditional winner-takes-all) and B (margin-gated abstention).

**WHY:**
- The classifier gap (+0.0297 to the oracle) is larger than the blocking gap.
- EXP-003 hit its round cap.
- 93% of train S1s were unused.
- A shared cache removes duplicate caches and the split-size cache pitfall.

**Risks / assumptions:**
- Early-stopping sets grow with the sample, since the fraction is the same at every
  scale.
- Row order differs from the EXP-003 cache and bagging is order-sensitive, so a
  control rerun (EXP-005R: EXP-003 settings through the new path) measures this
  plumbing effect.

**Next validation step:**
Cache verification against `b1ce91b4dd87`, then EXP-005R and EXP-005A–D.

### DEC-020 — Model-Family Shootout Plan (future phase)

**Role:** Pipeline (recording the user/reviewer directive)
**Status:** accepted as plan; starts only after DEC-019 selects a training scale

**Context:**
The user and the reviewer want to know whether other model families or neural
representations add entity-level macro F0.5 over LightGBM. LightGBM remains the
reference, and the shootout does not replace the pipeline.

**Decision:**
**Shared protocol:**
Every track uses the same normalization, blocking, candidate pairs, features where
applicable, FIT sample, LEGACY_DEV_V1 threshold tuning, and AUDIT_V2 promotion rule.
FINAL_GATE_V2 stays sealed. Promotion is decided mainly on macro F0.5, not AUC or pair
accuracy. Macro precision/recall, singleton accuracy, India/US, cost, robustness and
error complementarity are also inspected.

**Tracks and IDs:**
- EXP-006A: LightGBM reference at the chosen scale.
- EXP-006B: XGBoost.
- EXP-006C: CatBoost.
- EXP-006D: MLP on the 52 features (class imbalance handled, early stopping,
  calibration checked, threshold tuned for macro F0.5).
- EXP-007A: pretrained text-embedding similarity features added to feat-v1 in
  LightGBM.
- EXP-007B: bi-encoder trained on hard negatives from our blocked candidates.
- EXP-007C: cross-encoder on blocked candidates only, starting with hard or uncertain
  pairs; inference cost is measured first.
- EXP-008: hybrid/ensemble only if errors are complementary; no blind averaging.

**Required error analysis:**
Every serious comparison reports LightGBM-correct/new-wrong, new-correct/
LightGBM-wrong, both-correct and both-wrong. These are broken down by India, Indic/
Latin mismatch, missing-address US pairs, retrieved-but-below-threshold true pairs and
collision cases.

**Licence rule (competition README, constraint 5):**
The final model must be MIT or Apache 2.0 licensed, with at most 8B parameters. Every
checkpoint is recorded with name, parameter count, licence, embedding dimension, GPU
time and cache size. Pretrained weights are model usage, not business lookup. No
external entity lookup or augmentation is allowed.

**GPU plan:**
GPU 0 for embeddings and the bi-encoder; GPU 1 for the MLP and cross-encoder. GPU work
never modifies the frozen classical baseline.

**Environment:**
New dependencies (xgboost, catboost, torch, sentence-transformers) go in a separate
conda environment cloned from `ber310`. The production environment and
`requirements.txt` stay unchanged unless a model is promoted.

**WHY:**
The tracks are ordered by cost and risk. Each answers both "is X better?" and "does X
know something LightGBM does not?".

**Risks / assumptions:**
- GPU availability on a shared server.
- Checkpoint licences must be verified per model.
- Neural tracks must reuse identical candidates, or the comparisons are not
  controlled.

**Next validation step:**
Start EXP-006A–D once the ladder's scale is selected.

**DEC-019 addendum — pre-declared rules (pipeline, 2026-09-26 02:40, written before
EXP-005C/D results existed; EXP-005R/A/B were known):**
- **EXP-005E (full FIT_POOL) runs** only if EXP-005D − EXP-005C ≥ +0.0005 macro F0.5
  on LEGACY_DEV_V1 and the paired S1 bootstrap 95% CI lower bound is > 0. Otherwise
  the ladder is taken to have flattened.
- **AUDIT_V2 finalists (at most 2):**
  - The best LEGACY_DEV_V1 rung by macro F0.5, plus EXP-005A (100k, the current
    production training scale). This measures DELTA_VS_100K on AUDIT_V2.
  - If EXP-005A is itself the best, the finalists are the two best rungs.
  - Thresholds stay those tuned on LEGACY_DEV_V1. Models and thresholds are frozen
    (sha256 recorded) before AUDIT_V2 is read.
- **Report-field correction:** in EXP-005R and EXP-005A, `training.rounds_run` and
  `hit_round_cap` in `report.json` were computed with a wrong rule. `lgb.train`
  returns the booster truncated to its best iteration, so both fields reflect
  best_iteration. The ladder summary recomputes both for every rung as
  best_iteration + 50 (capped) and best_iteration > cap − 50. The code was fixed from
  EXP-005B on.

**AUDIT_V2 freeze record (pipeline, 2026-09-26 05:03, written before AUDIT_V2 was read):**
Finalists follow the pre-declared DEC-019 rule: the best LEGACY_DEV_V1 rung, EXP-005E
(0.96081), plus the 100k reference EXP-005A (0.95540). Frozen:
- EXP-005A model.txt sha256 f4a5245a090e90562cb5b246d4204e0b2cf4614a881e1b05082f429ab5e13f9d, threshold=0.68.
- EXP-005E model.txt sha256 9b2c9f8728b1943f0450ccc3e1bfb532a426ae3e83452e5978e77093e74a98ac, threshold=0.66.

Blocking (Config A), features (feat-v1) and the pair cache (0e2d73f71daa) are
unchanged. Nothing is tuned on AUDIT_V2, and FINAL_GATE_V2 stays sealed.

### DEC-021 — Training Scale Selected: Full FIT_POOL (EXP-005E); Shootout Tracks A/B Outcome

**Role:** Pipeline
**Status:** accepted for the scale choice. The test submission is not yet regenerated
(user decision).

**Context:**
The EXP-005 ladder (DEC-019) and AUDIT_V2-001 are complete. Tracks A and B of the
DEC-020 shootout ran at 1M against EXP-005D.

**Options considered:**
- 100k (current production, EXP-003).
- 1M (cheaper, 24 GB, 47 min).
- Full FIT_POOL (40 GB, 81 min).

**Decision:**
The reference training scale is the **full FIT_POOL** (EXP-005E, LightGBM feat-v1,
t = 0.66). It is the promotion candidate for the next test submission.
**LightGBM stays the reference family.** XGBoost is tied at 1M (−0.00018, CI spans
0), and CatBoost (−0.0023) and the MLP (−0.0033) are worse standalone.

**WHY:**
- Macro F0.5 rises monotonically with training S1s on LEGACY_DEV_V1:
  - 100k: 0.95540.
  - 250k: 0.95812.
  - 500k: 0.95927.
  - 1M: 0.96024.
  - Full: 0.96081.
- Every step's paired CI excludes 0. India gains the most (+0.0075 vs +0.0041 US,
  100k → full).
- AUDIT_V2 confirms it with frozen models: +0.00587 [+0.00545, +0.00630] for full
  vs 100k.

**Evidence:**
- Tables: `artifacts/benchmarks/exp005_ladder.json`,
  `artifacts/benchmarks/exp006_shootout.json`.
- Audit: `models/AUDIT_V2-001/report.json`.
- Models: `models/EXP-005*/report.json`.

**Risks / assumptions:**
- Every rung from 500k up hit the 6,000-round cap at lr 0.05, so their capacity is
  capped. The gain from scale is a lower bound, and a higher cap or learning rate is a
  separate one-change experiment.
- The full-scale threshold (0.66) is lower than before, so singleton accuracy falls
  from 0.9456 at 1M to 0.9394 on LEGACY and to 0.9340 on AUDIT. France's score
  distribution is unknown.
- Test inference needs `inference.predict_test` to accept the all-S1 `pair_signature`
  metadata. The legacy check compares against the split-dependent candidate
  signature, so that is a small code change before submission.
- EXP-005E's train time overlapped ≈25 min with the GPU shootout runs.
- The MLP's errors are the most complementary (1,520 pairs only it gets right, and
  954 of the 6,936 true pairs LightGBM scores below threshold). That makes EXP-008
  (hybrid) worth testing; blind averaging is not.

**Next validation step:**
1. Decide (user/reviewer) whether to regenerate the test submission with EXP-005E.
2. Run the 3-fold OOF exclusivity study at full scale (DEC-019 step 5).
3. Continue the shootout Tracks C–F per DEC-020.
4. As a separate one-change experiment, raise the round cap or learning rate at full
   scale.

### AUDIT-004 — Validation V2, All-S1 Cache, and EXP-005 Scale-Ladder Verification

**Role:** Independent validation/audit
**Status:** complete; protocol and saved metrics verified

**Scope:**
Independent rebuild of the V2 manifest, all-S1 cache review and historical-row
comparison, EXP-005A–E experiment-control audit, independent scoring of every saved
LEGACY_DEV_V1 prediction matrix, and independent scoring of the two frozen AUDIT_V2
finalists. No production code or model artifact was changed. The future uniqueness
experiment was not run.

**Validation V2 result:**
- The saved manifest sha256 is
  `972d5ca38deb904e6f3e871e42984cb65082baa42ec0a6b34833ceeacb869283` and
  exactly equals a standalone deterministic rebuild from the checksum-verified V1
  manifest.
- Exact role counts: FIT_POOL 1,765,458; LEGACY_DEV_V1 50,000; AUDIT_V2
  100,000; FINAL_GATE_V2 291,363. All six pairwise overlaps are zero and their
  union is all 2,206,821 training S1 entities.
- LEGACY_DEV_V1 is exactly the historical `val_dev`. AUDIT_V2 plus FINAL_GATE_V2
  is exactly the 391,363 previously untouched validation S1s.
- `fit_rank` is unique and contiguous. Its first 100,000 S1s are exactly the
  historical `fit_dev`; 100k, 250k, 500k, 1M, and full FIT samples are truly nested.
- Country / singleton / mean-match counts:

| Role | India | US | Singletons | Mean true matches |
|---|---:|---:|---:|---:|
| FIT_POOL | 706,551 | 1,058,907 | 98,598 | 3.461170 |
| LEGACY_DEV_V1 | 19,920 | 30,080 | 2,757 | 3.455200 |
| AUDIT_V2 | 40,045 | 59,955 | 5,594 | 3.463280 |
| FINAL_GATE_V2 | 116,672 | 174,691 | 16,298 | 3.462097 |

- Source-pattern counts (both / none / S2-only / S3-only): FIT_POOL
  1,420,839 / 98,598 / 114,423 / 131,598; LEGACY_DEV_V1 40,096 / 2,757 /
  3,347 / 3,800; AUDIT_V2 80,516 / 5,594 / 6,454 / 7,436;
  FINAL_GATE_V2 234,596 / 16,298 / 18,805 / 21,664.
- Exact match-count and stratum distributions are retained in
  `analysis/validation_v2_exp005_audit.json`. The maximum AUDIT_V2 vs
  FINAL_GATE_V2 share difference is 0.0841 percentage points (the six-match
  category); country differs by only 0.00148 pp and source pattern by 0.000744 pp.
  No imbalance is large enough to affect comparison.

**All-S1 cache result:**
- Candidate and feature construction for one S1 is independent of which other S1s
  are selected: TF-IDF is fitted on the fixed target corpus, retrieval is per query,
  and context features are grouped within that S1's candidates.
- The cache is constructed for all S1s first; role/sample filtering occurs only in
  `load_pairs`. Ground-truth ownership is used only to append `label` after
  `iter_unit_pairs` has returned candidate IDs and feature values.
- All 4,028,051 historical EXP-003 rows reproduce exactly in the all-S1 cache:
  pair keys and all 56 compared non-fold columns have zero differences in each of
  India-S2, India-S3, US-S2, and US-S3.
- Signature `0e2d73f71daa` changes when blocking semantics, hash dimension,
  normalization version, cache layout, blocking-code version, or feature version
  changes. Query-block and corpus-shard sizes correctly do not change it because
  unit tests establish identical retrieval including ties.
- Residual control risk: code behavior is represented by manually maintained
  version constants rather than a source-code fingerprint. Config-level
  incompatibilities cannot silently mix, but an incompatible source edit without a
  version bump could reuse stale rows. Enforce version bumps or add a code checksum.

**EXP-005 control result:**
- Same pair signature, Config A blocking, 52 feat-v1 columns, LightGBM structural
  hyperparameters, 6,000-round cap, 50-round early stopping, threshold grid, and
  LEGACY_DEV_V1 population at every rung. No scientific confound was found; only
  training S1 scale changes meaningfully.
- Independently reconstructed booster-fit / early-stop S1 counts match every report:
  A 89,990 / 10,010; B 225,042 / 24,958; C 449,651 / 50,349;
  D 899,549 / 100,451; E 1,588,551 / 176,907.
- Saved LEGACY_DEV_V1 metrics independently recomputed from raw ground truth:

| Exp | Train S1 | Macro F0.5 | Macro P | Macro R | Pair P | Pair R | Singleton | India F0.5 | US F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 005A | 100,000 | 0.955395593 | 0.975050770 | 0.914518786 | 0.983626497 | 0.912798101 | 0.930721799 | 0.934986954 | 0.968910888 |
| 005B | 250,000 | 0.958123501 | 0.978092214 | 0.915430635 | 0.986940205 | 0.913359574 | 0.940152339 | 0.938742466 | 0.970958282 |
| 005C | 500,000 | 0.959267795 | 0.978462579 | 0.918233095 | 0.987140389 | 0.916213244 | 0.943779470 | 0.940050147 | 0.971994375 |
| 005D | 1,000,000 | 0.960238522 | 0.979148119 | 0.919617730 | 0.987756552 | 0.917625608 | 0.945593036 | 0.941062673 | 0.972937422 |
| 005E | 1,765,458 | 0.960807754 | 0.978446119 | 0.923459675 | 0.986584663 | 0.922036351 | 0.939426913 | 0.942437032 | 0.972973472 |

- Every independent-minus-pipeline discrepancy in the table is exactly 0.0.
  Candidate labels have zero mismatches and candidate pair keys are identical across
  all five models.

**Learning curve:**
- Macro F0.5 gains are +0.002727908 (100k to 250k), +0.001144294 (250k to
  500k), +0.000970728 (500k to 1M), and +0.000569232 (1M to full).
- Classification: clear diminishing returns, but not saturated. Every measured step
  remains positive. EXP-005C/D/E hit the 6,000-round cap, so this is not a pure
  asymptotic data-only curve and no unmeasured score is extrapolated.
- EXP-005E timing overlapped GPU work; its score comparison is valid, but its wall
  time must not be used as a clean scaling benchmark.

**AUDIT_V2 discipline and result:**
- Commit `8a319c2` froze exactly EXP-005A and EXP-005E, their thresholds, model
  hashes, pair signature, blocking, and features before either AUDIT prediction file
  was written. Only those two experiments have AUDIT_V2 predictions.
- Model hashes remain unchanged and frozen thresholds 0.68 / 0.66 equal metadata.
  The audit path does not tune thresholds or model parameters.
- Independent AUDIT_V2 macro F0.5: EXP-005A 0.954868684283; EXP-005E
  0.960735613910. Full-minus-100k gain is +0.005866929627 overall,
  +0.007659267098 India, and +0.004669795877 US. Every independently recomputed
  AUDIT metric differs from the pipeline by exactly 0.0.
- No retained artifact or inspected code path shows FINAL_GATE_V2 scoring or metric
  evaluation. Its rows necessarily exist in the common all-S1 feature cache by
  design. The gate is an API/procedural seal, not an OS access-control boundary.

**Verdict:**
Validation V2 is correct; the EXP-005 ladder is controlled; EXP-005A-E and frozen
AUDIT_V2 metrics are independently verified. The measured best scale is full
FIT_POOL. The best AUDIT_V2 evidence is 0.960735613910 macro F0.5, with the largest
gain in India. Preserve FINAL_GATE_V2 and do not spend it on model-family screening.

**Evidence:**
- `analysis/validation_v2_exp005_audit.py`
- `analysis/validation_v2_exp005_audit.json`
- `analysis/validation_v2_exp005_audit.md`
- `models/AUDIT_V2-001/report.json`
- `artifacts/benchmarks/exp005_ladder.json`

**Recommended next control:**
Apply the same population/candidate/threshold controls to the ongoing model shootout
and perform LightGBM-vs-neural disagreement analysis before considering an ensemble.
Separately, because full-scale LightGBM hit the cap, a one-change capacity experiment
may raise the round cap; it must not consume FINAL_GATE_V2.

### DEC-022 — EXP-005E Is the Verified Reference; Versioned Test Submissions

**Role:** Pipeline (recording the reviewer decision after AUDIT-004)
**Status:** accepted

**Context:**
AUDIT-004 independently reproduced EXP-005E (LEGACY_DEV_V1 0.960807754062,
AUDIT_V2 0.960735613910; 100k → full AUDIT gain +0.005866929627) with zero metric
discrepancies. FINAL_GATE_V2 remains untouched.

**Decision:**
- EXP-005E (full FIT_POOL, LightGBM feat-v1, t = 0.66) is the reference model.
- Test submissions are written to versioned directories (`output/<EXP-ID>/`) and
  never overwrite `output/matching_results.tsv` (EXP-003) unless explicitly asked.
- The EXP-005E submission uses the frozen norm-v1, Config A, feat-v1 and t = 0.66,
  with no exclusivity, neural features or other changes.
- Test-output distributions per country, including France, are diagnostics only. The
  threshold is not changed because France looks different.
- `inference.predict_test` gained `output_dir`, `check_ids` (validator `--check-ids`)
  and per-country count/score distributions. It accepts the all-S1 `pair_signature`
  (EXP-005 family) or the legacy `candidate_signature` (EXP-002/003). Scoring logic is
  unchanged.

**Next validation step:**
Validator PASS with `--check-ids`; comparison of test distributions with EXP-003.

### DEC-023 — EXP-005F Capacity-Only Experiment (pre-registered before results)

**Role:** Pipeline
**Status:** running

**Context:**
EXP-005C/D/E stopped at the 6,000-round cap (lr 0.05).

**Decision:**
EXP-005F is identical to EXP-005E (same FIT_POOL entities, candidates, 52 features,
LightGBM parameters, early-stopping population and patience, threshold protocol and
evaluation populations). The only change is the round cap, 6,000 → 10,000. A
logging-only callback now records the last completed round, so STOP_REASON
(early_stopping / round_cap) is measured rather than inferred. It was verified not to
change the model string.

**Pre-declared operational rules (written before any EXP-005F result):**
- **Improvement "positive and credible":** LEGACY_DEV_V1 Δ(005F − 005E) > 0 with the
  paired S1 bootstrap 95% CI lower bound > 0.
- **"Materially beyond 6,000":** best_iteration ≥ 7,000.
- **AUDIT_V2 is read only if:**
  - (1) the improvement is positive and credible; or
  - (2) best_iteration ≥ 7,000 and Δ ≥ 0 with pair recall higher and pair precision
    not lower.
- **Before an AUDIT_V2 read:** model hash, threshold and config are committed here.
  AUDIT_V2 is scored for EXP-005F only; the EXP-005E AUDIT_V2 predictions from
  AUDIT_V2-001 are reused for the paired comparison.
- **Interpretation:**
  - **A:** best_iteration < 6,500 and no credible Δ.
  - **B:** best_iteration ≥ 7,000 and Δ < +0.0003 or CI includes 0.
  - **C:** best_iteration ≥ 7,000 and Δ ≥ +0.0003 with CI lower bound > 0.
  - Best iteration in 6,500–6,999 is reported as marginal.

### DEC-024 — TODO / Risk: Code-Version Constants in Cache Signatures

**Role:** Pipeline (from AUDIT-004 and the reviewer instruction)
**Status:** open TODO; no cache redesign in EXP-005F

**Context:**
The pair-cache signatures (`pair_cache.pair_signature`, `experiment.candidate_signature`)
invalidate correctly on configuration changes. However, code behaviour is represented
only by manually maintained constants: `NORMALIZATION_VERSION` (config.py),
`BLOCKING_CODE_VERSION` and `FEATURE_VERSION` (experiment.py), and
`CACHE_LAYOUT_VERSION` (pair_cache.py). A source edit that changes normalization,
retrieval or feature values without bumping them would silently reuse stale cached
rows.

**Decision / TODO:**
1. Any change to `preprocessing.py`, `text_vectors.py`, `blocking.py`, `features.py`
   or `pairs.py` that can change a value must bump the matching constant in the same
   commit.
2. Before the next feature or blocking change (neural features, new channels), add a
   guard. Options: a source checksum of those modules stored in DONE.json and checked
   on reuse, or a unit test that recomputes a fixed sample and compares it with the
   cache.
3. audit review should check for this on every change touching those files.

**Risks:**
Until the guard exists, stale-cache reuse is prevented only by review discipline.

**AUDIT_V2 freeze record for EXP-005F (pipeline, 2026-09-26 10:03, written before AUDIT_V2 was read):**
- **Why AUDIT_V2 is read:** DEC-023 condition (1) holds. LEGACY_DEV_V1 Δ(005F − 005E)
  is +0.00072 with the 95% CI lower bound +0.00037 > 0.
- **Frozen:** EXP-005F model.txt sha256 103e8f924fe1494386bb5740538af4a9f586e3ae3797114acc42824be67c5fc2, threshold=0.71. The pair cache
  (0e2d73f71daa), Config A, feat-v1 and all LightGBM parameters except the cap
  (10,000) are identical to EXP-005E.
- **Procedure:** only EXP-005F is scored on AUDIT_V2. The paired comparison reuses the
  EXP-005E AUDIT_V2 predictions saved by AUDIT_V2-001. Nothing is retuned, and
  FINAL_GATE_V2 stays sealed.

### DEC-025 — EXP-005F Outcome: LightGBM Capacity Still Helps; EXP-005F Is the New Reference

**Role:** Pipeline
**Status:** accepted (new reference). No test submission for EXP-005F yet; that is a
user/reviewer decision.

**Context:**
DEC-023 pre-registered the capacity-only test and its interpretation rules.

**Evidence:**
- **Training:** EXP-005F best iteration 10,000; stop reason round_cap, measured by the
  recorder. Train time 8,008 s; peak RAM 40.3 GB.
- **LEGACY_DEV_V1:** 0.96153 at t = 0.71; Δ vs EXP-005E +0.00072, CI [+0.00037,
  +0.00106].
- **AUDIT_V2 (frozen):** 0.96146; Δ +0.00073, CI [+0.00051, +0.00095]; India +0.00124,
  US +0.00039.
- **Mechanism:** early-stopping logloss fell from 0.01523 to 0.01476. The tuned
  threshold rose from 0.66 to 0.71, pair precision and singleton accuracy rose, and
  pair recall fell slightly.

**Decision:**
- **Interpretation C** (best iteration ≫ 6,000 and F0.5 improves): LightGBM capacity
  is still useful.
- EXP-005F replaces EXP-005E as the reference model.
- Capacity is not yet exhausted, because the 10,000 cap was also hit.

**WHY:**
Both the tuning set and the unbiased audit set show the same credible gain.

**Risks / assumptions:**
- Training cost grows linearly with rounds (≈0.8 s/round at full scale on 32 threads).
- Part of the gain is expressed through the re-tuned threshold, which the protocol
  allows.
- AUDIT_V2 has now been read three times: 005A/005E, then 005F. Each read is logged,
  but the promotion sequence should stay short.
- The EXP-005E submission in `output/EXP-005E/` stays valid and validated. An EXP-005F
  submission would need a new test inference (≈22 min).

**Next validation step (user/reviewer decision):**
- (a) Submit EXP-005F.
- (b) Continue capacity as its own one-change experiment (e.g. cap 20,000, ≈4.5 h; or
  lr 0.05 → 0.1 with a 10,000 cap).
- (c) Start the neural phase (EXP-007A embedding features) against EXP-005F.
- (d) Run 3-fold OOF exclusivity with the EXP-005F configuration.

### DEC-026 — EXP-005F Reference, AUDIT_V2 Closed, Public-LB Shift Evidence, Track C (Embedding Features) Primary

**Role:** Pipeline (recording the user/reviewer decisions after EXP-005F)
**Status:** accepted

**Context:**
- EXP-005F is accepted as the reference: LEGACY_DEV_V1 0.96153, AUDIT_V2 0.96146,
  t = 0.71, best iteration 10,000 (round cap).
- **New evidence:** the EXP-003 submission scored ≈0.94 on the public leaderboard,
  against a local LEGACY macro F0.5 of 0.95485. The ≈0.015 gap is treated as evidence
  of meaningful distribution shift. The public leaderboard is not an optimisation
  target.

**Decision:**
- **Audit policy:** routine experiments are evaluated on LEGACY_DEV_V1 only.
  AUDIT_V2 is closed until the reviewer authorises a serious neural/hybrid finalist, and
  FINAL_GATE_V2 stays sealed.
- **Submission:** the EXP-005F test submission goes to `output/EXP-005F/` (t = 0.71;
  no exclusivity, neural features or France-specific changes). EXP-003 and EXP-005E
  outputs are kept.
- **Primary research track: C.** Embedding similarities are added to the 52 feat-v1
  features in LightGBM. Candidate generation and the model family are unchanged.
- **Generalisation:** methods likely to improve cross-country generalisation get
  priority, with multilingual models and generic normalisation only. No France-specific
  rules come from unlabelled test inspection.
- **Leave-one-country-out (LOCO) robustness check for every neural representation
  experiment:**
  - Train, early-stop and tune the threshold on one country's S1s only.
  - Score the other country's LEGACY_DEV_V1 S1s at the transferred threshold, and also
    report the target-tuned threshold as a diagnostic.
  - Compare classical and neural features under the identical protocol, in both
    directions (US → India, India → US).
- **Secondary:** EXP-005G (round cap 10,000 → 20,000, nothing else) runs on CPU and is
  evaluated on LEGACY_DEV_V1 only. Capacity experimentation stops if gains stay very
  small.

**Phase C0 — model selection and licence check:**
Licence taken from the model-card front matter at the pinned revision; none of the
three repositories ships a separate LICENSE file. Benchmark: 50k real S2/S3 records,
fp16, 1 × A100 (`artifacts/benchmarks/embed_bench_*.json`).

| Model (pinned revision) | Params | Licence | Dim | Max seq used (p99 tokens) | Peak GPU mem | Texts/s (name / addr / combined) |
|---|---:|---|---:|---|---:|---|
| intfloat/multilingual-e5-small @614241f6 | 117.7M | MIT | 384 | 128 (23 / 49 / 66; 0% truncated) | 1.1 GB | 10.3k / 13.9k / 9.2k |
| sentence-transformers/LaBSE @836121a0 | 471.5M | Apache-2.0 | 768 | 128 (18 / 44 / 58; 0%) | 2.4 GB | 10.9k / 9.4k / 7.0k |
| BAAI/bge-m3 (dense) @5617a9f6 | 567.8M | MIT | 1024 | 128 (20 / 46 / 63; 0%) | 3.3 GB | 6.9k / 5.9k / 3.6k |

- All three are multilingual, well under the 8B-parameter limit and MIT/Apache-2.0.
- e5 uses the "query: " prefix on both sides. The encoders see raw text (generic and
  script-preserving; no custom normalisation).
- They run in the separate `ber310-shootout` env (sentence-transformers 6.1.0,
  transformers 5.17.0, torch 2.11.0+cu128). Production pins are unchanged.

**Phase C1 — pilot design (fixed before results):**
- **Population:** the 250k nested FIT sample for training, LEGACY_DEV_V1 for
  evaluation, and exactly their all-S1-cache candidate pairs.
- **Records embedded:** 4,547,763 unique records (300,000 S1, 2,141,696 S2,
  2,106,067 S3) × 3 fields (name, address, "[NAME] … [ADDRESS] …"). Stored as
  L2-normalised float16 under `artifacts/cache/embeddings/<model-signature>/<field>/`.
- **Features per model (3):** name cosine, address cosine (NaN if either address is
  empty) and combined cosine. No other interactions.
- **Models:** baseline (52 features) and augmented (52 + 3), with identical LightGBM
  settings: the EXP-005F parameters, 10,000-round cap, 32 threads, and the same
  early-stopping entities. The threshold is tuned on LEGACY_DEV_V1 with DEC-012.
- **Comparison:** paired S1 bootstrap, segment analysis and pair-level disagreement
  (DEC-020 definitions), plus LOCO in both directions for the baseline and each model.
- **Promotion:** only a credible positive LEGACY_DEV_V1 improvement moves to full
  FIT_POOL scale. There are no AUDIT_V2 reads without the reviewer.

### DEC-027 — Track C Pilot Result: Embedding Similarities Add Information; bge-m3 Selected for Full Scale (C2)

**Role:** Pipeline
**Status:** accepted for C2 on LEGACY_DEV_V1 only. AUDIT_V2 stays closed until
The reviewer authorises it.

**Evidence (EXP-007A; `models/EXP-007A/*/report.json`, `segment_analysis.json`,
`loco/summary.json`, `model_pairwise.json`):**
- **Control:** the classical baseline reproduces EXP-005B bitwise.
- **Main result:** all three embedding models add credible macro F0.5 on the same
  250k-S1 pilot. Δ vs baseline:
  - e5-small: +0.0032.
  - bge-m3: +0.0042.
  - LaBSE: +0.0046.
  - All CIs are above 0.
- **By country:** gains concentrate in India (+0.006 to +0.010) against the US
  (+0.0008 to +0.0013).
- **Segments (bge-m3):**
  - Transliteration-like S1s (a true pair whose name scripts differ; LEGACY S1 names
    are all Latin): +0.0231 [+0.0204, +0.0260].
  - Cross-script pairs: 1,239 are right only with embeddings, 144 only without.
  - True matches the baseline scores below threshold: +0.0277.
  - Ambiguous neighbourhoods: +0.0248.
  - Singletons: +0.0145.
  - Same-script noise: +0.0024.
  - Missing-address S1s: −0.0013 [−0.0030, +0.0003] (n.s.). Embeddings do not fix
    missing addresses.
- **LOCO, transferred threshold, CI over target S1s:**

| Features | US→India | Δ | India→US | Δ |
|---|---:|---:|---:|---:|
| Classical | 0.82829 | — | 0.93033 | — |
| + e5-small | 0.83234 | +0.0040 | 0.92697 | −0.0034 |
| + bge-m3 | 0.83513 | **+0.0069** | 0.93374 | **+0.0034** |
| + LaBSE | 0.82949 | +0.0012 (n.s.) | 0.92724 | −0.0031 |

- **LOCO, target-tuned threshold (diagnostic):**
  - bge-m3: +0.0078 and +0.0027.
  - e5-small and LaBSE: +0.0040 / +0.0003 and +0.0009 / +0.0005. Their India→US
    losses at the transferred threshold are calibration shifts, not ranking losses.
- **Country specificity:** it is large in every configuration. US→India classical
  drops to 0.828 against 0.939 in-country.

**Decision:**
- Scale **bge-m3** to the full FIT_POOL (C2).
- **Selection rule:** among models with credible in-distribution gains, prefer the one
  whose LOCO deltas are positive in both directions.
  - bge-m3 is the only such model.
  - Its in-distribution gap to LaBSE (−0.00047, CI [−0.00097, +0.00002]) is not
    significant.
  - This follows the DEC-026 priority on cross-country generalisation after the ≈0.015
    public-leaderboard shift.

**C2 plan (fixed before results):**
- **Embeddings:** bge-m3, the same three fields, for all 2,206,821 train S1s plus every
  candidate target in the all-S1 cache. Reuse the 4.55M cached pilot records; name and
  address on GPU 0, combined on GPU 1.
- **Features:** 3 cosines for all 59,235,896 all-S1-cache pairs, stored per cache file
  in row order under
  `artifacts/cache/embedding_features/<bge-m3 sig>__0e2d73f71daa/full/`.
- **Model (EXP-007B-FULL):** EXP-005F plus the 3 bge-m3 cosines. Same FIT_POOL,
  early-stopping entities, parameters and 10,000 cap; threshold per DEC-012 on
  LEGACY_DEV_V1.
- **Comparison:** against EXP-005F with a paired S1 bootstrap, the same segment
  analysis and full-scale LOCO. There is no AUDIT_V2 read.

**Risks / assumptions:**
- Embedding cache size is about 75 GB for bge-m3 at train scale (float16, 3 fields).
- Test inference will also need test-record embeddings (≈11.7M records).
- Pilot gains at 250k may shrink at full scale, because classical scale gains overlap
  partly with what the embeddings fix.
- EXP-005G is running concurrently on CPU, so its runtime is contended (noted).

**Checkpoint (pipeline, 2026-09-26 18:40): paused on user instruction before any C2 training started.**
- **Complete and preserved:**
  - bge-m3 embeddings for all 12,114,656 train records × 3 fields (70 GB,
    `artifacts/cache/embeddings/bge-m3-d5541bb2f7`).
  - bge-m3 cosine features for all 59,235,896 all-S1-cache pairs, in 24 row-aligned
    files with a key-hash MANIFEST (865 MB).
  - The pilot embeddings for e5-small and LaBSE.
  - Every pilot and LOCO model.
  - EXP-005G.
  - The EXP-005F test submission.
- **Not started:** EXP-007B-FULL training, full-scale LOCO (the command exists), and
  test-record embeddings.
- **Running:** nothing.

## Hybrid Ensemble Architecture

Tracked component versions. Each change is its own EXP ID. This table is appended
whenever a component version changes.

| Date | RETRIEVAL_VERSION | NORMALIZATION_VERSION | FEATURE_VERSION | STAGE1_MODELS | STACKING_VERSION | GLOBAL_DECODER_VERSION | NEURAL_VERSION |
|---|---|---|---|---|---|---|---|
| 2026-09-26 (start) | ret-v1 = forward Config A, blk-v2 (26.8 cands/S1, recall 0.9578) | norm-v1 | feat-v1 (52) | LightGBM EXP-005F (full FIT, 10k rounds, t=0.71) | none | independent pair threshold (DEC-012) | bge-m3 cosines computed for all train pairs (DEC-027); not in the pipeline |
| 2026-09-26 (R1–R3) | **ret-v2** = Config A ∪ reverse c3a/name⊕addr @1 (cap 10/S1) ∪ fallback name-char3 @5 ∪ mapped c3a @5 (recall 0.98353, 39.8 cands/S1) — retrieval-level KEEP, model-level check pending | norm-v1 + **tmap-v1** (1,282 FIT-learned Indic→Latin token maps; used for the mapped channel) | feat-v1 | EXP-005F | none | DEC-012 | as above |
| 2026-09-26 (R4, C1) | ret-v2 **KEEP at model level** (R4b +0.0131) | norm-v1 + tmap-v1 | **feat-v2** = feat-v1 (52) + retrieval (15) + target competition (14) = 81 | LightGBM (ablation 250k: HYB-C1B 0.97332) | none | DEC-012 | as above |
| 2026-09-26 (D1, stacking, assignment) | ret-v2 | norm-v1 + tmap-v1 | feat-v2 (81); D1 hard-negative weighting REJECT | LightGBM + GPU XGBoost (3-fold OOF) | **stack-v1** = Stage-2 LightGBM on feat-v2 + 29 OOF collective features (ablation 0.97527) | independent threshold (global assignment rules B/C/D REJECT: no gain) | bge-m3 side features being built for ret-v2 |
| 2026-09-26 (neural) | ret-v2 | norm-v1 + tmap-v1 | **feat-v3** = feat-v2 (81) + bge-m3 name/addr/combined cosines (84) | LightGBM + GPU XGBoost (3-fold OOF) | **stack-n** (Stage-2 LightGBM, ablation 0.97687) | independent threshold t=0.68 | **bge-m3 dense @5617a9f6 (MIT, 568M)**, raw-text cosines |

### DEC-028 — Hybrid Ensemble Phase: Protocol, Ablation Scale and Idea Provenance

**Role:** Pipeline (recording the user/reviewer Top-50 hybrid-ensemble directive)
**Status:** accepted

**Context:**
- EXP-005F is the reference: LEGACY_DEV_V1 0.96153, AUDIT_V2 0.96146.
- The public leaderboard gap (≈0.94 for EXP-003) is evidence of distribution shift.
  It is not an optimisation target.
- Public top-50 appears to need ≈0.984. The blocking recall ceiling (0.9578; oracle
  macro F0.5 0.9846) is binding.

**Decision:**
- **Architecture:** a hybrid stacked ER system built as controlled ablations, one major
  component per EXP ID, in the prescribed order:
  1. R1 reverse retrieval.
  2. R2 name-only fallback.
  3. R3 learned token map.
  4. Retrieval union.
  5. C1 target-competition features.
  6. D1 density-matched hard negatives.
  7. Stage-1 LightGBM + XGBoost.
  8. 3-fold OOF predictions.
  9. Stage-2 features.
  10. Stage-2 LightGBM.
  11. Global assignment.
  12. Neural features.
  13. Cross-encoder only if needed.
- **Evaluation:** LEGACY_DEV_V1 only. AUDIT_V2 is closed and FINAL_GATE_V2 sealed.
  Each phase ends with KEEP / REJECT / NEEDS_MORE_EVIDENCE.
- **Retrieval experiments (R1–R3):** measured as candidate recall on LEGACY_DEV_V1 true
  pairs (labels used only for measurement). Every search is label-free and
  transductive over the same-country corpus, exactly as at test time.
- **Model-level ablations (C1, D1, stacking, decoding):** run at a fixed ablation scale,
  the 250k nested FIT sample (= EXP-005B / EXP-007A pilot sample). Settings: EXP-005F
  LightGBM parameters, 10,000 cap, 32 threads, identical early-stopping entities. Each
  gets a paired S1 bootstrap vs its own control at the same scale. Full-FIT runs are
  reserved for finalists (each costs about 2.5 h).
- **Learned normalisation (R3):** learned only from FIT_POOL ground-truth pairs. No
  external transliteration, lookup or geocoding.

**Idea provenance:** reverse (target→S1) retrieval, name-only fallback blocking,
learned token mapping, target-competition features, hard-negative mining, OOF stacking
and one-to-one assignment are standard record-linkage / ER techniques, also discussed
publicly. They are implemented independently here from our own code, with no external
code or data. Each must prove value in our ablations.

**Risks:**
- Ablation-scale gains may not transfer 1:1 to full scale.
- Retrieval unions change the candidate set, so every downstream feature, including
  the within-S1 context features, is recomputed, and pair features need a new cache
  version (DEC-024 applies).

### DEC-029 — Phase 1 Retrieval Ensemble: EXP-R1 Reverse, EXP-R2 Name-Only Fallback, EXP-R3 Learned Token Map → ret-v2

**Role:** Pipeline
**Status:**
- R1, R2 and R3 are **KEEP** at the retrieval level.
- ret-v2 (union U4) is chosen, pending the model-level check (EXP-R4).

**Context (miss analysis, LEGACY_DEV_V1, forward Config A):** 7,295 of 172,760 true
pairs are missed (recall 0.95777).
- Target address empty: 36.6% of misses; recall 0.648 on such pairs. S1 addresses
  are never empty.
- Target name non-Latin: 40.6% of misses, all India; recall 0.761.
- The remaining misses are Latin-script same-address cases.

**What changed (all label-free, transductive, test-identical; `src/retrieval_v2.py`,
`artifacts/cache/retrieval_v2/ret-v2a/`):**
- **R1 reverse:** every train S2/S3 record searches all train S1 of its country with 5
  channels (IDF on the S1 corpus); top-10 rows and scores are kept.
  - 10.3M targets processed in ≈9 min.
  - Reverse "hub" S1s receive up to 54k inbound proposals. A per-S1 cap (top-M
    reverse candidates by reverse score) is required.
- **R2 fallback:** name-only forward search (name char-3 / name word) of every S1 over
  targets with ≤ 2 address tokens (345k targets).
- **R3 learned token map (tmap-v1):**
  - 1,282 non-Latin → Latin token mappings, e.g. गुजरात→gujarat,
    சொல்யூஷன்ஸ்→solutions, ਬਿਲਡਰਜ਼→builders.
  - Learned ONLY from FIT_POOL ground-truth pairs by positional alignment of
    equal-length names. 418,475 of 440,229 Indic-target pairs are aligned (95%).
  - Keep criteria: support ≥ 10, confidence ≥ 0.6, runner-up ≤ 0.5 × best. 29
    tokens rejected on confidence and 1 as ambiguous.
  - A first co-occurrence (non-positional) learner produced only 15 mappings: 1,286
    tokens were rejected as ambiguous, and was replaced.
  - Applied to non-Latin-name targets (753k India S2/S3); forward search over the
    rewritten names.

**Evidence (recall on 172,760 LEGACY true pairs; `evaluation_legacy.json`):**

| Configuration | Recall | Candidates/S1 (p95 / max) | Missed | India | US | Indic-name | Addr empty/short |
|---|---:|---|---:|---:|---:|---:|---:|
| Forward only (ret-v1) | 0.95777 | 26.84 (34 / 40) | 7,295 | 0.9262 | 0.9786 | 0.7612 | 0.6483 |
| Reverse only, all 5 channels @1 | 0.94742 | 10.82 (23 / 40,923) | 9,084 | 0.9054 | 0.9752 | 0.7002 | 0.5764 |
| + reverse char3⊕addr @1 | 0.96353 | 27.20 (34 / 1,718) | 6,301 | 0.9341 | 0.9830 | 0.7804 | 0.7053 |
| + reverse char3⊕addr @3 | 0.96747 | 32.56 | 5,620 | 0.9401 | 0.9856 | 0.7977 | 0.7435 |
| + reverse all 5 @10 | 0.97542 | 136.9 | 4,247 | 0.9518 | 0.9910 | 0.8248 | 0.8182 |
| + fallback name char-3 @3 (R2 alone) | 0.96695 | 32.39 | 5,710 | 0.9358 | 0.9876 | 0.7613 | 0.8570 |
| + mapped char3⊕addr @3 (R3 alone) | 0.96873 | 28.49 | 5,402 | 0.9538 | 0.9786 | 0.9138 | 0.6485 |
| + mapped char3⊕addr @5 | 0.96980 | 30.00 | 5,218 | 0.9565 | 0.9786 | 0.9287 | 0.6485 |
| U1: + rev c3a@1 (cap 10) + fb@3 + mp@3 | 0.98024 | 34.21 (43 / 54) | 3,413 | 0.9663 | 0.9895 | 0.9164 | 0.8641 |
| **U4: + rev c3a@1 + name⊕addr@1 (cap 10) + fb@5 + mp@5** | **0.98353** | **39.82 (50 / 61)** | **2,846** | **0.9710** | **0.9918** | **0.9299** | **0.8944** |
| U9: + rev both @10 (cap 20) + fb@10 + mp@10 | 0.98488 | 60.68 (79 / 98) | 2,612 | 0.9739 | 0.9922 | 0.9412 | 0.9217 |

- **Incremental value of each family:**
  - R1 has the best recall per candidate: +0.58 pp for +0.36 candidates/S1.
  - R2 fixes address-less targets: 0.648 → 0.857 at @3.
  - R3 fixes Indic names: 0.761 → 0.914 at @3; India recall 0.926 → 0.954.
- **S2/S3 recall** at U4: both rise from about 0.958 to about 0.983 (per-row values in
  `evaluation_legacy.json`).

**Decision:**
- **RETRIEVAL_VERSION ret-v2** = forward Config A ∪ reverse {char3⊕addr, name⊕addr
  word} at rank 1, capped at 10 reverse candidates per S1 by reverse score ∪ fallback
  name char-3 top-5 over ≤2-token-address targets ∪ tmap-v1 mapped char3⊕addr top-5.
- Missed true pairs fall by 61% (7,295 → 2,846) for +48% candidates (26.8 → 39.8 per
  S1).
- U9 adds only +0.13 pp for another +21 candidates/S1, so it is rejected.
- **Retrieval features for each pair:** reverse rank and score per channel, reverse
  top-1/top-3 flags, the reverse top-1 − top-2 score margin of the target, fallback
  rank/score, mapped rank/score, and provenance flags.

**Risks:**
- Recall gains need not translate into macro F0.5, since more candidates bring more
  false-positive opportunities. The next step (EXP-R4) is a model-level check at
  ablation scale: ret-v1 control vs ret-v2 candidates, same model.
- The reverse cap depends on S1-population density, which is similar at test (1.73M
  test S1 vs 2.2M train S1).
- The token map covers vocabulary seen in FIT. Unseen tokens stay unmapped. France has
  no Indic text.

### DEC-030 — EXP-R4 (ret-v2 at model level) and EXP-C1 (Target-Competition Features): Both KEEP

**Role:** Pipeline
**Status:** accepted at ablation scale (250k FIT, LEGACY_DEV_V1). Full scale is
pending.

**Evidence (paired S1 bootstrap, 10,000 reps; `models/HYB/*/report.json`,
`models/HYB/comparisons.jsonl`):**

| Model | Candidates | Features | LEGACY macro F0.5 | Δ (95% CI) |
|---|---|---|---:|---|
| Control (EXP-007A/baseline) | ret-v1 | 52 | 0.95812 | — |
| R4a | ret-v2 | 52 | 0.96173 | +0.00360 [+0.00293, +0.00427] vs control |
| R4b | ret-v2 | 52 + 15 retrieval | 0.97123 | +0.01310 [+0.01224, +0.01396] vs control |
| C1B | ret-v2 | + 14 competition | 0.97332 | +0.00209 [+0.00161, +0.00259] vs R4b |

- For reference, full-FIT EXP-005F scores 0.96153 and EXP-005G 0.96193. At 250k
  scale, C1B is +0.0118 above the full-FIT classical reference.
- **Candidate recall on LEGACY true pairs:** 0.9578 → 0.9836.
- **R4b vs control:**
  - Pair precision 0.9869 → 0.9925 and pair recall 0.9134 → 0.9367. The retrieval
    features raise both.
  - The reverse rank (is this S1 the target's own best match?) carries a one-to-one
    ownership signal the forward-only features lacked.
- **C1B:** gains concentrate in India (+0.0037). The lower tuned threshold (0.75 →
  0.70) trades singleton accuracy for recall.

**Decision:**
- ret-v2 + retrieval features: **KEEP**.
- Target-competition features: **KEEP**.
- The FEATURE_VERSION becomes feat-v2 = feat-v1 (52) + retrieval (15) + competition
  (14) = 81 features.

**Risks:**
- Competition features are transductive over the S1 population. Test density (1.73M
  test S1, ≈9.97M targets) is similar to train (2.2M / 10.3M), so they are computed
  over all test S1 at inference.
- Feature values depend on the S1 population size, so the test-time density shift is
  small but real.
- Gains measured at 250k may shrink at full scale.
- Thresholds were tuned on LEGACY_DEV_V1, where model-selection bias applies.

**Next validation step:** EXP-D1 (hard-negative density), then Stage-1 LightGBM +
XGBoost and 3-fold OOF.

### DEC-031 — EXP-D1 Hard-Negative Density: REJECT; Stacking Protocol (Phases 4–7)

**Role:** Pipeline
**Status:** D1 rejected. The stacking protocol is accepted and running.

**D1 evidence:**
- Up-weighting label-free-defined hard negatives ×2 / ×4 (1.06M of 1.9M LEGACY pairs
  have an ambiguous target) changes macro F0.5 by +0.00025 [−0.00007, +0.00057] and
  +0.00015 [−0.00020, +0.00051].
- The tuned threshold moves 0.70 → 0.61 → 0.50, so the weights mostly recalibrate
  scores.
- The false-positive rate among predicted ambiguous-target pairs is 6.55% (C1B), 6.44%
  (×2) and 7.47% (×4).
- Training negatives are already the real hard candidate neighbourhoods (no random
  negatives). Density matching adds no measurable precision, so it is **rejected**,
  not kept "because others use it".
- The public-leaderboard gap is more plausibly explained by country shift (France)
  than by distractor density: test S1 density (1.73M) is lower than train (2.2M).

**Stacking protocol (Phases 4–7, ablation scale; `src/stacking.py`):**
- **Stage-1:**
  - LightGBM (the C1B configuration, feat-v2) and GPU XGBoost (EXP-006B parameters,
    10,000 cap, early stopping 50).
  - Same 250k S1 sample, candidates and features. CatBoost and the MLP are not
    included, as instructed.
- **OOF:**
  - The 250k sample is split into 3 S1-entity folds (hash seed 2125). Fold models
    trained on the other two folds give every sample S1 an out-of-fold score.
  - Every other S1 is scored by the full-sample model, which never trained on it:
    FIT remainder, LEGACY_DEV_V1, and AUDIT/FINAL_GATE S1s as unlabelled
    competitors only (never evaluated).
  - So every one of the 88M pairs has an out-of-sample Stage-1 score. Target-level
    features and global assignment need this, because a core S1's targets are shared
    with S1s across the whole population (70M pairs share a core target).
- **Stage-2 features:**
  - p_lgb, p_xgb, and their difference, mean, min and max.
  - Per target: best, second and margin (LightGBM / XGBoost / mean), rank, gap, and
    the count ≥ 0.5.
  - Per S1: best, second, margin, gap, rank, counts ≥ 0.5/0.8/0.95, sibling maximum,
    mean sibling confidence, and confident-source diversity (S2 and S3).
- **Stage-2 LightGBM:**
  - Features: feat-v2 plus Stage-2 features, trained only on the OOF-derived rows of
    the sample.
  - It is cross-fitted the same way (3 fold models plus a full-sample model), so every
    pair has an out-of-sample Stage-2 score for Phase 8.
- **Evaluation:** Stage-1 LightGBM (C1B), Stage-1 XGBoost, the Stage-1 mean and Stage-2
  on LEGACY_DEV_V1, with a paired bootstrap and pair-level disagreement.

### DEC-032 — Phases 4–8 Results: Stage-1 Ensemble, OOF Stacking KEEP; Global Assignment REJECT

**Role:** Pipeline
**Status:** accepted at ablation scale.

**Evidence (LEGACY_DEV_V1, 250k ablation scale; `models/HYB/STACK/evaluation.json`,
`assignment_p_stage2.json`):**

| Stage | Model | Macro F0.5 |
|---|---|---:|
| Stage-1 | LightGBM (C1B) | 0.97332 |
| Stage-1 | XGBoost | 0.97353 |
| Stage-1 | Mean of LightGBM and XGBoost | 0.97361 |
| Stage-2 | Stacked LightGBM | **0.97527** |

- **Stage-2 vs Stage-1 LightGBM:** +0.00195 [+0.00148, +0.00244].
- **XGBoost vs LightGBM:** almost no complementarity. Score correlation is 0.9994, and
  the gain is +0.0002, not significant.
- **What Stage-2 fixes:** mostly singletons (+0.0171) and missed true matches (1,192
  false negatives recovered vs 353 false positives removed). The OOF target- and
  S1-level probability features let it trust a candidate that is clearly its
  target's best owner.
- **Global assignment:**
  - With the Stage-2 score, collisions all but vanish without any post-processing: 82
    colliding targets across 88M train pairs at t = 0.71. The earlier EXP-003 test
    predictions had 37,654 colliding targets.
  - Winner-takes-all, margin-gated and confidence+margin rules change macro F0.5 by
    ≤ +0.00007, CI including 0.

**Decision:**
- Stage-1 LightGBM + XGBoost with 3-fold OOF → Stage-2 LightGBM: **KEEP**
  (STACKING_VERSION stack-v1).
- Global assignment as a separate decoder: **REJECT**. GLOBAL_DECODER_VERSION stays
  the independent threshold; the one-to-one structure is captured inside Stage-2.
- The planned 3-fold OOF exclusivity study (DEC-019 step 5) is superseded. Rules B, C
  and D were evaluated with fully out-of-sample scores for every competing S1 and
  showed no benefit.

**Risks / assumptions:**
- Stage-2 is trained on OOF Stage-1 scores from models that saw 2/3 of the sample, but
  applied (for non-sample S1s, as at test) to full-sample Stage-1 scores, which are
  slightly sharper. This is standard stacking practice; the LEGACY evaluation already
  reflects it.
- Full-FIT scale is not yet run. The test-time pipeline needs ret-v2 searches, the
  pair cache, competition features and both stages on test data.

### DEC-033 — Phase 12 Neural Features in the Hybrid Stack: KEEP; Current Best Pipeline; Next Steps

**Role:** Pipeline
**Status:**
- Neural features are **KEEP** at ablation scale.
- The full-scale build and test pipeline are pending user/reviewer approval.
- AUDIT_V2 is untouched and closed; FINAL_GATE_V2 is sealed.

**Evidence (LEGACY_DEV_V1, 250k ablation scale, paired S1 bootstrap):**

| Step | Δ (95% CI) | India | US | Other |
|---|---|---:|---:|---|
| bge-m3 cosines on feat-v2, Stage-1 (N1 vs C1B) | +0.00203 [+0.00157, +0.00249] | +0.0041 | +0.0007 | |
| Neural stack vs classical stack (stack-n 0.97687 vs stack-v1 0.97527) | +0.00159 [+0.00117, +0.00202] | +0.0030 | +0.0007 | |
| Neural stack vs EXP-005F (full FIT) | +0.01534 [+0.01444, +0.01625] | +0.0280 | +0.0070 | singleton +0.0268 |

- **LOCO on ret-v2 (transferred threshold):**
  - US→India: classical 0.85199, neural 0.90675, Δ **+0.05476** [+0.05213, +0.05738].
  - India→US: Δ −0.00390 [−0.00487, −0.00295]. With a target-tuned threshold it is
    −0.00052 (n.s.), so this is calibration, not ranking.
  - Neural features sharply reduce country-specificity when moving to a new
    script/language: the direction closest to the unseen-France situation.

**Cumulative ladder (ablation scale, LEGACY_DEV_V1):**

| Step | Macro F0.5 |
|---|---:|
| ret-v1 classical | 0.95812 |
| + ret-v2 candidates | 0.96173 |
| + retrieval features | 0.97123 |
| + competition features | 0.97332 |
| + neural (Stage-1) | 0.97535 |
| Stacked neural (Stage-2) | **0.97687** |

**Remaining error budget (classical stack-v1, LEGACY_DEV_V1; neural stack similar in
kind):**
- **Retrieved true pairs scored below threshold:** 6,097 pairs, +0.0129 if recovered.
  45% have an empty/short target address and 41% are in India.
- **False positives:** 1,152 pairs, +0.0060 if removed; US 590 / India 562.
- **Unretrieved true pairs:** 2,829, a +0.0059 ceiling. 70% are India, 31% Indic names
  and 28% short addresses.

**Decision / next steps (not started; need approval):**
1. Train the best pipeline at full FIT scale (the scale ladder showed +0.005 from
   250k → full for classical). Stage-1 folds cover the whole FIT_POOL, so Stage-2 can
   use all of it.
2. Build the test-time path:
   - ret-v2 searches on test data (reverse over test S1, fallback, and tmap-v1 mapped);
   - the test pair cache;
   - competition features over all test S1;
   - bge-m3 embeddings for test records (≈11.7M records, ≈1.2 h on 2 GPUs, ≈70 GB);
   - Stage-1 full-sample models and Stage-2 on test;
   - a versioned submission plus the validator.
3. Ask the reviewer before opening AUDIT_V2 for this finalist.
4. The cross-encoder (Phase 13) stays deferred. The largest remaining budget is
   retrieved-but-missed pairs, especially with missing addresses.

**Risks:**
- Model-selection bias on LEGACY_DEV_V1: ≈12 hybrid ablation decisions were taken
  there.
- Full-scale and test-time behaviour are unverified.
- Competition features and Stage-2 collective features depend on S1-population density
  at test.
- XGBoost adds nothing detectable in Stage-1. It is kept for stacking only because the
  stack is the unit that was measured.

### DEC-034 — Correction: Classical Training-Scale Gain 250k → Full

**Role:** Pipeline (correction requested by user/reviewer)
**Status:** accepted

DEC-033 and the Phase-1 handoff said the classical scale ladder gained about +0.005
from 250k to full scale. **That is wrong.**
- **250k → full:** EXP-005B 0.95812 → EXP-005E 0.96081 = **+0.00269**, both at the
  6,000 cap. EXP-005F (full, 10,000 cap) reaches 0.96153, but that also includes the
  capacity change.
- **100k → full:** EXP-005A 0.95540 → EXP-005E 0.96081 = +0.00541. That is where the
  "~0.005" figure came from.

**Expectation for HYB-FULL-1:** the 250k → full gain of the hybrid stack is expected to
be of the order of +0.002–0.003, not +0.005. It must be measured, not assumed.

### DEC-035 — Phase-2 Step 1 (XGBoost Stacking Ablation) and Step 3 (ret-v3 Neural Retrieval)

**Role:** Pipeline
**Status:**
- XGBoost is **RETAINED** (borderline; see rationale).
- **ret-v3 is ADOPTED at retrieval level**; the model-level check is pending.

**Step 1 — XGBoost contribution to the neural stack:**
- Setup: 250k scale, LEGACY_DEV_V1, the existing OOF artifacts; no Stage-1 retraining.
- A: Stage-2 with only LightGBM-derived collective features (all 11 XGBoost-derived
  columns removed; S1/target aggregates computed on p_lgb) = **0.97662** (t = 0.69).
- B: the existing stack (LightGBM + XGBoost) = **0.97687**.
- **B − A = +0.00025**, 95% CI [−0.00005, +0.00056], P(Δ ≤ 0) = 0.05.
  - India +0.00012, US +0.00033, singleton −0.0029.
  - After Stage-2, B is uniquely correct on 478 pairs and A on 402 (net +76).
- The rule's DROP condition (Δ < +0.0002 and CI overlapping 0) is not met, and the
  RETAIN condition (credible ≥ +0.0002) is only borderline.
- **Retained** because the full-scale cost is small (GPU XGBoost folds ≈10 min each,
  running in parallel with the CPU-bound LightGBM folds) and the point estimate clears
  the bar. Flagged for re-check at full scale.
- `models/HYB/STACK_NL/xgb_ablation.json`.

**Step 3 — ret-v3 neural reverse retrieval:**
- **Method:** every train S2/S3 record searches all train S1s of its country by exact
  bge-m3 cosine (GPU matrix product + top-k; no ANN, no external service), with name
  and combined embeddings, keeping the top 8.
  - 54,080 not-yet-embedded records were embedded first.
  - Evaluated against the ACTUAL ret-v2 cache candidate set on LEGACY_DEV_V1
    (172,760 true pairs; ret-v2 recall 0.98362, 2,829 misses).
  - `src/retrieval_v3.py`, `artifacts/cache/retrieval_v2/ret-v2a/evaluation_v3_legacy.json`.
- **Results:**

| Addition to ret-v2 | Recall | Candidates/S1 (+added) | Max | Misses recovered (of 2,829) | India | Indic↔Latin | Addr missing |
|---|---:|---|---:|---:|---:|---:|---:|
| none | 0.98362 | 39.89 | 67 | 0 | 0.97109 | 0.93003 | 0.89506 |
| name @1 | 0.98545 | 41.74 (+1.85) | 1,476 | 315 | 0.97444 | 0.93519 | 0.91035 |
| name @3 | 0.98672 | 49.13 (+9.24) | 3,553 | 535 | 0.97680 | 0.94059 | 0.92024 |
| combined @1 | 0.98925 | 40.26 (+0.37) | 99 | 972 | 0.98277 | 0.96518 | 0.90125 |
| combined @3 | 0.99098 | 48.26 (+8.38) | 386 | 1,270 | 0.98632 | 0.97646 | 0.90732 |
| name @3 + combined @3 | 0.99198 | 57.11 (+17.22) | 3,553 | 1,444 | 0.98766 | 0.97880 | 0.92287 |
| name @8 + combined @8 | 0.99375 | 98.93 (+59.05) | 7,029 | 1,749 | 0.99092 | 0.98726 | 0.93487 |
| **ret-v3: combined @3 (cap 50/S1) + name @1 (cap 3/S1)** | **0.99109** | **47.94 (+8.06)** | **112** | **1,290** | **0.98651** | **0.97662** | **0.90956** |

- **Findings:**
  - Combined (name+address) embeddings are the efficient channel.
  - Name-only neural retrieval creates hub S1s (thousands of inbound candidates).
  - A tight per-S1 cap of 10 hurts recall, because it keeps the higher-scoring wrong
    candidates. A loose cap of 50 only trims hubs (max 386 → 112) for −0.00006 recall.
  - US recall reaches 0.99412. 1,539 true pairs remain unretrieved.
- **Decision:** RETRIEVAL_VERSION **ret-v3** = ret-v2 ∪ neural combined reverse top-3
  (≤50 per S1) ∪ neural name reverse top-1 (≤3 per S1).
  - This passes the ≥ 0.990 recall goal at +20% candidates.
  - New retrieval features: neural reverse rank and score (name and combined), the
    target's combined top-1 − top-2 margin, and a provenance flag.
- **Next:** build the ret-v3 all-S1 pair cache, then a model-level check at the 250k
  scale (as R4 did for ret-v2).

**Operational note:**
- The first full-scale Stage-1 launch ran four ≈85 GB processes plus a 51 GB embedding
  load, and the kernel OOM killer stopped LightGBM fold 1 and the neural search.
- A `pkill -f` also stopped the XGBoost process.
- No completed artifact was lost. The neural search was rerun with row-wise memory-
  mapped gathers. At most two full-scale Stage-1 processes run concurrently from now on.

### DEC-036 — Phase-2 Step 4: Address-Poor Specialist Features — REJECT

**Role:** Pipeline
**Status:** rejected. The code is kept in `src/address_features.py`; the side file is
`addrq`.

**Audit:** most requested signals already exist in feat-v2 or the neural features:
- target address missing (`addr_missing_d`);
- address token counts and lengths for both sides;
- name-similarity gaps within the S1 group;
- target-level name margin (`tgt_name_margin`, `tgt_best_name`);
- the name-only fallback rank/score for short-address targets;
- the bge-m3 name cosine.

**New features:**
- **Genuinely new:** name-only REVERSE evidence (reverse name char-3 / name word rank
  and score from the stored ret-v2a lists).
- **Explicit additions:** a generic address-poor flag (target address empty or ≤ 2
  tokens, or S1 address ≤ 2 tokens) and three name-reliance interactions active only
  when addresses are poor.
- 8 features in total, no country rule.

**Evidence (250k, LEGACY_DEV_V1, N1 vs N1 + addrq):**

| Segment | S1s | Δ (95% CI) |
|---|---:|---|
| Overall | 50,000 | −0.00009 [−0.00046, +0.00027] |
| Missing-address true matches | 6,351 | +0.00105 [+0.00019, +0.00191] |
| Short-address (1–2 token) true matches | 9 | 0 |
| India | 19,920 | −0.00041 [−0.00105, +0.00020] |
| US | 30,080 | +0.00012 [−0.00028, +0.00053] |
| Singletons | 2,757 | −0.0058 [−0.0102, −0.0018] |

- The tuned threshold fell to 0.67.
- The "empty/short target address" error bucket is essentially a missing-address
  bucket: addresses are either present in full or empty.

**Decision:** REJECT. There is no credible overall gain, and the singleton loss offsets
the small missing-address gain.

### DEC-037 — Phase-2 Step 5: Hard-Pair Cross-Encoder (bge-reranker-v2-m3) — Large Gain, KEEP Pending LOCO

**Role:** Pipeline
**Status:** KEEP at the 250k ablation scale. The LOCO robustness gate and full-scale
integration are pending.

**Model:**
- BAAI/bge-reranker-v2-m3 @953dc6f6. Licence: Apache-2.0 (model-card front matter).
- 567,755,777 parameters (XLM-R large backbone), no custom code.
- Rejected alternatives:
  - jina-reranker-v2-base-multilingual: CC-BY-NC-4.0.
  - gte-multilingual-reranker-base: Apache-2.0, but depends on external remote code.
  - mmarco-mMiniLMv2: Apache-2.0, custom code, weaker.
- Fine-tuned as a binary matcher (1 epoch, lr 2e-5, batch 32, max length 128, bf16) on
  FIT hard pairs only.
- Input: "[S1 NAME] … [S1 ADDRESS] …" / "[TARGET NAME] … [TARGET ADDRESS] …", raw text,
  no external data.

**Hard set (label-free selection):** out-of-fold Stage-1 mean p in [0.01, 0.99], OR a
target competitor margin < 0.1, OR a cross-script name / target address ≤ 2 tokens
(with p ≥ 0.005).
- Sample: 566,603 pairs (183,084 positive) of 9.98M.
- LEGACY_DEV_V1: 111,477 pairs of 1.99M.
- Outside the set the CE score is NaN.

**OOF:**
- The 3 S1 folds of the stack. Fold model f was trained on ≈375–380k pairs of the
  other folds (≈25 min per fold on one A100) and scored fold f.
- LEGACY scores are the mean of the 3 fold models.
- The 3 new Stage-2 features are ce_score, ce_vs_lgb (CE − OOF p_lgb) and ce_vs_stage2
  (CE − out-of-sample stack-n Stage-2 score).
- Everything else is identical to stack-n; one Stage-2 model on the 250k sample.

**Leakage check (text memorisation):**
- The CE reads raw text, so it could memorise training targets.
- On LEGACY hard pairs whose target never appeared in CE training (73,327 pairs), CE
  AUC is 0.9938 vs Stage-1 0.9780.
- On targets it did see (38,150), the advantage is smaller (0.834 vs 0.809).
- The 4,274 targets it saw as positives appear on LEGACY only as negatives and are
  scored low (mean CE 0.037).
- The gain is therefore not memorisation. At test every target is unseen, so this
  estimate is not inflated by it.
- OOF quality on 380k sample hard pairs: AUC 0.9878 vs Stage-1 mean 0.9742; log-loss
  0.127 vs 0.171; correlation 0.89.

**Result (LEGACY_DEV_V1, paired S1 bootstrap vs stack-n 0.97687):**
- **STACK-NCE 0.98635** @ t = 0.74 (cross-fitted 0.98632): **Δ +0.00948** [+0.00892,
  +0.01006].
- Pair precision 0.9984, pair recall 0.9644; macro precision 0.9950, macro recall
  0.9656; singletons 0.9906.
- India 0.98278 (+0.0115); US 0.98871 (+0.0082); singletons +0.0134.
- **Retrieved-but-missed true pairs** (stack-n: 5,488): 2,293 recovered, 134 lost.
- **False positives:** 1,143 → 259 (933 removed, 49 added).
- **Segments (S1 level):**
  - S1s with a retrieved true pair below the stack-n threshold (4,987 S1s): +0.0581
    [+0.0542, +0.0623].
  - Missing-address true matches (6,351): +0.0082 [+0.0071, +0.0095].
  - Indic↔Latin true matches (5,901): +0.0104 [+0.0089, +0.0118].
  - The "ambiguous target" segment definition caught only 4 S1s and is not reported.

**Decision:**
- KEEP the cross-encoder as a Stage-2 feature source, pending the Step 7 LOCO gate.
- **Full-scale plan:** CE OOF over the full FIT_POOL hard set (≈3.6M pairs), about
  4–5 h on 2 GPUs for 3 folds of fine-tuning plus scoring. Test inference only on test
  hard pairs.

**Risks:**
- Single seed, single epoch; no hyperparameter search.
- CE scores for LEGACY come from a fold-model average while training rows use
  single-fold OOF scores (standard stacking).
- The hard-set rule depends on Stage-1 scores, so at test it must use the test Stage-1
  scores.
- Compute cost at test: about 0.5–0.6M hard pairs per 250k S1 → ≈3.5–4M test hard
  pairs, ≈45 min of inference on 2 GPUs.

### DEC-038 — XGBoost DROPPED (Updated Rule); Cross-Encoder Passes the LOCO Robustness Gate

**Role:** Pipeline (applying the queued HYB-FULL-V3 rules)
**Status:** accepted

**XGBoost:**
- The updated rule reads: "retain only with credible evidence ≥ +0.0002; do not keep
  it merely because it is fast".
- Step 1 measured +0.00025 [−0.00005, +0.00056] (DEC-035), which is not credible, so
  **XGBoost is DROPPED**.
- HYB-FULL-1, launched under DEC-035, trained LightGBM folds only (the XGBoost folds
  had not started) and is completed as a LightGBM-only stack.
- HYB-FULL-V3 uses LightGBM only.

**Cross-encoder LOCO gate (Step 7):**
- Country-specific cross-encoders are fine-tuned only on source-country sample hard
  pairs: 3 folds each, OOF for source rows, fold mean for LEGACY.
- They are added as `ce_score` to the Stage-1 LOCO LightGBM (base + retrieval +
  competition + neural), with the same protocol as the DEC-033 LOCO.
- Delta CIs are over target-country S1s.

| Direction | Classical | Neural | Neural + CE | CE vs neural | CE vs classical |
|---|---:|---:|---:|---|---|
| US→India, transferred threshold | 0.85199 | 0.90675 | **0.93244** | **+0.02569** [+0.02309, +0.02833] | +0.08045 [+0.07704, +0.08383] |
| US→India, target-tuned | 0.86024 | 0.90818 | 0.93448 | +0.02630 [+0.02374, +0.02881] | +0.07424 |
| India→US, transferred threshold | 0.94126 | 0.93736 | **0.94111** | **+0.00374** [+0.00198, +0.00553] | −0.00016 [−0.00190, +0.00162] |
| India→US, target-tuned | 0.95235 | 0.95183 | 0.95562 | +0.00380 [+0.00219, +0.00536] | +0.00327 [+0.00168, +0.00484] |

- The cross-encoder improves robustness in both directions over the neural hybrid, and
  removes the neural calibration loss on India→US.
- **KEEP the cross-encoder**; it is included in HYB-FULL-V3.

**Also recorded:**
- The ret-v3 neural sides were rebuilt after 54,080 records were found missing address
  embeddings. The earlier embed-missing step covered name and combined only, and is now
  fixed.
- The full-scale LightGBM fold 1 relaunch used 24 threads (folds 0 and 2 used 21);
  this affects float rounding only.

### DEC-039 — HYB-FULL-1 Complete; Phase-2 Directive Closed; HYB-FULL-V3 Starts

**Role:** Pipeline
**Status:** accepted

**HYB-FULL-1 (Phase-2 Step 2):** full FIT_POOL, ret-v2, LightGBM-only stack.
- LEGACY_DEV_V1 **0.97978**:
  - vs 250k stack-n: +0.00291 [+0.00250, +0.00333].
  - vs EXP-005F: +0.01825 [+0.01738, +0.01913].
- The 250k → full gain of the stack (+0.0029) is consistent with the corrected
  classical scale gain (+0.0027, DEC-034).
- Stage-1 alone: 0.97781.
- Costs: 3 folds of 1.6–2.2 h each (21–24 threads; the first attempt at 3 concurrent
  folds hit the OOM killer), Stage-2 1.1 h at 104 GB peak (pandas loader).

**Phase-2 directive summary (Steps 1–8):**

| Step | Component | Result | Verdict |
|---|---|---|---|
| 1 | XGBoost | +0.00025 (not credible) | DROPPED (DEC-038) |
| 2 | HYB-FULL-1 | 0.97978 | done |
| 3 | ret-v3 | recall 0.99109 at retrieval level; +0.00302 at model level | KEEP (DEC-035) |
| 4 | Address-poor features | no gain | REJECT (DEC-036) |
| 5 | Hard-pair cross-encoder | +0.00948 at 250k (0.98635) | KEEP (DEC-037) |
| 6 | Calibration | not run separately | carried into HYB-FULL-V3 Phase 7 (entity-disjoint FIT calibration) |
| 7 | Cross-encoder LOCO gate | passed (DEC-038) | — |
| 8 | Internal target | 250k STACK-NCE 0.98635 already clears ≈0.983 on LEGACY | full-scale confirmation is HYB-FULL-V3 |

**HYB-FULL-V3 (queued directive) starts now.** Planned composition and why:

| Component | Status | Reason / source |
|---|---|---|
| ret-v3 (recall 0.99132) | IN | +0.0030 at model level |
| FIT-only token map tmap-v1 | IN | unchanged, learned on FIT only |
| 52 base + 21 ret-v3 retrieval + 14 competition + 3 bge-m3 features | IN | proven |
| Semantic target competition, retrieval agreement, cross-field features | pending | added only if a 250k ablation on ret-v3 shows credible gain |
| Address-quality interactions | OUT | rejected in DEC-036 |
| XGBoost | OUT | DEC-038 |
| Generic transliteration | OUT | never tested; the learned map is kept |
| Stage-1 LightGBM | IN | 3-fold S1 OOF, memory-lean loader (`src/stack_v3.py`) |
| Cross-encoder | IN | OOF, retrained on the ret-v3 hard set, weights saved for test |
| Stage-2 LightGBM | IN | 3-fold cross-fit |
| Isotonic / Platt calibration | to test | fitted on FIT OOF only |
| Expected-F0.5 decoder vs global threshold | to test | `src/decoder.py`, brute-force tested |
| Ownership check | to test | after decoding |
| LOCO | to run | robustness of the final architecture |

## HYB-FULL-V3

| Item | Value |
|---|---|
| NORMALIZATION_VERSION | norm-v1 + tmap-v1 (1,282 FIT-only Indic→Latin maps; used by the mapped retrieval channel) |
| RETRIEVAL_VERSION | **ret-v3** = ret-v2 ∪ bge-m3 neural reverse (combined top-3 ≤50/S1, name top-1 ≤3/S1); cache 36d0ed0845b2, 107.4M pairs |
| CANDIDATE_RECALL (LEGACY_DEV_V1) | **0.99132** (ret-v2 0.98362); 1,330 of 2,829 ret-v2 misses recovered, 0 lost, 1,499 remain; mean 48.6 / median 46 / p95 73 / max 159 cands per S1; India 0.9868, US 0.9943, Indic↔Latin 0.9769, missing address 0.9132 |
| FEATURE_VERSION | **feat-v3** = 52 base + 21 ret-v3 retrieval + 14 target competition + 3 bge-m3 cosines = **90**. Semantic competition, retrieval agreement and cross-field were tested and REJECTED (no credible gain; rows above); address-quality interactions were rejected earlier (DEC-036) |
| STAGE1_LGB_VERSION | LightGBM (DEC-011 params, 10k cap), 3-fold S1-level OOF over FIT_POOL, memory-lean loader; non-FIT S1 = mean of 3 fold models — running |
| STAGE1_XGB_VERSION | DROPPED (DEC-038) |
| OOF_VERSION / STAGE2_VERSION / CALIBRATION_VERSION / DECODER_VERSION | pending |
| LEGACY_DEV_SCORE / LOCO_RESULTS | pending |
| AUDIT_V2_STATUS | CLOSED (not touched) |
| FINAL_GATE_STATUS | SEALED |

### DEC-040 — Deadline Override: Test Inference for Frozen HYB-FULL-1 Approved by the User

**Role:** Pipeline
**Status:** accepted (user decision, 2026-09-27 ~09:10 IST)

**Context:**
- Submission deadline is around midnight 2026-09-27.
- HYB-FULL-V3 is expected to finish around 20:00–22:00. V3 test inference (ret-v3 on test,
  cross-encoder scoring of test hard pairs, 3-fold Stage-2) needs several more hours.
- The standing rule was "no test inference until the reviewer approves after LEGACY_DEV and LOCO review".

**Decision (user):** build test inference now for the frozen HYB-FULL-1 stack; attempt a V3 test pass
only if V3 finishes early enough and beats HYB-FULL-1; HYB-FULL-1 is the fallback.

**What is frozen and reused (no refitting on test):**

| Component | Source |
|---|---|
| Normalization | norm-v1 test records (as EXP-005F) |
| Retrieval | ret-v2: Config A forward ∪ reverse (test S1 population) ∪ name-only fallback ∪ tmap-v1 mapped. The train token map is reused and never re-learned |
| Features | feat-v1 (52) + 15 ret-v2 retrieval + 14 target competition (over test S1s) + 3 bge-m3 cosines |
| Stage-1 | mean of `models/HYB/STACK_FULL/lgb_fold{0,1,2}.txt` (as for every non-FIT train S1) |
| Stage-2 | `models/HYB/STACK_FULL/stage2_full.txt`; LightGBM-only collective features |
| Threshold | t = 0.71 (LEGACY_DEV_V1) |

**Implementation and output:**
- Code: `src/test_hybrid.py`. Train modules are unchanged; loaders and cache dirs are re-pointed
  to the test split.
- Test caches: `artifacts/cache/{retrieval_v2_test, pairs_test_v2}`.
- Output: `output/HYB-FULL-1/`. EXP-003, EXP-005E and EXP-005F are kept.

**Known risk:** the test set has France (259,452 S1, 15%), which is absent from train. The only
unseen-country evidence is the 250k hybrid LOCO (DEC-033/038). AUDIT_V2 remains closed and
FINAL_GATE_V2 sealed.

**Public leaderboard observation (SUB-EXP-005F, reported by the user 2026-09-27):**

| Submission | LEGACY_DEV_V1 | Public LB | Gap |
|---|---|---|---|
| EXP-003 | 0.95485 | ≈0.94 | ≈−0.015 |
| EXP-005F | 0.96153 | 0.949 | −0.0125 |

- The local gain of EXP-005F over EXP-003 (+0.0067) transferred to the public board
  (≈+0.009), so LEGACY ranking has predicted the public ranking so far.
- The public board still sits about 0.0125 below LEGACY, consistent with the unseen-country (France)
  share of test. No tuning is done against the public board.

### DEC-041 — HYB-FULL-V3 Complete: LEGACY 0.99014; Test Submission with Winner-Takes-All Ownership

**Role:** Pipeline
**Status:** accepted (test submission under DEC-040; review of the full V3 handoff still pending)

**Components (all FIT-only training; every LEGACY/test S1 scored by fold means):**

| Component | Result |
|---|---|
| Stage-1 LightGBM, 90 features, 3-fold OOF | best iter 6,305 / 6,084 / 6,342; 2.7 / 2.0 / 2.4 h (21 threads each) |
| Cross-encoder bge-reranker-v2-m3, 3 folds | 1M hard pairs per fold, 31,250 steps, ≈3,950 s each; 108,243 LEGACY hard pairs |
| Stage-2 LightGBM, 3-fold cross-fit (90 + 18 collective + 2 CE) | best iter 400 / 461 / 370 |
| Calibration (isotonic / Platt on 6M FIT OOF rows) | Brier raw 0.0010564, isotonic 0.0010565, Platt 0.0010568; no gain → **raw** |
| Expected-F0.5 decoder vs threshold | +0.00003 [−0.00011, +0.00018], n.s. → **global threshold t = 0.67** |
| Ownership (winner-takes-all) | LEGACY +0.00002 [0.00000, +0.00004]; train: 270 multi-claimed targets across 2.2M S1 |

**LEGACY_DEV_V1: 0.99014** (cross-fitted 0.9901).
- Precision / recall: macro 0.99653 / 0.97420; pair 0.99857 / 0.97311.
- By segment: singleton 0.99166, truth=1 0.96837, missing address 0.96019, Indic↔Latin 0.99077.
- By country: India 0.98949, US 0.99057.

Paired S1 bootstrap, 10k reps:

| Control | Δ | 95% CI |
|---|---|---|
| HYB-FULL-1 | **+0.01036** | [+0.00973, +0.01097] (3,412 better / 163 worse) |
| STACK-NCE (250k) | +0.00380 | [+0.00339, +0.00421] |
| stack-n (250k) | +0.01327 | [+0.01259, +0.01397] |
| EXP-005F | +0.02861 | [+0.02765, +0.02961] |

**LOCO** (source-only models on the 250k sample; target-country LEGACY S1s; threshold transferred from source):

| Direction | HYB-FULL-1 arch (neural_v2) | V3 classical | V3 + CE | V3+CE − HYB-FULL-1 arch |
|---|---|---|---|---|
| US → India | 0.90675 | 0.92289 | 0.94011 | +0.03336 [+0.03059, +0.03607] |
| India → US | 0.93736 | 0.94124 | 0.93718 | −0.00018 [−0.00183, +0.00149] |

- The expected-F decoder does not help transfer.
- India→US with CE over-predicts at the transferred threshold (precision 0.940; target-tuned t = 0.95).
- WTA on LOCO: US→India +0.00013 [+0.00006, +0.00021]; India→US 0.

**Test submission (DEC-040):**
- Pipeline: ret-v3 test cache (88,700,966 pairs, 51.2 per S1); CE on 4,384,168 test hard pairs (3 models, ≈48 min each); Stage-2 fold mean at t = 0.67.
- `output/HYB-FULL-V3/` (independent decode) had **1,931 targets claimed by >1 S1** (12,034 excess claims).
  - 98.5% of the claims come from France: same-name S1s at different street addresses all claim one
    target whose address is only the city (e.g. 111 × "Bordeaux Club SAS" → target "Bordeaux Club SAS, BORDEAUX").
  - No train target has two owners, so at least 12,034 of these claims are false.
- **Fix:** the generic, label-free winner-takes-all rule, non-negative on LEGACY and LOCO. It was adopted
  after seeing the unlabeled test prediction structure; this is disclosed here.
  - Output `output/HYB-FULL-V3-OWN/`, validator `--check-ids` PASS.
  - 5,856,684 edges, 3.38 matches per S1, empty 5.75%; France 3.39, India 3.37, US 3.39.
  - LEGACY V3 predicts 3.37 per S1.
  - vs HYB-FULL-1: 5,703,907 common edges, Jaccard 0.962.
  - matching_results.tsv sha256 2cf2e7b8ae3027da…
- **Recommended final submission: `output/HYB-FULL-V3-OWN/matching_results.tsv`**. HYB-FULL-1 is the fallback.

**HYB-FULL-V3 frozen (DEC-041).** Final versions filling the `## HYB-FULL-V3` table:

| Item | Value |
|---|---|
| OOF_VERSION | Stage-1 3-fold S1 OOF, FOLD_SEED 2125; non-FIT = mean of fold models |
| STAGE2_VERSION | 3-fold cross-fit LightGBM, 110 features (90 + 18 collective + ce_score, ce_vs_lgb) |
| CALIBRATION_VERSION | none (raw); isotonic / Platt fitted on FIT OOF, no gain |
| DECODER_VERSION | global threshold 0.67 + winner-takes-all target ownership (test) |
| LEGACY_DEV_SCORE | 0.99014 (cross-fitted 0.9901) |
| LOCO_RESULTS | US→India 0.94011, India→US 0.93718 (V3+CE, source threshold) |

sha256 (first 16 hex characters):

| Artifact | sha256 |
|---|---|
| stage1_lgb_fold0 / 1 / 2 | c3cde18361275bec / 427a2bcaa27ee647 / c34539278f8a5015 |
| CE model_fold0 / 1 / 2 (model.safetensors) | 86e9b1968626da15 / ac4651e49bd12142 / 2642cecea92f5cb3 |
| stage2_fold0 / 1 / 2 | d39d02f35136e96b / 8621abe72d4bca30 / ce2a5a8943d38917 |
| stage2_calibrators.pkl | 0264db0b2039d5bc |
| output/HYB-FULL-V3-OWN/matching_results.tsv | 2cf2e7b8ae3027da |
| output/HYB-FULL-1/matching_results.tsv | 289fd10bab39d42e |

Model binaries and CE weights (7.4 GB) are kept on the server and not in git.

### DEC-042 — HYB-FULL-V3.1 Domain-Robust Rescue: CE-Disagreement Gate + Drop-Contested Ownership (Post-Hoc, Frozen V3)

**Role:** Pipeline
**Status:** accepted (reviewer endgame directive, 2026-09-27 ~17:00 IST)

**Context:**
- HYB-FULL-V3-OWN scores **0.984** on the public LB (LEGACY 0.99014).
- The remaining problem is domain shift: France is 15% of test and unseen; LOCO ≈ 0.94.
- Scope: post-hoc, localized rules on the frozen V3 scores. No retraining, no AUDIT_V2, no FINAL_GATE_V2,
  no country-specific logic. Code: `src/robust_v31.py`; reports in `models/HYB-FULL-V3.1/`.

**V3.1-A — name-only retrieval rescue (diagnostic only; not built):**
- ret-v3 misses 1,499 of 172,760 LEGACY true pairs.
- Missing-address segment: 7,585 true pairs, recall 0.91325, 658 misses.

| bge-m3 name-only channel | New cands/S1 | Recovered | Missing-addr recall | Overall recall |
|---|---|---|---|---|
| S1 → address-poor targets @5 | 7.95 | 241 | 0.94502 | 0.99272 |
| S1 → address-poor targets @20 | 36.58 | 390 | 0.96467 | 0.99358 |
| address-poor target → S1 @8 (stored ret-v3 lists) | 0.63 | 148 | 0.93276 | 0.99218 |
| union @20 | 36.74 | 407 | 0.96691 | 0.99368 |

- No LEGACY S1 has an address-poor address, so an S1-side gate adds nothing.
- France is not address-poorer than train: 3.0% of test France targets have no address, vs 3.0–3.6% in train.
- Even if every recovered pair were accepted, the LEGACY ceiling is ≈ +0.0005.
- Scoring the new pairs needs a full train + test cache rebuild and Stage-1 re-prediction (> 4 h).
  **Deferred** under the 90-minute rule; `output/HYB-FULL-V3.1-R/` was not produced.

**V3.1-B — CE segment analysis:**
- Compared: CE system (V3 Stage-2) vs classical (V3 Stage-1 fold mean) on LEGACY; v3_ce vs v3_classical on LOCO.
- CE helps almost everywhere on LEGACY and US→India.
- On India→US the loss is concentrated where **CE accepts but classical rejects**: letting classical
  decide there gives +0.01647, while the reverse segment favors CE (−0.01197).
- So the asymmetric failure is CE **over-acceptance** under domain shift.
- Address-poor / ambiguous alpha-blend gates are small and inconsistent (e.g. addr_poor α=0.5:
  LEGACY −0.00015, LOCO +0.00142 / +0.00012) → not retained.

**V3.1-C — quality-conditioned threshold (generic cross-modal stratum):**
- Rule: where Stage-1 p < cut, Stage-2 must clear 0.67 + δ.
- 12-point grid (cut ∈ {0.2, 0.3, 0.5}, δ ∈ {0.1, 0.2, 0.25, 0.3}); selected **cut 0.5, δ 0.2** as the best
  LOCO mean with LEGACY loss ≤ 0.0003.

| cut 0.5, δ 0.2 | Δ | 95% CI | Precision | Recall |
|---|---|---|---|---|
| LEGACY | −0.00023 | [−0.00036, −0.00010] | 0.99667 | 0.97295 |
| US→India | +0.00346 | [+0.00242, +0.00446] | 0.96358 | 0.90763 |
| India→US | +0.00894 | [+0.00815, +0.00975] | 0.95160 | 0.94422 |

- ADDRESS_POOR / AMBIGUOUS threshold shifts: worst-case LOCO ≤ +0.0002 or negative → not retained.

**V3.1-D — ownership** (all 2.2M labeled train S1s; FIT = OOF Stage-2, LEGACY = fold mean):
- At t=0.67: 270 contested targets, 267 with a true owner among the claimants.
- Owner accuracy: Stage-2 63.3%, Stage-1 41.2%, Stage-2 + reverse / similarity-rank / address bonus 52.4%.
- Under F0.5 a wrong claim costs ≈ 2× a correct one, so WTA needs ≳70% accuracy.
- Summed S1-F vs independent decode:

| Rule | t = 0.67 | t = 0.5 | t = 0.3 |
|---|---|---|---|
| **drop all contested claims** | **+36.2** | **+653.9** | **+8,843** |
| WTA (Stage-2) | +29.6 | +389.4 | +5,242 |
| margin-gated WTA | at most drop-all | at most drop-all | at most drop-all |

- **Adopted: drop contested targets.** On LEGACY it is −0.000007 vs WTA (n.s., 3 S1).

**Combined V3.1-ROBUST** (gate cut 0.5 / δ 0.2, then drop-contested over the whole decoded population):

| | V3-OWN (submitted, public 0.984) | V3.1-ROBUST | Δ |
|---|---|---|---|
| LEGACY F0.5 | 0.99016 | 0.98991 | −0.00025 [−0.00038, −0.00012]; 36 S1 better / 217 worse |
| LEGACY macro precision / recall | 0.99656 / 0.97418 | 0.99668 / 0.97293 | |
| LOCO US→India | 0.94024 | 0.94362 | +0.00338 |
| LOCO India→US | 0.93718 | 0.94612 | +0.00894 |
| LEGACY S1 with a missing-address true target | 0.96024 | 0.95953 | −0.00071 |

- Address-poor diagnostic: only natural cases were evaluated; the synthetic address-removal stress test was not run (time).
- **Promotion criteria:**
  - LEGACY loss ≤ 0.0003 ✓; both LOCO directions improve, India→US materially ✓; precision up ✓.
  - Address-poor F improves on LOCO but not on LEGACY (mixed); missing-address recall is unchanged (A deferred).

**Test file** `output/HYB-FULL-V3.1-ROBUST/`: validator `--check-ids` **PASS**, sha256 88dd2eeb8bcd2749….
- Gate removed 24,908 pairs; drop-contested removed 562.
- 5,843,248 edges, 3.37 matches/S1, empty 5.77%.
- vs V3-OWN: 13,448 edges removed, 12 added.
  - France −0.70% of edges, India −0.12%, US −0.17%: the gate acts mostly on the unseen country, as LOCO predicted.
- The writer now uses `robust_v31.decode`. Regenerating V3-OWN through it is bit-identical (sha256 2cf2e7b8…).
- `output/HYB-FULL-V3-OWN/` is untouched.

### DEC-043 — HYB-FULL-V4 Dual Cross-Encoder + Direct-Evidence Specialist: MiniLM Rejected, Specialist Kept

**Role:** Pipeline
**Status:** accepted (reviewer V4 sprint directive, 2026-09-27 ~17:35 IST; V3.1-ROBUST public = **0.985**)

**Band:** the V3 CE hard-set rule, 4.45% of LEGACY pairs. It holds 199/240 V3 false positives and 3,057/3,146 false negatives.

**A — MiniLM second cross-encoder:**
- Model: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1, Apache-2.0, revision 1427fd652930e4ba29e8149678df786c240d8825.
- Training: V3 hard-set folds and text; 1M pairs per fold; 23 min per fold on an A100.
- Test scoring: 4,384,168 band pairs, about 20 min per model.
- Band AUC on FIT OOF: Stage-2 0.99199, direct 0.99231, BGE 0.9871, MiniLM 0.98369.

**B — direct-evidence specialist:**
- 30 direct features: address numbers, suffixes, unit-like tokens, unmatched name/address tokens with IDF, raw / alpha / no-digit / LCS agreement.
- 5 conflict flags, plus Stage-1, Stage-2 and BGE as inputs.
- 3-fold OOF LightGBM; best iterations 879 / 626 / 491.

**C — LR blends** (FIT OOF band only), LEGACY vs V3 at t = 0.67:

| Blend | F0.5 | Δ | 95% CI |
|---|---|---|---|
| Stage-2 + BGE | 0.99011 | −0.00003 | [−0.00017, +0.00011] |
| Stage-2 + MiniLM | 0.99013 | −0.00001 | [−0.00016, +0.00013] |
| Stage-2 + BGE + MiniLM | 0.99007 | −0.00007 | [−0.00018, +0.00004] |
| **Stage-2 + BGE + direct** | **0.99032** | **+0.00018** | [+0.00003, +0.00034] (FP fixed / new 31 / 33; FN fixed / new 138 / 34) |
| Full blend | 0.99027 | +0.00013 | [−0.00004, +0.00029] |

- **MiniLM is not complementary**, in-distribution or cross-domain (LOCO ≤ +0.0008, India→US −0.0007 with BGE). REJECTED.

**Error analysis:**
- 84% of V3's LEGACY false negatives are address-less targets; 97.6% belong to S1s that already have a true positive.
- Among rejected address-less candidates, sibling-name agreement does not separate true from false (6.2% precision at ≥ 90),
  because distinct same-name entities are common. This is inherent ambiguity; no collective fix was built.

### DEC-044 — France-Style Diagnostics; Accent-Folded CE (V3.2-FR, Tiny); V4-DIRECT-ROBUST Is the Best Candidate

**Role:** Pipeline
**Status:** accepted (reviewer France-style augmentation directive, 2026-09-27 ~19:15 IST)

**Style characterization** (unlabeled; `models/FRANCE-STYLE/style_stats.json`):
- Test India/US equal train India/US on every measured dimension.
- France differs materially:
  - Latin accents in 38–39% of records (vs 0–7%).
  - Hyphens in 83% of S1 records (region names).
  - Unseen legal forms (sarl, sas, eurl, sa, sasu, sci).
  - Shorter names.
  - Casing.
- France does not differ in missing-address rate (3.0%) or street-number position.
- norm-v1 already strips accents, hyphens and case for every lexical feature; only the CE and the embeddings see raw text.

**CE sensitivity probe** (V3 BGE fold 0, LEGACY band, base AUC 0.98742):

| Transform | AUC drop |
|---|---|
| Accents on target | 0.0071 |
| Target all caps | 0.0031 |
| Hyphens / region-first order | ≈ 0 |
| Legal-form drop | 0.0325 (identity-bearing in-domain; France rate not measurable without labels) |

**The prescribed augmentation + retraining was NOT run.**
- The measured nuisance can be removed at inference at no in-distribution cost.
- CE fine-tuning plus full re-scoring would not fit before the deadline.

**V3.2-FR** (generic Latin-diacritic folding of the CE input, both sides; `src/fr_fold.py`):

| Check | Δ | 95% CI |
|---|---|---|
| LEGACY Stage-2 recompute: folded − V3 | −0.0000016 | [−0.000013, +0.0000076] |
| Accent-noise stress test: V3 | −0.00217 | |
| Accent-noise stress test: folding | recovers +0.00216 | [+0.00188, +0.00246] |

- Test: 484,438 band pairs re-scored.
- `output/HYB-FULL-V3.2-FR/` changes only 2,096 edges vs V3.1-ROBUST (France −479 net); validator PASS, sha256 66061b9bc52d8ad7….
- Expected public effect is tiny.

**V4-DIRECT-ROBUST** = Stage-2 + BGE + direct LR blend in the band, then threshold 0.65, the V3.1 gate (+0.2 where Stage-1 < 0.5),
and drop-contested ownership.

| | V3.1-ROBUST (public 0.985) | V4-DIRECT-ROBUST | Δ |
|---|---|---|---|
| LEGACY F0.5 | 0.98991 | 0.99019 | **+0.00028** [+0.00012, +0.00044] |
| LEGACY macro precision / recall | 0.99667 / 0.97295 | 0.99670 / 0.97384 | |
| LEGACY S1 with a missing-address true target | 0.95955 | 0.96056 | +0.001 |
| LOCO US→India * | 0.94248 | 0.94506 | **+0.0026** |
| LOCO India→US * | 0.93869 | 0.94127 | **+0.0026** |

\* One consistent method: thresholds tuned on source-country FIT OOF, source-only components; see `models/HYB-FULL-V4/loco_v4.json`.
Without the gate the blend is worse than V3.1 on LOCO, so the gate and the specialist are complementary.

**Test file** `output/HYB-FULL-V4-DIRECT-ROBUST/`: validator `--check-ids` PASS, sha256 c4e4d8b4599f55bd….
- 5,844,516 edges; vs V3.1-ROBUST −5,824 / +7,092.
- France −1,571 net, India +758, US +2,081: tighter under shift, more recall in-distribution, as LOCO and LEGACY predict.
- **Recommended over V3.1-ROBUST.** Expected public Δ ≈ +0.0006 (85% × +0.00028 + 15% × +0.0026); V3.1-ROBUST (0.985) is the fallback.

### DEC-045 — Source-Conditional (S2 / S3) Thresholds: No Effect, STOP; V4-DIRECT-ROBUST Stays Final

**Role:** Pipeline
**Status:** accepted (reviewer final check, 2026-09-27 ~20:30 IST). Code: `src/source_thresholds.py`; reports in `models/HYB-FULL-V4/SOURCE/`.

**Diagnostics** (FIT OOF, 500k-S1 sample; LEGACY afterwards): S2 and S3 are statistically the same.

| V4R at t = 0.65, FIT OOF | Precision | Recall | FP | FN |
|---|---|---|---|---|
| S2 | 0.99853 | 0.98108 | 1,197 | 15,703 |
| S3 | 0.99866 | 0.98087 | 1,165 | 16,937 |

- V3: S2 0.99830 / 0.98137 vs S3 0.99846 / 0.98120.
- Positive and negative score quantiles are identical to 3 decimals.

**FIT-only search** (96 evaluations per system):

| System | Best global t | Best (t_S2, t_S3) | FIT gain |
|---|---|---|---|
| V3 | 0.75 | (0.70, 0.74) | +0.0000016 |
| V4R | 0.61 | (0.62, 0.61) | +0.0000036 |

**Frozen, evaluated once on LEGACY:**
- V4R source − current global: −0.00002 [−0.00011, +0.00007]; source − FIT global: +0.00001.
- V3: −0.00006 [−0.00017, +0.00005].

**LOCO (V4R, source-FIT-tuned):**
- US→India: −0.000009.
- India→US: +0.0021, but that source search chose t_S2 = 0.70 vs t_S3 = 0.65 for a FIT gain of only +0.0000018, so it is noise.

**Decision:** fails the promotion bar (LEGACY < +0.0002). STOP. The optional source-margin check was skipped (its precondition was not met).
No test file. **V4-DIRECT-ROBUST remains the recommended submission.**

### DEC-046 — V4.2 Cross-Source Triangle Consistency: No Separation, STOP

**Role:** Pipeline
**Status:** accepted (reviewer final experiment, 2026-09-27 ~20:45 IST; public best 0.985378). Code: `src/triangle_v42.py`; reports in `models/HYB-FULL-V4/TRIANGLE/`.

**Duplication audit:** no existing S2↔S3 target-target feature. The 18 collective features are score aggregates
and the 35 direct features compare only S1↔T. So the experiment was run.

**Features** (LEGACY band, 108,243 pairs, 169 s): the top-3 opposite-source siblings (by Stage-2) per S1, with
- name max / mean-2 / exact;
- address max, number agreement, alpha-address;
- bge name max / mean-2 and bge combined max;
- sibling best score and number ≥ 0.9;
- triangle min / product / geomean;
- sibling target rank / margin;
- address-less T, sibling has an address, S1↔sibling address cosine, and a rescue flag.

**Separation** (CV logistic by S1 halves; Stage-2 + direct → + triangle):

| Bucket | N | True rate | Stage-2 + direct | + triangle |
|---|---|---|---|---|
| Address-less T | 51,994 | 13.2% | 0.9500 | 0.9495 |
| Address-less and V3-rejected | 47,610 | 5.4% | 0.8720 | 0.8686 |
| V3 FN vs rejected negatives | 77,135 | 4.0% | 0.9196 | 0.9177 |
| Low address similarity | 57,543 | 14.5% | 0.9612 | 0.9612 |
| High CE / low classical | 2,861 | 70.3% | 0.9259 | 0.9223 |

- Pure cross-source similarities show no signal: name T↔sibling AUC 0.45; bge combined 0.33–0.41; S1↔sibling address 0.53; sibling ownership margin 0.53–0.55.
- Triangle min / product (0.82–0.89) only reflect p(S1,T).
- In the address-less rejected bucket no pair reaches p ≥ 0.9, so a high-precision rescue is impossible.
- Same finding as DEC-043: address-less targets are ambiguous between same-name entities.

**Decision:** STOP. No specialist, rescue, veto or test file. **V4-DIRECT-ROBUST remains final** (public best 0.985378).

### DEC-047 — V4.3 Generic Legal-Form (Terminal-Token) Invariance: Rescue Precision 30–50%, STOP

**Role:** Pipeline
**Status:** accepted (reviewer final shot, received 22:14 IST; public best 0.985378). Code: `src/corename_v43.py`; reports in `models/HYB-FULL-V4/CORENAME/`.

**Core-name views:** full, drop-last-1 and drop-last-2 normalized tokens (no dictionary, no country).
A rescue may only add pairs rejected by V4-DIRECT-ROBUST in the CE band, and only with an independent address anchor.

**Terminal-mismatch segment** (full names differ, core names exact):

| | N | Share of band | True rate | Accepted | Current FN | Current FP |
|---|---|---|---|---|---|---|
| FIT OOF band | 1,806,589 | 48% | 19.0% | 16.0% | 56,500 | 2,752 |
| LEGACY band | 52,192 | | 18.9% | 16.0% | 1,588 | 75 |

**Rescue rules on FIT OOF** (10 rules: core or terminal-mismatch, combined with first house number / numeric set / address cosine ≥ 0.8–0.9 / shared 4–8 digit token, and a Stage-2 floor 0.1–0.3):
- Precision ranges from 0.30 to **0.50 at best** (core + first number + p ≥ 0.3: 176 TP / 179 FP).
- On LEGACY: 0.09–0.36.
- Target was ≥ 0.98. Core-name agreement is shared by many distinct same-name entities, so address anchors do not disambiguate.

**Retrieval-miss audit** (1,499 ret-v3 LEGACY misses):

| Anchor | Misses |
|---|---|
| Address-less target | 658 |
| Shared 4–8 digit token | 43 |
| Same first house number | 473 (not selective) |
| Equal numeric set | 232 |
| Rare shared address token | 6 |

- A postal-token block would cost ≈ 263 candidates/S1 on average (38% of S1s have such a token) for ≤ 43 recoverable pairs. Not built.

**Decision:** fails the Step-2/5 signal test. STOP. No CE core-name rescoring, no LOCO, no test file.
**The uploaded 0.985378 submission (V4-DIRECT-ROBUST) remains final.**

### AUDIT-005 — Independent Endgame Inference Audit: Implementation Correct; Rule Sweep STOP

**Role:** Independent validation/audit
**Status:** complete; no production or frozen pipeline artifact modified

**Protocol:**
- Frozen base: HYB-FULL-V4-DIRECT-ROBUST, public 0.985378.
- Rule fitting: deterministic 499,789-S1 FIT OOF sample (the same population size and
  selection used by the source-threshold control), 24,340,259 cached candidate rows.
- Independent checks: 50,000 LEGACY S1s / 2,431,492 cached rows and existing LOCO
  predictions. Only FIT_POOL and LEGACY_DEV_V1 roles were selected.
- No model fitting, transformer/embedding run, candidate regeneration, external data,
  country-specific rule, AUDIT_V2, FINAL_GATE_V2, or public-LB tuning.
- Code and complete machine-readable results:
  `analysis/inference_rule_audit.py` and
  `models/INF-RULE-SWEEP/report.{json,md}`.

**Implementation audit — BUG_FOUND: NO:**
- The exact test path reads frozen V4 direct-blend scores, accepts raw score >= 0.65,
  raises the cut to 0.85 exactly where Stage-1 < 0.5, then drops every accepted
  claim to any target claimed by multiple S1s.
- S2 and S3 use identical logic. Rows are stably sorted by descending score inside
  S1 before joining target IDs. S1s with no kept candidate receive an empty string.
- Independent replay of all 88,700,966 test candidate rows exactly reproduced every
  ordered row in the frozen TSV:
  - 5,866,878 clear the raw 0.65 threshold.
  - 21,550 are removed by the disagreement gate.
  - 5,845,328 remain before ownership.
  - 304 targets have 812 contested claims; drop-contested removes all 812.
  - Final = 5,844,516 edges, exactly matching the frozen file.
- Duplicate accepted candidate pairs: 0. Duplicate targets within an S1: 0. Targets
  emitted by multiple S1s: 0. Mismatched replay rows: 0.
- Frozen TSV sha256:
  `c4e4d8b4599f55bde4126765a17a3a5f9a8a0bf7b50d941b977f53df7f99f3ce`.
- Evaluation caveat, not a decoder bug: subset-only LEGACY ownership cannot observe
  claimants outside LEGACY, whereas test ownership is population-wide. The prior
  all-train ownership audit found this effect negligible.

**Source calibration / Rule 1:**
- Pair behavior at current t=0.65 is nearly identical: S2 precision/recall
  0.99853/0.98108; S3 0.99866/0.98087. Positive and negative quantiles match to
  three decimals.
- Independent FIT search reproduces t_S2=0.62, t_S3=0.61 versus best global t=0.61.
  Source-specific gain over FIT-global is only +0.000003621.
- Frozen LEGACY: 0.990169301 versus base 0.990187659, delta -0.000018358.
- Existing exact V4 LOCO source-threshold deltas: US→India -0.000008739;
  India→US +0.002134412. The latter comes from a source-FIT gain of only
  +0.000001841 and is not credible promotion evidence.

**Rule 2 — within-source margin veto:**
- Best FIT rule: top score within 0.07 of threshold and top/second margin <=0.05,
  unless strong direct evidence exists.
- FIT: 3 FP removed, 6 TP lost; removal precision 33.3%; delta +0.000000208.
- LEGACY: no pair changed; delta 0. LOCO proxy deltas: -0.000130 / +0.000030.
- No systematic accepted-low-margin error exists at useful scale.

**Rule 3 — numeric-conflict veto:**
- Least harmful FIT choice still requires essentially exact name evidence
  (name-token-set >=99), primary numeric conflict, and address cosine <0.30.
- FIT: 28 FP removed, **3,179 TP lost**, removal precision 0.87%; delta
  -0.000631771.
- LEGACY: 2 FP removed, 305 TP lost, removal precision 0.65%; delta
  -0.000581383.
- Numeric disagreements are overwhelmingly legitimate noisy-address matches. REJECT.

**Rule 4 — anchored high-precision rescue:**
- The strictest selected FIT rule (full normalized name exact + shared 4–8 digit
  token + address cosine >=0.60 + score >=0.20) rescues 1 TP / 0 FP: nominal 100%
  precision but only +0.000002001 and zero LEGACY changes.
- A larger reverse-rank/address rule reaches only 10 TP / 2 FP (83.3%). Other
  core-name/address rules range lower. No >=99% rescue exists at systematic scale.
  REJECT.

**Rule 5 — singleton / low-support safeguard:**
- Weak-score, tiny-margin, CE-only, and weak-or-CE cases were tested separately.
- Best rule is a no-op. Every nontrivial rule lowers FIT F0.5. For example, emptying
  single predictions with top score <0.68 removes 5 FP but loses 16 TP (23.8%
  removal precision), delta -0.000022009.
- The truth=0 improvement is more than offset by truth=1 damage. REJECT.

**Rule 6 — source cardinality:**
- Complete FIT truth mean matches/S1: S2 1.673980; S3 1.787189.
- FIT sample prediction means: S2 1.631430 (truth 1.674197, delta -0.042766);
  S3 1.739436 (truth 1.787610, delta -0.048174).
- Both sources are under-predicted, not over-predicted. There is no evidence for a
  source count cap or soft count-pruning rule.

**Combined cascade and LOCO:**
- Eligibility required a nontrivial FIT gain plus the requested precision standard.
  Source thresholds, margin veto, numeric veto, rescue, and singleton safeguard all
  fail eligibility. The final cascade is therefore the frozen base.
- LEGACY base/new: 0.990187659 / 0.990187659, delta 0. Macro precision/recall remain
  0.996702468 / 0.973844095. Truth=0/1/2/3+ remain
  0.992383025 / 0.967443358 / 0.988960559 / 0.992060675.
- Final LOCO deltas are 0 / 0 because no rule is retained.
- Exact per-pair V4 LOCO scores were not persisted. Non-source-threshold individual
  transfer diagnostics therefore use the persisted source-only V3+CE gate/drop score;
  the audit did not recreate missing scores because that would retrain source-only
  specialists and blends. Exact frozen V4 aggregate LOCO baselines remain
  0.945063775 (US→India) and 0.941268164 (India→US).

**Decision:**
No inference implementation bug or large systematic rule error was found. Every
meaningful rule gives <+0.0002 on LEGACY; most are zero or harmful. STOP. No audit
test TSV was generated, test edges changed = 0, and HYB-FULL-V4-DIRECT-ROBUST remains
the recommended submission.

### DEC-048 — Final Submission Package Build (MoonWalkers)

**Role:** Pipeline
**Status:** built and self-checked; awaiting independent audit. **No ZIP created.**

**Identity:**
- Team: **MoonWalkers**.
- Final public model: **HYB-FULL-V4-DIRECT-ROBUST**, public leaderboard **0.985378**, LEGACY_DEV_V1 0.99019.
- Package folder: `MoonWalkers_submission/`.
  - `output/`: matching_results.tsv and candidate_pairs.tsv.
  - `code/business_entity_resolution/`: `src/` (34 files), `README.md`, `requirements.txt`.
  - `Documentation_template.md` (official template, filled).

**Outputs:**

| File | sha256 | Rows | Bytes | Source |
|---|---|---|---|---|
| matching_results.tsv | `c4e4d8b4599f55bde4126765a17a3a5f9a8a0bf7b50d941b977f53df7f99f3ce` (= the leaderboard file, verified before and after copy) | 1,732,544 | 97,760,356 | `output/HYB-FULL-V4-DIRECT-ROBUST/` |
| candidate_pairs.tsv | `ec83d5903667f9ab7601d8a4db07f92073bffea57637c2a505e41a2e441faf6c` | 1,732,544 | 1,165,641,468 | same run |

- candidate_pairs.tsv is the complete ret-v3 test candidate set that the final model scored (`pairs_test_v3/36d0ed0845b2`, 88,700,966 pairs, per-S1 ordered by final score).
- The official validator passes plain and with `--check-ids`.
- 11 independent schema checks pass, including matched ⊆ candidates for every S1.

**Code:**
- `src/` is the exact local-import closure (32 modules + `__init__`) of the final pipeline, plus the new orchestrator `run_pipeline.py` (47 stages).
- Two edits to the copied modules, neither changing algorithm or output logic:
  1. `config.py`: `BER_ROOT` environment override of the working root.
  2. `v4_dualce.py`: reduced to the final path. The direct-evidence features, specialist, a MiniLM-free
     `final-blend` and `test-side` remain; the rejected MiniLM / ablation / LOCO code is removed.
- **Byte-exact check:** in a read-only sandbox the package code re-fitted the final blend (coefficients,
  intercept and standardization **bit-identical** to the frozen model), rebuilt the test score side and
  decoded. Both output files came out byte-identical (same sha256 values), validator `--check-ids` PASS.
- Static audit:
  - `py_compile` passes; no missing local imports.
  - No absolute or user paths, no TODO / FIXME.
  - No France / country strings, no HTTP / API / geocoding calls.
  - Every Hugging Face load is revision-pinned.
- Smoke test on a deterministic data subset (6k train S1, 4k test S1), in a temp root:
  - all 33 modules import; `run_pipeline --list` works;
  - preprocess, split v1, ret-v2 reverse / fallback and training (Config A → 52 features → LightGBM) run;
  - the test writer produces correctly shaped TSVs, and the organizer validator `--check-ids` passes.

**Models** (licences re-verified on Hugging Face at the pinned revisions):
- `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181`: MIT, 567,754,752 parameters, embeddings.
- `BAAI/bge-reranker-v2-m3` @ `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`: Apache-2.0, ≈ 568M, fine-tuned cross-encoder.
- MiniLM is not part of the final model.

**Environment:** Python 3.10.20. `requirements.txt` has 29 exact pins (numpy 1.25.2, pandas 2.3.3,
lightgbm 4.7.0, torch 2.11.0+cu128, transformers 5.17.0, sentence-transformers 6.1.0, …).

**Known reproduction notes:**
- A full retrain is subject to GPU / LightGBM numeric non-determinism at about the 1e-6 level.
- Train embeddings were originally computed incrementally; `embed_train` recomputes them in one pass.
- The v2 split manifest only rebuilds on the full official training data (v1 checksum assertion).
- The team-member list in the documentation must be completed by the team.

### DEC-049 — Independent Final Package Audit

**Date:** 2026-09-28
**Role:** Audit
**Status:** **PASS — READY TO SUBMIT**

**Package audited:** `MoonWalkers_submission/`, prepared by the pipeline in
DEC-048. All checks below were repeated independently against the files on disk rather than accepted
from the package handoff.

**Changes made by the audit (documentation/packaging only):**
- Replaced the incomplete team placeholder with the authoritative members: Mudit Kumar, Reehan
  Sharma, and Vedika Jain.
- Expanded both pretrained-model revisions in `Documentation_template.md` to their exact 40-character
  commits.
- Corrected the `run_pipeline.py` help example from nonexistent `stage1_train` to
  `stage1_train_fold0`.
- None of these changes affects model, candidate, decode, or output behavior.

**Independent output and provenance checks:**
- `matching_results.tsv`: 1,732,544 data rows, 97,760,356 bytes, SHA-256
  `c4e4d8b4599f55bde4126765a17a3a5f9a8a0bf7b50d941b977f53df7f99f3ce`.
- `candidate_pairs.tsv`: 1,732,544 data rows, 88,700,966 candidate edges, 1,165,641,468 bytes,
  SHA-256 `ec83d5903667f9ab7601d8a4db07f92073bffea57637c2a505e41a2e441faf6c`.
- Both package files are byte-identical to `output/HYB-FULL-V4-DIRECT-ROBUST/`. A fresh replay with
  the packaged writer from frozen ret-v3 cache `36d0ed0845b2` and final score side
  `stage2_v4_stage2_bge_direct` reproduced both files byte-for-byte.
- Independent streaming checks found zero malformed rows, wrong-order S1 IDs, duplicate list IDs,
  null literals, invalid line endings, or matched-not-in-candidate pairs. The 5,844,516 emitted
  targets are globally unique after drop-contested ownership.
- The organizer validator passed both plain and `--check-ids` modes (9,969,589 valid target IDs).

**Code, documentation, and compliance:**
- Required package topology only: `output/`, `code/`, and `Documentation_template.md`; no symlinks,
  caches, temporary files, raw data, checkpoints, logs, or secrets.
- Python 3.10.20 production environment exactly matches all 29 pinned requirements and `pip check`
  passes. Compile, local-import closure, all 45 external stage argument parsers, and all 47 pipeline
  stage mappings pass.
- A fresh `/tmp` copy with `BER_ROOT` ran preprocessing, blocking, pair-feature construction, tiny
  LightGBM training, inference, output writing, and validator `--check-ids` on a deterministic official
  data subset. `strace` found zero accesses to the original Challenge tree during the run.
- Final architecture, threshold 0.65, disagreement gate (Stage-1 < 0.5 requires final >= 0.85), final
  score side, and drop-contested ownership agree across code, README, documentation, frozen report,
  and replay.
- Exact loaded parameter counts: bge-m3 567,754,752 (MIT) and bge-reranker-v2-m3 567,755,777
  (Apache-2.0), both at the documented pinned commits and below 8B. No other pretrained model is on
  the final execution path.
- No external business lookup, geocoding, enrichment, test-label use, public-score tuning, or
  country-specific final inference rule was found. Country literals occur only in diagnostics/LOCO
  helpers; there is no France literal in packaged Python source.
- The official documentation section order and prompts are preserved, all required fields are filled,
  and no unresolved template placeholder remains.

**Final archive:**
- Path: `MoonWalkers_submission.zip`
- Size: 523,930,176 bytes (500 MiB)
- SHA-256: `c8c9403988926570a0baa4f3976963aa5a2a3b8fcc794182f889b7502f1643f2`
- ZIP root, streamed member hashes, CRC test, no-symlink/junk checks, fresh extraction, extracted
  compile/import audit, and extracted 47-stage entrypoint check all pass.

**Residual caveats:**
- The full 15–24 hour training pipeline was not rerun during this independent package audit; frozen
  cache replay was byte-exact and the full isolated CPU smoke path passed.
- `stacking.py` retains lazy helpers from the rejected XGBoost experiment. No final stage calls them,
  and XGBoost is intentionally not added as an unrelated production dependency.

**Decision:** No critical blocker remains. Submit `MoonWalkers_submission.zip` as audited.
