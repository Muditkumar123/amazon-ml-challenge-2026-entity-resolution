# MoonWalkers — Amazon ML Challenge 2026
## Business Entity Resolution

Final submission: **HYB-FULL-V4-DIRECT-ROBUST**. Public leaderboard macro F0.5 **0.985378**;
local LEGACY_DEV_V1 macro F0.5 **0.99019**.

---

## 1. Overview

For every test Source-1 (S1) business record we must return the Source-2 / Source-3 records (S2 / S3)
that describe the same real-world business. The metric is entity-level macro F0.5, which favors precision.

The pipeline has four parts:
1. **High-recall candidate generation (ret-v3).** Sparse multi-view retrieval in both directions, plus
   bge-m3 neural reverse retrieval.
2. **A two-stage LightGBM stack** with a fine-tuned cross-encoder:
   - Stage-1 pairwise LightGBM with 3-fold S1-level out-of-fold (OOF) predictions.
   - `BAAI/bge-reranker-v2-m3`, fine-tuned on the hard pairs.
   - Stage-2 LightGBM with collective (target- and S1-level) features.
3. **A direct-evidence specialist**, combined with Stage-2 by a small learned blend.
4. **A generic, label-free decode**: a global threshold, a Stage-1/Stage-2 disagreement gate, and
   drop-contested target ownership.

Everything is trained on training data only. No external data or lookups are used, and there are no
country-specific rules.

## 2. Final architecture

| # | Component | What it does | Code |
|---|---|---|---|
| 1 | Normalization **norm-v1** | Casefold; strip Latin diacritics only; `&`→`and`; apostrophes/dots rule; other punctuation → space; leading-zero removal. Generic, country-agnostic. | `preprocessing.py` |
| 2 | Token map **tmap-v1** | 1,282 Indic-script → Latin token maps learned **only from FIT_POOL training labels** by positional alignment of equal-length matched names (support ≥ 10, confidence ≥ 0.6, runner-up ratio ≤ 0.5). Used only by the "mapped" retrieval channel. | `retrieval_v2.learn_token_map` |
| 3 | Candidate generation **ret-v3** | Per (country, source) unit, see the channel list below. Mean 48.6 candidates per S1 on LEGACY. | `blocking.py`, `retrieval_v2.py`, `retrieval_v3.py`, `pair_cache_v2.py`, `pair_cache_v3.py` |
| 4 | Pair features (90) | 52 base pairwise features (feat-v1: hashed TF-IDF cosines, token overlaps, RapidFuzz ratios, lengths, missing / non-Latin flags, numeric agreement, per-S1 context ranks/gaps) + 21 retrieval-provenance features + 14 target-competition features (label-free, over all S1s competing for the target) + 3 bge-m3 cosines (name / address / combined). | `features.py`, `pair_cache_v2.py`, `hybrid.build_competition`, `neural_v2.py` |
| 5 | Stage-1 LightGBM | 3-fold S1-level OOF over FIT_POOL; non-FIT S1s (and test) scored by the mean of the 3 fold models. | `stack_v3.stage1_*` |
| 6 | Cross-encoder | `BAAI/bge-reranker-v2-m3` fine-tuned per fold on ≤ 1M hard pairs (label-free hard rule: Stage-1 in [0.01, 0.99], or target margin < 0.1, or script mismatch / address ≤ 2 tokens, each with p ≥ 0.005). OOF on FIT, fold mean elsewhere. | `stack_v3.ce_*`, `test_hybrid.cmd_ce_*` |
| 7 | Collective features (18) | Stage-1 score plus target-level best / second / margin / rank / gap / count ≥ 0.5, and S1-level best / second / margin / gap / rank, counts ≥ 0.5 / 0.8 / 0.95, sibling max / mean, sources-confident. | `stack_v3.stage2_features` |
| 8 | Stage-2 LightGBM | 3-fold cross-fit on FIT_POOL; 110 features (90 + 18 collective + CE score + CE − Stage-1). | `stack_v3.stage2_train` |
| 9 | Direct-evidence specialist | 30 direct features (see the list below) + 5 conflict flags, with Stage-1, Stage-2 and CE scores as inputs. Regularized LightGBM, 3-fold S1-level OOF on the cross-encoder band. | `v4_dualce.direct_*` |
| 10 | Final blend | Logistic regression fitted on FIT OOF band rows only: `[logit(Stage-2), standardized CE score, logit(p_direct)]`. Rows outside the band keep the Stage-2 score. | `v4_dualce.final_blend`, `v4_dualce.test_side` |
| 11 | Decode | **t = 0.65** on the final score. **Gate:** if Stage-1 p < 0.5 the score must be ≥ 0.65 + 0.20. **Ownership:** a target kept by more than one S1 is dropped for all of them. | `robust_v31.decode`, `test_hybrid.cmd_write` |

**ret-v3 channels** (component 3):
- Config A forward hashed TF-IDF: address word top-5, name⊕address word top-5, name char-3⊕address top-10.
- Reverse target→S1 top-1 (≤ 10 per S1).
- Name-only fallback over address-poor targets (top-5).
- Token-mapped channel over non-Latin-name targets (top-5).
- **bge-m3 exact-cosine neural reverse retrieval**: combined text top-3 (≤ 50 per S1) and name top-1 (≤ 3 per S1).

**Direct-evidence features** (component 9): address numbers and suffixes, unit-like tokens, name and
address tokens present on only one side (with IDF weights), and raw / alphabetic / digit-free / LCS agreement.

Rejected experiments are **not** part of the final model (full record in `Decision.md` of the
development repository):
- XGBoost; MiniLM second cross-encoder; isotonic / Platt calibration; expected-F0.5 decoder.
- Accent-folded CE input; source-specific thresholds; triangle consistency; core-name rescue.
- Synthetic domain augmentation; any country-specific rule.

## 3. Directory structure

```
business_entity_resolution/
├── README.md
├── requirements.txt
└── src/
    ├── run_pipeline.py        # orchestrated end-to-end reproduction (entry point)
    ├── config.py              # paths (BER_ROOT), blocking / LightGBM / threshold config
    ├── pipeline.py            # preprocess / split CLI (+ the simple single-model pipeline)
    ├── preprocessing.py io_utils.py split.py
    ├── text_vectors.py blocking.py features.py pairs.py pair_cache.py
    ├── retrieval_v2.py retrieval_v3.py embeddings.py pair_cache_v2.py pair_cache_v3.py
    ├── hybrid.py neural_v2.py features_v3.py
    ├── stack_v3.py cross_encoder.py stacking.py train.py ladder.py
    ├── v4_dualce.py robust_v31.py test_hybrid.py
    ├── experiment.py inference.py metrics.py conflict_study.py decoder.py submission.py
    └── __init__.py
```

The module set is the exact local-import closure of the final pipeline. Every `from .x import`,
including lazy imports inside functions, resolves to a file in `src/`.

Some modules also contain evaluation-only or earlier experiment helpers. For example,
`stack_v3.calibrate/evaluate`, `decoder.py` (expected-F0.5 evaluation) and the `ARCH["v2"]` path of
`test_hybrid.py`. The final commands never call them.

## 4. Hardware used

- 2 × NVIDIA A100-PCIE-40GB
- 2 × AMD EPYC 7452 32-Core (128 hardware threads; we capped jobs at 21–48 threads on a shared server)
- 251.8 GiB RAM
- Linux 5.4, x86_64

## 5. Software environment

- Python 3.10.20, conda.
- One environment with the exact pins in `requirements.txt`.
- PyTorch 2.11.0 with CUDA 12.8 wheels, transformers 5.17.0, sentence-transformers 6.1.0,
  LightGBM 4.7.0, numpy 1.25.2, pandas 2.3.3, pyarrow 24.0.0, RapidFuzz 3.14.5, numba 0.60.0.

## 6. Installation

```bash
conda create -n moonwalkers python=3.10 pip -y && conda activate moonwalkers
pip install -r requirements.txt      # uses the PyTorch cu128 extra index for torch==2.11.0+cu128
```

The first GPU stage downloads the two pretrained models from Hugging Face at their **pinned revisions**
(see section 14). No other network access is used.

## 7. Dataset placement

By default the working root is this directory. Set `BER_ROOT=/path/to/root` to use another location.
The official dataset goes under `<root>/dataset/`:

```
dataset/
├── train/
│   ├── train_source1.tsv
│   ├── train_source2.tsv
│   ├── train_source3.tsv
│   └── train_ground_truth.tsv
└── test/
    ├── test_source1.tsv
    ├── test_source2.tsv
    └── test_source3.tsv
```

All intermediate artifacts are written under `<root>/artifacts/`, `<root>/manifests/` and `<root>/models/`.
The outputs go to `<root>/output/`. To run the organizer validator automatically at the end, place
`validate_submission.py` at `<root>/utils/validate_submission.py`.

## 8. Exact end-to-end reproduction

```bash
cd code/business_entity_resolution
export BER_ROOT=$PWD          # or any root holding dataset/
python -m src.run_pipeline --list                    # the 47 stages, in order
python -m src.run_pipeline --gpu0 cuda:0 --threads 32 --jobs 32
# resume / single stage:
python -m src.run_pipeline --from stage1_train_fold0
python -m src.run_pipeline --only write_submission
```

Each stage is a real module command, and `run_pipeline.py` shows each one. The last stage is:

```bash
python -m src.test_hybrid write --arch v3 --threshold 0.65 --gate --ownership drop \
    --score-side stage2_v4_stage2_bge_direct --out-dir $BER_ROOT/output
```

## 9. Pipeline stages

| Stage group | Commands | Device |
|---|---|---|
| Preprocess | `python -m src.pipeline preprocess --split all` | CPU |
| Split manifests | `make_split_manifest` (v1: seeded, stratified) and `write_split_manifest_v2` (roles FIT_POOL 1,765,458 / LEGACY_DEV_V1 50,000 / AUDIT_V2 100,000 / FINAL_GATE_V2 291,363 S1) | CPU |
| ret-v2 families (train) | `python -m src.retrieval_v2 reverse | fallback | learn-map | mapped` | CPU |
| bge-m3 embeddings (train) | `run_pipeline` stage `embed_train` (name / addr / combined) | GPU |
| ret-v3 neural reverse (train) | `python -m src.retrieval_v3 search --device cuda:0` | GPU |
| ret-v3 pair cache (train) | `python -m src.pair_cache_v3 build` | CPU |
| Side features (train) | `HYB_CACHE=v3 python -m src.hybrid competition`; `HYB_CACHE=v3 python -m src.neural_v2 features --field name|addr|combined` | CPU |
| Stage-1 | `HYB_CACHE=v3 python -m src.stack_v3 stage1-train --folds F`, then `stage1-predict`, `stage2-features` | CPU |
| Cross-encoder | `HYB_CACHE=v3 python -m src.stack_v3 ce-hardset`; `ce-train --fold F --device cuda:0`; `ce-side` | GPU |
| Stage-2 | `HYB_CACHE=v3 python -m src.stack_v3 stage2-train` | CPU |
| Test side (same frozen components) | `python -m src.test_hybrid embed | retrieve | nsearch | cache --arch v3 | competition --arch v3 | neural --field F --arch v3 | stage1 --arch v3 | s2feat --arch v3 | ce-hardset | ce-score --fold F | ce-side | stage2 --arch v3` | GPU / CPU |
| Direct specialist + blend | `python -m src.v4_dualce direct-features --part fit|legacy|test`; `direct-train`; `final-blend`; `test-side --blend stage2_bge_direct` | CPU |
| Decode + write | `python -m src.test_hybrid write ...` (see section 8) | CPU |

## 10. Expected runtime (recorded on the hardware above)

| Stage | Recorded time |
|---|---|
| Preprocessing and split | minutes |
| ret-v2 families (train) | reverse 510 s, fallback 54 s, mapped 42 s |
| bge-m3 train embeddings | ≈ 2 h on one A100 (3 fields, 12.5M records) |
| Neural reverse search | ≈ 15 min per split |
| ret-v3 cache | train 43 min (24 processes), test 29 min |
| Side features | competition ≈ 5 min; bge cosines 20–30 min per field |
| Stage-1 | 3 folds of 2.0–2.7 h each (21 threads each; we ran the 3 folds in parallel); predict ≈ 45 min |
| Cross-encoder | ≈ 66 min training + 18 min scoring per fold on an A100 |
| Stage-2 | 35 min |
| Test side | embeddings ≈ 1 h on 2 GPUs; Stage-1 64 min; CE scoring 48 min per fold model |
| Direct specialist | features ≈ 15 min in total; training and blend ≈ 3 min |
| Decode + write + validator | ≈ 6 min |

End to end, that is roughly 15 h with our parallel schedule, or about 24 h fully sequential on one GPU.

## 11. Disk / RAM / GPU requirements

- **Disk:** ≈ 250 GB free.
  - bge-m3 embedding cache 169 GB (train + test, 3 fields, float16).
  - Pair caches: 19 GB train, 14 GB test.
  - Retrieval lists: 6.5 + 6.1 GB.
  - Models: 9.4 GB (the three fine-tuned CE checkpoints are 2.2 GB each).
- **RAM:** peak ≈ 43 GB per Stage-1 fold process (memory-lean loader), 52 GB for Stage-2, ≈ 30 GB for a
  cache build. Run at most two full-scale LightGBM processes at once on a 256 GB machine.
- **GPU:** one 40 GB A100 is enough. CE fine-tuning peaks at 11 GB. The neural search uses 2,048-query
  fp16 batches.

## 12. Random seeds

- Split seed 2026, stratified by country × match-count band × matched-source pattern.
- S1 fold assignment: hash seed 2125 (3 folds).
- Early-stopping subset: 10% of S1s by hash seed 2026.
- LightGBM: `seed=2026`, `deterministic=True`.
- CE: `torch.manual_seed(2026 + fold)`; the ≤ 1M training sample uses `random_state = 2026 + fold`.
- The specialist uses seed 2026.

## 13. Cross-validation / fold construction

- **Validation protocol v2** (`split.py`): S1-level roles FIT_POOL, LEGACY_DEV_V1, AUDIT_V2 and FINAL_GATE_V2.
- **Training data:** every model is trained on **FIT_POOL only**.
- **Folds:** Stage-1, the cross-encoder, Stage-2 and the specialist all use the **same 3 S1-level folds**,
  so every FIT prediction used by a later stage is out-of-fold.
- **Development metric:** LEGACY_DEV_V1 (50,000 S1).
- **AUDIT_V2** was read only twice, for frozen promotion audits of early single-model experiments. It
  was never used for any component of this pipeline.
- **FINAL_GATE_V2** was never read.

## 14. Pretrained models (both ≤ 8B parameters, both MIT / Apache-2.0)

| Model | Hugging Face repo | Pinned revision | License | Parameters | Purpose |
|---|---|---|---|---|---|
| bge-m3 | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` | MIT | 567,754,752 | Name / address / combined embeddings: neural reverse retrieval and cosine features |
| bge-reranker-v2-m3 | `BAAI/bge-reranker-v2-m3` | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | Apache-2.0 | ≈ 568M | Cross-encoder, fine-tuned 3-fold on training hard pairs |

The revisions are hard-coded in `src/embeddings.py` (`MODELS["bge-m3"]`) and `src/cross_encoder.py`
(`MODEL_ID`, `REVISION`).

`embeddings.py` also defines e5-small and LaBSE, which were used only in earlier experiments. Nothing
in the final pipeline loads them.

## 15. Output files

- `output/matching_results.tsv`: `source1_entity_id<TAB>matched_entity_ids`. One row per test S1; IDs are comma-separated.
- `output/candidate_pairs.tsv`: `source1_entity_id<TAB>candidate_entity_ids`. It holds the complete ret-v3
  candidate set that the final model scored (88,700,966 pairs, 51.2 per S1), ordered by final score.
- `output/inference_report.json`: counts, the decode parameters and the validator exit code.

## 16. Validation

```bash
python utils/validate_submission.py --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv --test-dir dataset/test --check-ids
```

## 17. Reproducibility notes

- The submitted files were reproduced **byte-for-byte** by this package's code:
  - from the frozen fold models and caches, the package re-fits the final blend, rebuilds the test score and decodes;
  - the re-fitted blend has identical coefficients;
  - sha256 of `matching_results.tsv` = `c4e4d8b4599f55bde4126765a17a3a5f9a8a0bf7b50d941b977f53df7f99f3ce`.
- A full retrain from raw data re-runs LightGBM (`deterministic=True`) and GPU fine-tuning / encoding,
  which are subject to CUDA non-determinism. Retrained scores can differ at the 1e-6 level, which can
  flip a handful of borderline decisions.
- The original bge-m3 train embeddings were computed incrementally over several runs. `embed_train`
  computes them in one pass; the vectors match up to float16 batch-padding noise.
- The v2 split manifest checks the v1 manifest checksum. It therefore rebuilds only on the full official
  training data, not on a subset.

## 18. Fair-play compliance

- No external data: no business lookup, business database, commercial entity-resolution API,
  government-company lookup, geocoding API, internet data augmentation or external address corpora.
- No test labels (none exist) and no pseudo-labels.
- No hand-written France-specific or other country-specific rules or thresholds; the code contains no
  country constants for matching.
- The only learned mapping, tmap-v1, is derived from FIT_POOL training labels.
- Test records are used only for inference. The label-free statistics that inference computes over the
  test population are:
  - reverse retrieval and neural reverse retrieval (targets search the test S1 population);
  - target-competition and collective features over the test candidates;
  - drop-contested ownership over the decoded test pairs.

  These are computed the same way over the training population.

## 19. License compliance

Both pretrained models are MIT or Apache-2.0 at the pinned revisions and are far below 8B parameters.
All Python dependencies are open-source packages pinned in `requirements.txt`.
