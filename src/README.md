# Business Entity Resolution — production pipeline

Owner: Pipeline (production pipeline). Decisions and experiment results are logged in
`../Decision.md`.

## Reproduce end to end

From the repository root (the directory containing `dataset/`), Python 3.10.
On the Linux server the environment is the conda env `ber310` (Python 3.10.20, exact
pins from `requirements.txt`; DEC-015):

```bash
conda create -n ber310 python=3.10 pip && conda activate ber310
pip install -r requirements.txt
export NUMBA_NUM_THREADS=32   # shared server: never use all 128 threads
python -m src.pipeline preprocess --split all     # normalize all TSVs -> artifacts/cache/norm-v1/
python -m src.pipeline split                      # seeded S1-entity split manifest
python -m src.pipeline experiment --exp EXP-002   # candidates -> features -> model -> threshold -> metrics
python -m src.pipeline predict --model-dir models/EXP-002   # test inference + validator
```

Outputs: `output/matching_results.tsv`, `output/candidate_pairs.tsv`,
`output/inference_report.json`. The organizer validator (`utils/validate_submission.py`)
runs automatically at the end of `predict`.

Blocking study (retrieval only, no model): `python -m src.blocking_study`.

Reproducibility, post-processing screens and scale benchmarks (write only to new
directories; never overwrite a reference model or cache):

```bash
python -m src.repro_check model   --exp EXP-003-SERVER-CHECK --reference models/EXP-003
python -m src.repro_check rebuild --scratch /dev/shm/ber_repro --n-jobs 16
python -m src.conflict_study --model-dir models/EXP-003 --out models/EXP-004A
python -m src.scale_bench --out artifacts/benchmarks/lgb_scaling.json lgb --threads 8 16 32 64
python -m src.scale_bench --out artifacts/benchmarks/scale_estimates.json estimate
```

Tests: `python -m unittest discover -s tests -v`.

## Stages and modules

| Stage | Module | Public function |
| --- | --- | --- |
| Normalization (norm-v1) | `preprocessing.py` | `normalize_text`, `normalize_record`, `preprocess_split` |
| Validation split | `split.py` | `make_split_manifest` |
| Hashed TF-IDF | `text_vectors.py` | `hash_counts`, `tfidf`, `pair_cosine` |
| Candidate generation | `blocking.py` | `generate_candidates` |
| Pair features | `features.py` | `build_pair_features` |
| Unit orchestration | `pairs.py` | `iter_unit_pairs` |
| Training | `train.py` | `train_model`, `save_model`, `load_model` |
| Scoring / selection | `inference.py` | `score_candidates`, `select_matches`, `predict_test` |
| Metric | `metrics.py` | `evaluate_entity_level`, `threshold_sweep` |
| Submission | `inference.py`, `submission.py` | `predict_test`, `run_validator` |
| Configuration | `config.py` | `PipelineConfig` |
| Cross-machine reproducibility | `repro_check.py` | `run_model_check`, `run_rebuild` |
| Target-exclusivity screen | `conflict_study.py` | `resolve_conflicts`, `paired_bootstrap` |
| Scale benchmarks / estimates | `scale_bench.py` | `bench_lgb`, `bench_unit`, `estimate` |

## Design constraints

- Country is an open-set string key; retrieval is run per (country, source) unit. No
  country value is hard-coded, and country is not a model feature.
- IDF is fitted on the searched corpus (Source 2 or 3 of the country) with no labels,
  identically at validation and test time.
- `candidate_pairs.tsv` is exactly the set scored by the model; matches are a subset.
- Every test S1 entity gets exactly one row; empty lists are valid (singletons).
- No external data, lookups, or test labels are used.
