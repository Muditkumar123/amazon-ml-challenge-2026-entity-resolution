# Business Entity Resolution — production pipeline

Owner: Pipeline (production pipeline). Decisions and experiment results are logged in
`../Decision.md`.

## Reproduce end to end

From the repository root (the directory containing `dataset/`), Python 3.10:

```bash
pip install -r requirements.txt
python -m src.pipeline preprocess --split all     # normalize all TSVs -> artifacts/cache/norm-v1/
python -m src.pipeline split                      # seeded S1-entity split manifest
python -m src.pipeline experiment --exp EXP-002   # candidates -> features -> model -> threshold -> metrics
python -m src.pipeline predict --model-dir models/EXP-002   # test inference + validator
```

Outputs: `output/matching_results.tsv`, `output/candidate_pairs.tsv`,
`output/inference_report.json`. The organizer validator (`utils/validate_submission.py`)
runs automatically at the end of `predict`.

Blocking study (retrieval only, no model): `python -m src.blocking_study`.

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

## Design constraints

- Country is an open-set string key; retrieval is run per (country, source) unit. No
  country value is hard-coded, and country is not a model feature.
- IDF is fitted on the searched corpus (Source 2 or 3 of the country) with no labels,
  identically at validation and test time.
- `candidate_pairs.tsv` is exactly the set scored by the model; matches are a subset.
- Every test S1 entity gets exactly one row; empty lists are valid (singletons).
- No external data, lookups, or test labels are used.
