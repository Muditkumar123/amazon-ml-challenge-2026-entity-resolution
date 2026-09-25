# Analysis notebooks

The notebooks are interactive experiment drivers, not the production pipeline.
Reusable candidate-generation, feature, training, and inference functions should be
owned by the production code and imported here once their interfaces exist.

## Current notebook

- `01_eda_and_baseline.ipynb` — reproducible dataset inspection, ground-truth and
  similarity analysis, leakage-aware split exploration, competition metric sanity
  checking, and a deliberately gated first-baseline plan. It loads deterministic
  samples for interactive work and reads full-dataset measurements from the streaming
  audit in `analysis/initial_dataset_audit.py`.

Additional notebooks should be created only when experiments become large enough to
need separation (for example blocking, features, or error analysis). Do not use
external business lookup, geocoding, or test labels in any notebook.
