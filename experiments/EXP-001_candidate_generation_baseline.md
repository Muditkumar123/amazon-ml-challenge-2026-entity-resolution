# EXP-001 — Candidate-generation baseline

Status: proposed; not executed.

## Question

Can a classical, country-agnostic union of conservative exact blocks and character
n-gram retrieval achieve high true-pair recall at a tractable candidate count?

## Fixed validation setup

- Seed: 2026.
- Primary split unit: Source-1 entity; 80% fit / 20% validation.
- Stratify where feasible by country, singleton status, match-count band, and whether
  truth contains S2 only, S3 only, both, or neither.
- Keep all pairs for one S1 in one fold.
- Do not use raw entity IDs as model features.
- Measure S2 and S3 separately as well as combined.
- No classifier and no score threshold in this experiment.

## Candidate channels

Start with independently measurable channels and add them one at a time:

1. EXP-001A: normalized exact business-name equality.
2. EXP-001B: add normalized exact business-address equality.
3. EXP-001C: add top-k character 3–5 gram TF-IDF name retrieval.
4. EXP-001D: add top-k character 3–5 gram TF-IDF address retrieval.

Country compatibility must be implemented against arbitrary string labels, not a
hard-coded US/India list. Compare strict same-country retrieval with an unfettered
fallback before accepting country filtering.

## Required measurements

- Blocking recall overall and by source/country.
- Candidates per S1: mean, median, p90, p95, and max.
- Candidate pair precision as a diagnostic.
- Percentage of S1 entities with no candidates, split by true singleton status.
- Known target IDs appearing as candidates for S1 entities in both validation folds.
- Runtime and peak-memory observation.

## Acceptance criterion

Do not set a numeric target before observing EXP-001A. Prefer the smallest candidate
union on the recall–candidate-count frontier; do not sacrifice measured recall merely
to make candidate precision look better. Record every sub-experiment in `Decision.md`.
