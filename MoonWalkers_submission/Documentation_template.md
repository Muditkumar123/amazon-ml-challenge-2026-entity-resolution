# ML Challenge 2026: Business Entity Resolution Solution Template

**Team Name:** MoonWalkers  
**Team Members:**
- Mudit Kumar
- Reehan Sharma
- Vedika Jain

**Submission Date:** 2026-09-27 (final leaderboard submission); package prepared 2026-09-28

---

## 1. Executive Summary
*Provide a brief 2-3 sentence overview of your approach and key innovations.*

We solve entity resolution in four steps:
1. **High-recall candidate generation (ret-v3).** Sparse multi-view retrieval runs in both directions
   (S1→target and target→S1). An exact-cosine bge-m3 neural reverse channel reaches 99.13% candidate
   recall at about 49 candidates per S1.
2. **Two-stage LightGBM stack with a cross-encoder.** A pairwise Stage-1 model is trained with 3-fold
   S1-level out-of-fold predictions. A fine-tuned `bge-reranker-v2-m3` cross-encoder scores the
   uncertain pairs, and a Stage-2 LightGBM adds collective (target- and S1-level) competition features.
3. **Direct-evidence specialist.** It covers numeric and unit conflicts and unmatched tokens, and is
   combined with Stage-2 by a small out-of-fold logistic blend.
4. **Generic, label-free decode.** A precision-oriented global threshold, a Stage-1/Stage-2
   disagreement gate, and drop-contested target ownership.

The final model scores **macro F0.5 0.99019** on our held-out development set and **0.985378 on the
public leaderboard**. It uses no external data and no country-specific rules.

---

## 2. Methodology

### 2.1 Problem Analysis
*Key insights discovered during EDA — noise patterns, address variations, missing fields, etc.*

**Data scale:**

| Split | S1 records | S2 records | S3 records | Countries |
|---|---|---|---|---|
| Train | 2,206,821 | 5,034,616 | 5,285,603 | US 1,323,633 S1, India 883,188 S1 |
| Test | 1,732,544 | 4,887,273 | 5,082,316 | India 809,986, US 663,106, **France 259,452** |

- France is 15% of test and never appears in training.
- Training has 7,638,365 true pairs, 3.46 matches per S1 on average (p95 6, max 11). 5.58% of S1s have no match.
- A target belongs to at most one S1 in training.

**Noise patterns:**
- Random Latin accents injected into otherwise ASCII text ("Zétacalojax").
- Junk prefixes such as "-- " and ">> ", and legal-form variants and reorderings ("Pvt Ltd", "Private Limited", "LLC", "L.L.C.").
- Typos ("MOUNT RAINIRE"), abbreviations ("St" / "Street", "Ln" / "Lane"), punctuation and apostrophe variants.
- Address components shuffled ("Nouvelle-Aquitaine, Bordeaux, 53 Rue …").
- Indic-script names (≈ 45% of India S2 records contain non-ASCII text) matched against Latin-script S1 names.

**Missing fields:** about 3% of targets have an empty address (all countries, France included). These
name-only targets are the dominant source of residual errors (see section 5).

**Test-only diagnostics** (unlabeled): France differs from train mainly by accents (38% of records),
hyphenated region names, French legal forms, shorter names and casing. Normalization already absorbs
accents, hyphens and case for every lexical feature.

### 2.2 Solution Strategy
*Outline your high-level approach.*

**Pipeline:**
1. Generic normalization (norm-v1) and a train-derived Indic→Latin token map (tmap-v1).
2. ret-v3 multi-channel candidate generation.
3. 90 pair features, including label-free target-competition features and bge-m3 cosines.
4. Stage-1 LightGBM (3-fold S1 OOF).
5. Cross-encoder on hard pairs (3-fold OOF).
6. Stage-2 LightGBM with collective features.
7. Direct-evidence specialist and a logistic blend.
8. Generic robust decode.

**Validation:** S1-level roles, with every model trained on FIT_POOL only (1,765,458 S1).
- Development metric: LEGACY_DEV_V1 (50,000 S1).
- Two sealed hold-outs: AUDIT_V2 (100,000) and FINAL_GATE_V2 (291,363).
- Robustness gate: leave-one-country-out (LOCO) runs, US→India and India→US, used as a proxy for the unseen country.

**Approach Type:** Hybrid — multi-view retrieval (blocking) + stacked gradient-boosted classifiers + fine-tuned cross-encoder reranker + learned blend and generic set-level decode  
**Core Innovation:** Several pieces work together:
- Bidirectional retrieval including target→S1 neural reverse search, for high recall at low candidate cost.
- Strictly out-of-fold stacking, where collective features model the competition between S1s for the same target.
- A label-free hard-pair band that focuses the cross-encoder and the direct-evidence specialist on uncertain pairs.
- A LOCO-validated disagreement gate and contested-ownership rule that protect precision under country shift.

---

## 3. Candidate Generation (Blocking)
*Describe how you reduced the comparison space to a manageable candidate set.*

- **Blocking keys used:** Retrieval runs per (country, source) unit; no single blocking key is used. The ret-v3 channels:
  - **Forward (S1 → target), hashed TF-IDF:**
    - address word unigrams, top-5
    - name-word ⊕ address-word, top-5
    - name char-3-grams ⊕ address words, top-10
  - **Reverse (target → S1):** name char-3 ⊕ address and name ⊕ address words, top-1, at most 10 per S1.
  - **Fallback:** name char-3 top-5 over address-poor targets (≤ 2 address tokens).
  - **Token-mapped:** name char-3 ⊕ address top-5 over non-Latin-name targets, after rewriting with the
    FIT-learned tmap-v1 (1,282 Indic→Latin token maps).
  - **bge-m3 neural reverse (exact cosine):**
    - combined name+address top-3 per target, at most 50 per S1
    - name top-1 per target, at most 3 per S1
- **Candidate pairs generated:**
  - Train: 107,448,519.
  - Test: **88,700,966** (51.2 per test S1; every test S1 has candidates). These are exactly the pairs in
    `output/candidate_pairs.tsv`.
  - Development set (LEGACY_DEV_V1): mean 48.6 / median 46 / p95 73 / max 159 candidates per S1.
- **How you ensured true matches were not lost:**
  - Candidate recall was measured on LEGACY_DEV_V1 labels for every channel.
  - ret-v1 (forward only) 0.958 → ret-v2 (+reverse, fallback, mapped) 0.98362 → **ret-v3 (+neural reverse) 0.99132**.
    Moving from ret-v2 to ret-v3 recovered 1,330 of 2,829 missed true pairs and lost none.
  - Reverse retrieval lets every target look for its owner. That matters because S1s have up to 11 true
    targets, and a forward top-k would truncate them.
  - Segment recall: India 0.9868, US 0.9943, Indic↔Latin 0.9769, address-less targets 0.9132.
  - Of the remaining 1,499 missed pairs, 658 have address-less targets.

---

## 4. Matching Model

**Features used:**
- **Name features:**
  - hashed TF-IDF cosine (char-3 and word) and word overlap / containment
  - RapidFuzz ratio, token-sort, token-set, partial, Jaro-Winkler, compact ratio
  - lengths and length ratio, exact match, non-Latin flags
  - per-S1 context gaps / ranks of the best scores
  - bge-m3 name cosine
- **Address features:**
  - word TF-IDF cosine, overlap / containment, RapidFuzz ratio / token-set / partial
  - missing-address flag, exact match, lengths
  - numeric-token agreement: first-number equality, overlap, Jaccard, coverage
  - bge-m3 address and combined cosines
  - specialist evidence:
    - first house / street number (exact, absolute and signed difference, 12 vs 12A suffix conflict)
    - numeric-set equality / symmetric difference, and a unit-like alphanumeric token agreement
    - address tokens present on only one side (IDF-weighted)
    - alphabetic-only, digit-free and LCS similarity
- **Other:**
  - **Retrieval provenance (21):** channel ranks and scores, reverse margins, neural reverse ranks / scores, source flags.
  - **Target competition (14, label-free, over all S1s competing for the target):** best / second similarity, margin, rank, candidate count, high-similarity competitors, ambiguity.
  - **Cross-encoder:** fine-tuned `BAAI/bge-reranker-v2-m3` score and its difference to Stage-1.
  - **Collective Stage-2 (18):** target-level best / second / margin / rank / gap / count ≥ 0.5 of the Stage-1 score; S1-level best / second / margin / gap / rank, counts ≥ 0.5 / 0.8 / 0.95, sibling max / mean, sources-confident.
  - **Specialist conflict flags:** strong name + number conflict, strong address + name conflict, strong embedding / CE / Stage-2 score + conflict.

**Model type:**
- **Stage-1:** LightGBM on 90 features.
  - Parameters: lr 0.05, 63 leaves, min 100 per leaf, feature / bagging fraction 0.8, L2 1.0, deterministic,
    up to 10,000 rounds with early stopping on a 10% S1 hold-out.
  - Training: 3-fold S1-level out-of-fold on FIT_POOL (best iterations 6,305 / 6,084 / 6,342).
- **Cross-encoder:** `BAAI/bge-reranker-v2-m3` (Apache-2.0, ≈ 568M parameters, revision
  `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`).
  - Fine-tuned per fold on up to 1M label-free "hard" training pairs: 1 epoch, batch 32, lr 2e-5, bf16, max length 128.
  - Text format: `[S1 NAME] … [S1 ADDRESS] …` / `[TARGET NAME] … [TARGET ADDRESS] …`.
- **Stage-2:** LightGBM, 3-fold cross-fit on 110 features (best iterations 400 / 461 / 370).
- **Direct-evidence specialist:** regularized LightGBM (31 leaves, min 500 per leaf, L2 10), 3-fold OOF on the hard-pair band.
- **Final score:** logistic regression fitted on FIT out-of-fold band rows over logit(Stage-2), the standardized CE score and logit(specialist).
- **Embeddings:** `BAAI/bge-m3` (MIT, 567.8M parameters, revision
  `5617a9f61b028005a4858fdac845db406aefb181`) for retrieval and cosine features.

**Threshold selection method:**
- A single global threshold was tuned for entity-level macro F0.5 on LEGACY_DEV_V1 (**t = 0.65**).
  Its cross-fitted estimate (tune on one half, score the other) is within 0.0001 of the tuned value.
- **Disagreement gate (V3.1):** when Stage-1 p < 0.5, the final score must be ≥ t + 0.20. It was selected
  from a 12-point grid by leave-one-country-out robustness, with a LEGACY loss ≤ 0.0003.
- **Ownership:** a target kept by more than one S1 is dropped for all of them. The rule was chosen on the
  full labeled training population (2.2M S1): the owner is identified correctly only 63% of the time,
  below the ≈ 70% break-even point under F0.5.
- Nothing is country-specific. Source-specific (S2 vs S3) thresholds were tested and brought no gain.

---

## 5. Results & Error Analysis

- **F_0.5 Score (macro):**
  - **0.99019** on LEGACY_DEV_V1 (50,000 held-out training S1; macro precision 0.99670, macro recall 0.97384).
  - **Public leaderboard: 0.985378.**
  - LOCO robustness (models trained on one country, evaluated on the other; development only):
    US→India 0.94506, India→US 0.94127.
- **Common false positives (wrong merges):**
  - Records at the **same address with a different business name** (e.g., two companies at "3001 Queens Chapel Road").
  - **Near-identical names with a different unit or house number** ("812 vs 821 Ajanta Shopping Centre", "267 vs 26 Ganesh Phadnvis Bhavan").
  - Name-only targets shared by several **distinct same-name entities**.

  The direct-evidence specialist and drop-contested ownership target these. False positives are rare
  (pair precision 0.9988 on LEGACY).
- **Common false negatives (missed matches):**
  - **84% of the remaining false negatives are targets with an empty address.** 97.6% of them belong to
    S1s that already have another correctly matched target. The same name is used by several distinct
    entities, so a name-only target is inherently ambiguous: sibling-, cross-source- and core-name evidence
    all failed to separate them (≈ 6% precision).
  - 0.87% of true pairs are never retrieved; 658 of those 1,499 have address-less targets.

---

## 6. Conclusion
*Summarize your approach, key achievements, and lessons learned in 2-3 sentences.*

High-recall bidirectional retrieval, strictly out-of-fold stacking, a fine-tuned multilingual
cross-encoder and a small direct-evidence specialist lift macro F0.5 considerably:
- Development set: 0.955 (single model) → **0.990**.
- Public leaderboard: 0.94 → **0.985378**.

We did this without external data or hand-written country rules. The main lessons:
- Candidate recall and out-of-fold discipline mattered most.
- Leave-one-country-out validation was essential for choosing precision-protecting decode rules that
  transfer to an unseen country.
- The remaining errors are dominated by genuinely ambiguous name-only targets.

---

## Appendix

### A. Code Artefacts
*Your complete, runnable code ships in the submission zip under
`code/business_entity_resolution/` (all source in `src/`, with a `README.md` and
`requirements.txt`). Summarise its structure and the entry point(s) to reproduce
`output/matching_results.tsv` and `output/candidate_pairs.tsv` here.*

`code/business_entity_resolution/` contains:
- `src/`: 34 Python files, the exact local-import closure of the final pipeline, plus the `run_pipeline.py` orchestrator.
- `README.md`: hardware, installation, dataset layout, stage-by-stage commands, runtimes, seeds, model revisions, compliance.
- `requirements.txt`: exact pins, Python 3.10.

Entry point (from `code/business_entity_resolution/`, with the official dataset under `dataset/` or `$BER_ROOT/dataset/`):

```bash
pip install -r requirements.txt
python -m src.run_pipeline --list            # 47 ordered stages
python -m src.run_pipeline --gpu0 cuda:0     # train side then test side → output/*.tsv
```

**Main modules:**
- Normalization: `preprocessing.py`. Splits: `split.py`.
- Retrieval: `blocking.py`, `retrieval_v2.py`, `retrieval_v3.py`, `embeddings.py`.
- Candidate + feature caches: `pair_cache_v2.py`, `pair_cache_v3.py`, `features.py`.
- Competition / embedding features: `hybrid.py`, `neural_v2.py`.
- Stage-1 / cross-encoder / Stage-2: `stack_v3.py`, `cross_encoder.py`.
- Specialist and final blend: `v4_dualce.py`.
- Test inference and decode: `test_hybrid.py`, `robust_v31.py`.

**Verification:**
- The package code re-fits the final blend (identical coefficients) and regenerates both output files
  **byte-for-byte** from the frozen fold models and caches.
- sha256 of `matching_results.tsv`: c4e4d8b4599f55bde4126765a17a3a5f9a8a0bf7b50d941b977f53df7f99f3ce.

**Compliance:**
- No external data, business lookups, geocoding or internet augmentation; no test labels; no country-specific rules.
- The only learned mapping (tmap-v1) uses training labels.
- Test records are used only for inference and the label-free population statistics described in the README.
- Pretrained models: `BAAI/bge-m3` (MIT) and `BAAI/bge-reranker-v2-m3` (Apache-2.0), both at pinned revisions and far below 8B parameters.

### B. Additional Results
*Include any additional charts, graphs, or detailed results.*

**Development ladder** (LEGACY_DEV_V1 macro F0.5; public leaderboard where submitted):

| System | Key change | LEGACY F0.5 | Public |
|---|---|---|---|
| EXP-003 | Single LightGBM, forward retrieval (ret-v1) | 0.95485 | ≈ 0.94 |
| EXP-005F | Full training pool, 10k rounds | 0.96153 | 0.949 |
| HYB-FULL-1 | ret-v2 + competition + bge-m3 cosines + 2-stage stack | 0.97978 | — |
| HYB-FULL-V3 | ret-v3 + fine-tuned cross-encoder + 3-fold Stage-2 | 0.99014 | 0.984 (with winner-takes-all ownership) |
| V3.1-ROBUST | + disagreement gate + drop-contested ownership | 0.98991 | 0.985 |
| **V4-DIRECT-ROBUST (final)** | + direct-evidence specialist blend | **0.99019** | **0.985378** |

Paired S1 bootstrap (10,000 reps) of the final system against V3.1-ROBUST on LEGACY: +0.00028
[+0.00012, +0.00044]. HYB-FULL-V3 against HYB-FULL-1: +0.01036 [+0.00973, +0.01097].

**Leave-one-country-out robustness** (thresholds tuned on the source country):

| Direction | V3 + ownership | V3.1 rule | Final (V4-DIRECT-ROBUST) |
|---|---|---|---|
| US → India | 0.93995 | 0.94248 | 0.94506 |
| India → US | 0.93301 | 0.93869 | 0.94127 |

**Tested and rejected** (not part of the final model):

| Idea | Outcome |
|---|---|
| XGBoost Stage-1 | +0.00025, not credible |
| Semantic-competition / cross-field / address-quality feature families | no gain |
| Isotonic / Platt calibration | Brier and F0.5 unchanged |
| Expected-F0.5 top-k decoder | +0.00003, n.s. |
| Second cross-encoder `mmarco-mMiniLMv2` | not complementary: −0.00001 to −0.00007 |
| Accent folding of CE input | LEGACY-neutral, tiny test effect |
| S2/S3-specific thresholds | +0.000004 on training OOF |
| Cross-source triangle consistency | no separation |
| Core-name (legal-suffix-invariant) rescue | 30–50% precision |
| Synthetic domain augmentation | not run: the measured style shift is already absorbed by normalization |
