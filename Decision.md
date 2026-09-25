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

## Experiment Leaderboard

| ID | Date | Agent | Change | Validation Setup | Blocking Recall | Precision | Recall | Macro F0.5 | Runtime | Verdict |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| EXP-001 | 2026-09-25 | Audit | Proposed exact-normalized + char 3–5 gram TF-IDF candidate union | Planned entity-level S1 split; not run | — | — | — | — | — | Proposed, not executed |
| EXP-001 (executed) | 2026-09-25 | Pipeline | Retrieval-only study of the audit's A→D sequence plus word/combined channels, per-source k ∈ {5,10,20,30} grid (`src/blocking_study.py`) | val-dev 50,000 S1 (seed 2026) vs full per-country S2/S3 corpus | Audit D@k=10: 0.9392 @ 44.2 cands/S1; D@30: 0.9601 @ 120.9; frontier config A: 0.9578 @ 26.8 | — | — | — | ≈27 min (retrieval of 5 channels + exact) | Config A adopted (DEC-009); char-gram address channel not run (cost, DEC-009) |
| EXP-002 | 2026-09-25 | Pipeline | First end-to-end baseline: norm-v1, config-A blocking, feat-v1 (52 features), LightGBM, global threshold | fit-dev 100,000 S1 train / val-dev 50,000 S1 score, seed 2026; threshold tuned on val-dev, cross-fitted check | 0.9578 (26.9 cands/S1; oracle macro F0.5 0.9846) | pair 0.9848 / macro 0.9758 | pair 0.9101 / macro 0.9123 | **0.9553** @ t=0.69 (cross-fitted 0.9553; @0.5: 0.9515); singleton acc 0.9333; India 0.9345 / US 0.9691 | candidates+features 1,506 s; train+score 415 s | Baseline accepted; model hit 2,000-round cap |
| EXP-003 | 2026-09-25 | Pipeline | Engineering only: cache-sharded exact top-k search (131,072 docs/shard) + deterministic (score desc, doc asc) tie order; blocking/feature/model config unchanged | same as EXP-002 | 0.9578 (26.8 cands/S1; oracle 0.9846) | pair 0.9859 / macro 0.9765 | pair 0.9063 / macro 0.9089 | 0.9549 @ t=0.72 (cross-fitted 0.9545; @0.5: 0.9517); singleton acc 0.9369; India 0.9340 / US 0.9687 | candidates+features 503 s (vs 1,506 s); train+score 496 s | Accepted for speed. −0.0005 vs EXP-002 comes from ≈0.3% of candidate pairs changing with tie order plus retraining; within run-to-run noise, not claimed as better or worse. Model used for first test submission |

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
