# Business Entity Resolution: Amazon ML Challenge 2026

Matching noisy business records across three data sources, with no shared IDs and one country that never appears in the training data.

**Author:** Mudit Kumar · **Team:** MoonWalkers · **Teammates:** Reehan Sharma, Vedika Jain

| Result | Value |
|---|---|
| **Public leaderboard rank (all India)** | **421** |
| **Public leaderboard score (macro F0.5)** | **0.985378** |
| Held-out development score (macro F0.5) | 0.99019 |
| Development macro precision / recall | 0.99670 / 0.97384 |
| Candidate recall before matching | 99.13% at about 49 candidates per record |

## The problem

The same business can appear in several databases with a different spelling, a shuffled address or another script. The task is to find which records describe the same real-world business.

- **Source 1** is the clean reference list. For each of its records, find every matching record in **Source 2** and **Source 3**. There may be none, one or many.
- Each record has only an ID, a business name, an address and a country.
- Training data covers the US and India. The test set adds **France**, which has no training examples.
- External data, business lookups and geocoding are not allowed. Models must be MIT or Apache-2.0 licensed, with at most 8 billion parameters.

| Split | Source 1 | Source 2 | Source 3 | Countries |
|---|---|---|---|---|
| Train | 2,206,821 | 5,034,616 | 5,285,603 | US, India |
| Test | 1,732,544 | 4,887,273 | 5,082,316 | India, US, France (15% of Source 1) |

**Metric.** F0.5 is calculated for each Source 1 record and then averaged. It penalises a wrong match more than a missed one. A record with no true match scores 1 only if the prediction is empty.

```
F0.5 = (1.25 × Precision × Recall) / (0.25 × Precision + Recall)
```

The organisers' full statement is in [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md).

## My approach

Comparing every pair is not feasible, so the pipeline first finds a short list of candidates, then scores them with increasingly expensive models.

```mermaid
flowchart TD
    A[Raw records] --> B[Normalise names and addresses]
    B --> C[Candidate retrieval<br/>TF-IDF in both directions + bge-m3 embeddings]
    C --> D[Stage 1: LightGBM<br/>90 pair features]
    D -->|uncertain pairs| E[Fine-tuned cross-encoder<br/>bge-reranker-v2-m3]
    D --> F[Stage 2: LightGBM<br/>110 features]
    E --> F
    F -->|uncertain pairs| G[Direct-evidence model<br/>and logistic blend]
    F --> H[Decision rules]
    G --> H
    H --> I[Final matches]
```

1. **Retrieve candidates.** TF-IDF search runs from Source 1 to the targets and back again. Extra channels handle records with little or no address and names in Indic scripts, and `bge-m3` embeddings recover matches that share few words. This leaves 88.7 million test pairs, about 51 per record.
2. **Score each pair.** A LightGBM model uses 90 features: name and address similarity, number agreement, retrieval ranks, embedding similarity, and how strongly other records compete for the same target.
3. **Re-read the uncertain pairs.** A `bge-reranker-v2-m3` cross-encoder, fine-tuned on hard training pairs, reads both records together.
4. **Judge pairs in context.** A second LightGBM model adds the cross-encoder score and compares each pair with the other candidates for the same record and target.
5. **Check direct evidence.** A small specialist model looks at conflicts such as different house numbers, units or unmatched words. A logistic regression blends it with the earlier scores.
6. **Decide cautiously.** A pair is kept if its score is at least 0.65, or 0.85 if Stage 1 gave it less than 0.5. A target claimed by more than one Source 1 record is dropped.

Models that feed a later stage are trained in three folds split by Source 1 record, so later stages learn from out-of-fold predictions. There are no country-specific rules.

## Results

| Version | Main change | Development F0.5 | Public F0.5 |
|---|---|---|---|
| EXP-003 | One LightGBM model, forward retrieval only | 0.95485 | ≈ 0.94 |
| EXP-005F | Full training pool, longer training | 0.96153 | 0.949 |
| HYB-FULL-1 | Reverse retrieval, competition features, embeddings, two stages | 0.97978 | not submitted |
| HYB-FULL-V3 | Neural retrieval and fine-tuned cross-encoder | 0.99014 | 0.984 * |
| V3.1-ROBUST | Cautious decision rules | 0.98991 | 0.985 |
| **V4-DIRECT-ROBUST (final)** | Direct-evidence model and blend | **0.99019** | **0.985378** |

\* Submitted with an added rule that gives each target to its highest-scoring record.

**Unseen countries.** To estimate performance on a country with no training data, I trained on one country and tested on the other:

| Train → test | F0.5 |
|---|---|
| US → India | 0.94506 |
| India → US | 0.94127 |

**How to read these numbers.** The development score comes from 50,000 Source 1 records kept out of model training. The score threshold and several design choices were tuned on them, so it is slightly optimistic. The public leaderboard is the independent check.

**What still goes wrong.** Most missed matches are records with an empty address (84% when measured on HYB-FULL-V3). When several businesses share a name, the name alone cannot separate them.

**What did not help:** XGBoost, a second cross-encoder, probability calibration, separate thresholds per source, and matching on core names without legal suffixes. [Decision.md](Decision.md) records each experiment and why it was kept or dropped.

## Repository layout

| Path | Contents |
|---|---|
| [MoonWalkers_submission/](MoonWalkers_submission/) | Final pipeline and the methodology document |
| [src/](src/) | Development code, including experiments that were dropped |
| [models/](models/) | Metrics and settings for each experiment |
| [analysis/](analysis/) | Data analysis and result checks |
| [tests/](tests/) | Unit tests |
| [Decision.md](Decision.md) | Full experiment and decision log |

## Running it

The dataset, trained models and submission files are not in this repository. Place the official data under `MoonWalkers_submission/code/business_entity_resolution/dataset/`, then run:

```bash
cd MoonWalkers_submission/code/business_entity_resolution
conda create -n moonwalkers python=3.10 pip -y && conda activate moonwalkers
pip install -r requirements.txt
python -m src.run_pipeline --list          # show the stages
python -m src.run_pipeline --gpu0 cuda:0   # run everything
```

A full run needs about 250 GB of disk and a 40 GB GPU. I used a machine with 252 GB of RAM and two NVIDIA A100s. Expect about 15 hours with parallel jobs, or 24 hours on one GPU. The [pipeline README](MoonWalkers_submission/code/business_entity_resolution/README.md) covers each stage.

The final step was reproduced byte for byte from the saved models. The full training run has not been repeated from scratch.

**Pretrained models:** [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) (MIT) and [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) (Apache-2.0).
