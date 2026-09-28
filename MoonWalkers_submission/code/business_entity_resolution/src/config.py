"""Central configuration.

Every experiment-specific value lives here so that runs are reproducible from the
serialized config alone. Paths are resolved relative to the repository root so the
pipeline works from any working directory.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Working root holding dataset/, artifacts/, manifests/, models/, output/ (and utils/ for the organizer
# validator). Defaults to the package directory; override with the BER_ROOT environment variable.
ROOT = Path(os.environ.get("BER_ROOT") or Path(__file__).resolve().parents[1]).resolve()

NORMALIZATION_VERSION = "norm-v1"


@dataclass
class Paths:
    root: Path = ROOT
    dataset: Path = ROOT / "dataset"
    cache: Path = ROOT / "artifacts" / "cache"
    models: Path = ROOT / "models"
    output: Path = ROOT / "output"

    def source_tsv(self, split: str, source: int) -> Path:
        return self.dataset / split / f"{split}_source{source}.tsv"

    def ground_truth_tsv(self) -> Path:
        return self.dataset / "train" / "train_ground_truth.tsv"

    def normalized(self, split: str, source: int) -> Path:
        return self.cache / NORMALIZATION_VERSION / split / f"source{source}.parquet"

    def split_manifest(self, seed: int) -> Path:
        return self.cache / "splits" / f"split_seed{seed}.parquet"


@dataclass
class SplitConfig:
    seed: int = 2026
    validation_fraction: float = 0.20
    # Fixed-size development subsets drawn (seeded) from each fold. Retrieval always
    # searches the FULL Source-2/3 corpus of the country, so distractor density is
    # realistic even though only a subset of S1 queries is scored.
    fit_dev_size: int = 100_000
    val_dev_size: int = 50_000


@dataclass
class ChannelConfig:
    """One retrieval channel: an analyzer over one field plus a top-k search."""

    name: str
    field: str  # "name" or "addr" ("" for combined channels)
    analyzer: str  # "word" or "char3" ("" for combined channels)
    # 0 = vectorize only (used for features / as a component), no retrieval.
    top_k: int
    # Terms whose document frequency exceeds this fraction of the (country, source)
    # corpus are dropped from the inverted index. They carry little identity signal
    # and dominate retrieval cost. They are still used for pair features.
    max_df_frac: float = 0.01
    min_max_df: int = 2_000
    # Combined channel: equal-weight concatenation of earlier channels' vectors.
    components: tuple[str, ...] = ()


@dataclass
class BlockingConfig:
    # Config A from the EXP-001 blocking study (DEC-009): 95.8% val-dev recall at
    # 26.8 candidates per S1. Name-only channels are vectorized (features and
    # components) but not searched: on their own they add little recall per candidate.
    channels: list[ChannelConfig] = field(
        default_factory=lambda: [
            ChannelConfig("name_char3", "name", "char3", top_k=0),
            ChannelConfig("name_word", "name", "word", top_k=0),
            ChannelConfig("addr_word", "addr", "word", top_k=5),
            ChannelConfig("name_addr_word", "", "", top_k=5, components=("name_word", "addr_word")),
            ChannelConfig("char3_addr", "", "", top_k=10, components=("name_char3", "addr_word")),
        ]
    )
    hash_features: int = 2**22
    # Queries are processed in blocks to bound memory.
    query_block: int = 200_000
    # Corpus rows per retrieval shard (cache locality only; results are identical
    # for any value because top-k lists are merged under one total order).
    shard_docs: int = 131_072


@dataclass
class ModelConfig:
    family: str = "lightgbm"
    params: dict = field(
        default_factory=lambda: {
            "objective": "binary",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbose": -1,
            "num_threads": 8,
            "seed": 2026,
            "deterministic": True,
        }
    )
    num_boost_round: int = 2000
    early_stopping_rounds: int = 50
    # Fraction of fit-dev S1 entities held out (by entity) for early stopping only.
    early_stopping_fraction: float = 0.10
    # Random fraction of negative candidate pairs kept for training (all positives
    # kept). Negatives are the real blocked candidates, so they stay realistic; the
    # rate exists only to bound memory. 1.0 = no subsampling. Validation always
    # scores the full candidate set.
    train_negative_rate: float = 1.0


@dataclass
class ThresholdConfig:
    grid_start: float = 0.05
    grid_stop: float = 0.95
    grid_step: float = 0.01
    default: float = 0.5  # replaced by the validation-tuned value


@dataclass
class PipelineConfig:
    experiment_id: str = "EXP-002"
    paths: Paths = field(default_factory=Paths)
    split: SplitConfig = field(default_factory=SplitConfig)
    blocking: BlockingConfig = field(default_factory=BlockingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    n_jobs: int = 8

    def to_json(self) -> str:
        def default(value):
            if isinstance(value, Path):
                return value.as_posix()
            raise TypeError(type(value))

        return json.dumps(asdict(self), indent=2, default=default)
