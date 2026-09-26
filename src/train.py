"""Model training and serialization."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import ModelConfig

META_COLUMNS = ["source1_entity_id", "target_id", "source", "label", "fold"]


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in META_COLUMNS]


def train_model(
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    valid_x: pd.DataFrame,
    valid_y: np.ndarray,
    config: ModelConfig,
    feature_names: list[str] | None = None,
    record: dict | None = None,
    weight: np.ndarray | None = None,
) -> lgb.Booster:
    """Gradient-boosted pair classifier with early stopping on an entity-disjoint split.

    ``train_x``/``valid_x`` may be DataFrames or float32 arrays (then pass
    ``feature_names`` so the saved model keeps the feature names).
    """

    if config.family != "lightgbm":
        raise ValueError(f"unsupported model family {config.family}")
    train_set = lgb.Dataset(train_x, label=train_y, weight=weight, feature_name=feature_names or "auto", free_raw_data=True)
    valid_set = lgb.Dataset(valid_x, label=valid_y, reference=train_set, free_raw_data=True)
    params = dict(config.params)
    params.setdefault("metric", ["binary_logloss", "auc"])
    return lgb.train(
        params,
        train_set,
        num_boost_round=config.num_boost_round,
        valid_sets=[valid_set],
        valid_names=["early_stopping"],
        callbacks=[
            lgb.early_stopping(config.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(100),
            *([_recorder(record)] if record is not None else []),
        ],
    )


def _recorder(record: dict):
    """Instrumentation only: remembers the last completed boosting round."""

    def _callback(env) -> None:
        record["last_iteration"] = env.iteration + 1

    _callback.order = 5  # runs before early stopping (order 30) raises
    return _callback


def save_model(booster: lgb.Booster, model_dir: Path, metadata: dict) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_dir / "model.txt"), num_iteration=booster.best_iteration)
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    importance = pd.DataFrame(
        {
            "feature": booster.feature_name(),
            "gain": booster.feature_importance("gain"),
            "split": booster.feature_importance("split"),
        }
    ).sort_values("gain", ascending=False)
    importance.to_csv(model_dir / "feature_importance.csv", index=False)


def load_model(model_dir: Path) -> tuple[lgb.Booster, dict]:
    booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
    metadata = json.loads((model_dir / "metadata.json").read_text())
    return booster, metadata
