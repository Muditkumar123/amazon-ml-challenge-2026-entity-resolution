"""Scoring, match selection and full test-set inference."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig


def score_candidates(booster, pairs: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    missing = [f for f in feature_names if f not in pairs.columns]
    if missing:
        raise ValueError(f"missing features: {missing}")
    return booster.predict(pairs[feature_names], num_iteration=booster.best_iteration or None).astype(np.float32)


def select_matches(
    s1_ids: np.ndarray,
    target_ids: np.ndarray,
    scores: np.ndarray,
    threshold: float | dict[str, float],
) -> dict[str, list[str]]:
    """Keep every candidate whose score clears the threshold.

    ``threshold`` may be a float or a per-source mapping {"S2": t2, "S3": t3} (the
    source is read from the target-id prefix). S1 entities with no surviving
    candidate get no entry, i.e. an empty (singleton) prediction.
    """

    if isinstance(threshold, dict):
        prefix = pd.Series(target_ids).str.slice(0, 2).to_numpy()
        cut = np.array([threshold[p] for p in prefix], dtype=np.float32) if len(prefix) else np.zeros(0)
        keep = scores >= cut
    else:
        keep = scores >= threshold
    matches: dict[str, list[str]] = {}
    for s1_id, target in zip(s1_ids[keep], target_ids[keep]):
        matches.setdefault(s1_id, []).append(target)
    return matches


def predict_test(config: PipelineConfig, model_dir: str | Path) -> dict:
    from .experiment import TEXT_COLUMNS, candidate_signature
    from .pairs import iter_unit_pairs
    from .preprocessing import load_normalized, preprocess_split
    from .submission import run_validator
    from .train import load_model

    started = time.perf_counter()
    model_dir = Path(model_dir)
    booster, metadata = load_model(model_dir)
    if metadata["candidate_signature"] != candidate_signature(config):
        raise ValueError(
            "blocking/normalization config differs from the one the model was trained with; "
            f"model={metadata['candidate_signature']} current={candidate_signature(config)}"
        )
    features = metadata["feature_names"]
    threshold = metadata["threshold"]

    preprocess_split("test", config.paths, n_jobs=config.n_jobs)
    s1_all = load_normalized("test", 1, config.paths, columns=["entity_id", "country"])
    countries = sorted(s1_all["country"].unique())
    config.paths.output.mkdir(parents=True, exist_ok=True)
    matching_path = config.paths.output / "matching_results.tsv"
    candidate_path = config.paths.output / "candidate_pairs.tsv"

    stats = {"countries": {}, "threshold": threshold, "model_dir": str(model_dir)}
    written = 0
    with open(matching_path, "w", encoding="utf-8", newline="\n") as match_out, open(
        candidate_path, "w", encoding="utf-8", newline="\n"
    ) as cand_out:
        match_out.write("source1_entity_id\tmatched_entity_ids\n")
        cand_out.write("source1_entity_id\tcandidate_entity_ids\n")
        for country in countries:
            country_started = time.perf_counter()
            queries = load_normalized("test", 1, config.paths, columns=TEXT_COLUMNS, country=country)
            n_queries = len(queries)
            q_parts, t_parts, s_parts = [], [], []
            for source in (2, 3):
                corpus = load_normalized("test", source, config.paths, columns=TEXT_COLUMNS, country=country)
                if len(corpus) == 0:
                    continue
                for pairs, _ in iter_unit_pairs(
                    queries, corpus, source, config.blocking, config.n_jobs, f"[predict] {country}"
                ):
                    if pairs.empty:
                        continue
                    q_parts.append(pairs["source1_entity_id"].to_numpy(object))
                    t_parts.append(pairs["target_id"].to_numpy(object))
                    s_parts.append(score_candidates(booster, pairs, features))
                    del pairs
                del corpus
                gc.collect()
            s1_ids = np.concatenate(q_parts) if q_parts else np.zeros(0, dtype=object)
            targets = np.concatenate(t_parts) if t_parts else np.zeros(0, dtype=object)
            scores = np.concatenate(s_parts) if s_parts else np.zeros(0, dtype=np.float32)
            del q_parts, t_parts, s_parts

            candidates: dict[str, list[str]] = {}
            for s1_id, target in zip(s1_ids, targets):
                candidates.setdefault(s1_id, []).append(target)
            matches = select_matches(s1_ids, targets, scores, threshold)
            for s1_id in queries["entity_id"]:
                cand_out.write(f"{s1_id}\t{','.join(candidates.get(s1_id, ()))}\n")
                match_out.write(f"{s1_id}\t{','.join(matches.get(s1_id, ()))}\n")
                written += 1
            stats["countries"][country] = {
                "s1": n_queries,
                "candidate_pairs": int(len(targets)),
                "candidates_per_s1": float(len(targets) / max(n_queries, 1)),
                "predicted_pairs": int(sum(len(v) for v in matches.values())),
                "empty_prediction_rate": float(1 - len(matches) / max(n_queries, 1)),
                "seconds": round(time.perf_counter() - country_started, 1),
            }
            print(f"[predict] {country}: {json.dumps(stats['countries'][country])}", flush=True)
            del s1_ids, targets, scores, candidates, matches, queries
            gc.collect()

    if written != len(s1_all):
        raise ValueError(f"wrote {written} rows but test Source 1 has {len(s1_all)} entities")
    stats["rows"] = written
    stats["seconds"] = round(time.perf_counter() - started, 1)
    stats["validator_exit_code"] = run_validator(config.paths, matching_path, candidate_path)
    (config.paths.output / "inference_report.json").write_text(json.dumps(stats, indent=2))
    return stats
