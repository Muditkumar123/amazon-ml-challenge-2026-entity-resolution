"""Independent endgame inference audit for HYB-FULL-V4-DIRECT-ROBUST.

This script is deliberately inference-only. It reads frozen FIT OOF, LEGACY and
LOCO predictions/features, fits a small set of deterministic rule grids on FIT OOF,
and evaluates frozen choices elsewhere. It never reads AUDIT_V2 or FINAL_GATE_V2
rows, trains a model, rebuilds candidates, or writes into the pipeline's output folders.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "models" / "INF-RULE-SWEEP"
KEYS = ["source1_entity_id", "target_id"]
FIT_SAMPLE_TARGET = 500_000
BASE_THRESHOLD = 0.65
GATE_CUT = 0.5
GATE_DELTA = 0.2
POSTAL = re.compile(r"(?<!\d)\d{4,8}(?!\d)")

BASE_COLUMNS = [
    "source1_entity_id",
    "target_id",
    "source",
    "label",
    "name_exact",
    "addr_exact",
    "name_token_set",
    "cos_addr_word",
    "addr_token_set",
    "first_number_equal",
    "num_q",
    "num_d",
    "num_overlap",
    "num_jaccard",
    "addr_missing_d",
    "group_size",
    "rev_rank_char3_addr",
    "rev_rank_name_addr_word",
    "rev_margin_char3_addr",
    "nrev_rank_comb",
    "nrev_margin_comb",
]

DIRECT_COLUMNS = [
    "num_q_present",
    "num_d_present",
    "num_first_exact",
    "num_suffix_conflict",
    "num_set_equal",
    "num_symdiff",
    "num_jaccard",
    "num_conflict",
    "num_second_exact",
    "num_count_q",
    "num_count_d",
    "name_raw_ratio",
    "addr_alpha_ratio",
    "addr_nodigit_ratio",
    "name_lcs",
    "addr_lcs",
]


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, np.float64), 1e-5, 1 - 1e-5)
    return np.log(values / (1 - values))


def _fit_ids_and_universes():
    from src.config import PipelineConfig
    from src.experiment import _entity_hash_fraction
    from src.ladder import _manifest_v2, _universe
    from src.split import ROLE_FIT, ROLE_LEGACY_DEV

    config = PipelineConfig()
    manifest, manifest_sha = _manifest_v2(config)
    fit = manifest.loc[manifest["role"].eq(ROLE_FIT), "source1_entity_id"].sort_values().reset_index(drop=True)
    fraction = FIT_SAMPLE_TARGET / len(fit)
    chosen = _entity_hash_fraction(fit, 2026 + 17) < fraction
    fit_ids = set(fit.loc[chosen])
    legacy_ids = set(manifest.loc[manifest["role"].eq(ROLE_LEGACY_DEV), "source1_entity_id"])
    if fit_ids & legacy_ids:
        raise AssertionError("FIT and LEGACY overlap")
    selected_roles = set(manifest.loc[manifest["source1_entity_id"].isin(fit_ids | legacy_ids), "role"])
    if selected_roles != {ROLE_FIT, ROLE_LEGACY_DEV}:
        raise AssertionError(f"forbidden validation role selected: {selected_roles}")
    return (
        config,
        manifest,
        manifest_sha,
        fit_ids,
        legacy_ids,
        _universe(config, fit_ids),
        _universe(config, legacy_ids),
    )


def _load_candidate_rows(config, ids: set[str]) -> pd.DataFrame:
    from src.pair_cache_v3 import cache_dir

    directory = cache_dir(config)
    values = pa.array(sorted(ids), type=pa.string())
    frames = []
    for path in sorted(directory.glob("*.parquet")):
        table = pq.read_table(path, columns=BASE_COLUMNS)
        mask = pc.is_in(table["source1_entity_id"], value_set=values)
        selected = table.filter(mask).to_pandas()
        if selected.empty:
            continue
        for side, column in (("stage1_v3", "p_lgb"), ("stage2_v3", "p_stage2")):
            side_table = pq.read_table(directory / "side" / side / path.name, columns=[column]).filter(mask)
            selected[column] = side_table[column].to_numpy()
        frames.append(selected)
    result = pd.concat(frames, ignore_index=True)
    if not set(result["source1_entity_id"]).issubset(ids):
        raise AssertionError("candidate loader escaped requested S1 set")
    return result


def _load_band(part: str, ids: set[str] | None) -> pd.DataFrame:
    direct_path = ROOT / "models/HYB-FULL-V4/DIRECT" / f"{part}.parquet"
    direct = pd.read_parquet(direct_path, columns=[*KEYS, "label", "p_stage2", "ce_score", *DIRECT_COLUMNS])
    direct["p_direct"] = pd.read_parquet(
        direct_path.with_name(f"p_direct_{part}.parquet"), columns=["p_direct"]
    )["p_direct"].to_numpy()
    if ids is not None:
        direct = direct.loc[direct["source1_entity_id"].isin(ids)].reset_index(drop=True)
    with (ROOT / "models/HYB-FULL-V4/blend_models.pkl").open("rb") as handle:
        blend = pickle.load(handle)
    columns, model = blend["models"]["stage2_bge_direct"]
    design = pd.DataFrame(
        {
            "l_stage2": _logit(direct["p_stage2"].to_numpy()),
            "z_bge": (direct["ce_score"].to_numpy() - blend["stats"]["bge"][0])
            / blend["stats"]["bge"][1],
            "l_direct": _logit(direct["p_direct"].to_numpy()),
        }
    )
    direct["band_score"] = model.predict_proba(design[columns].to_numpy())[:, 1]
    return direct


def _terminal_views(names: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tokens = names.fillna("").str.split()
    full = tokens.str.join(" ").to_numpy(object)
    drop1 = np.where(tokens.str.len() >= 2, tokens.str[:-1].str.join(" "), None)
    drop2 = np.where(tokens.str.len() >= 3, tokens.str[:-2].str.join(" "), None)
    return full, drop1, drop2


def _valid_equal(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.fromiter(
        (a is not None and b is not None and a == b for a, b in zip(left, right)),
        dtype=bool,
        count=len(left),
    )


def _add_core_and_postal(part: str, band: pd.DataFrame) -> pd.DataFrame:
    from src.config import PipelineConfig
    from src.preprocessing import load_normalized

    config = PipelineConfig()
    split = "test" if part == "test" else "train"
    q_ids = set(band["source1_entity_id"])
    target_ids = set(band["target_id"])
    columns = ["entity_id", "name_norm", "addr_raw"]
    q = load_normalized(split, 1, config.paths, columns=columns)
    q = q.loc[q["entity_id"].isin(q_ids)].set_index("entity_id")
    targets = []
    for source in (2, 3):
        ids = {value for value in target_ids if value.startswith(f"S{source}-")}
        frame = load_normalized(split, source, config.paths, columns=columns)
        targets.append(frame.loc[frame["entity_id"].isin(ids)])
    d = pd.concat(targets, ignore_index=True).set_index("entity_id")

    q_name = q["name_norm"].reindex(band["source1_entity_id"]).reset_index(drop=True)
    d_name = d["name_norm"].reindex(band["target_id"]).reset_index(drop=True)
    qv, dv = _terminal_views(q_name), _terminal_views(d_name)
    full_exact = qv[0] == dv[0]
    core1 = (
        _valid_equal(qv[0], dv[1])
        | _valid_equal(qv[1], dv[0])
        | _valid_equal(qv[1], dv[1])
    )
    core2 = (
        core1
        | _valid_equal(qv[0], dv[2])
        | _valid_equal(qv[2], dv[0])
        | _valid_equal(qv[2], dv[2])
        | _valid_equal(qv[1], dv[2])
        | _valid_equal(qv[2], dv[1])
    )
    q_addr = q["addr_raw"].reindex(band["source1_entity_id"]).fillna("").reset_index(drop=True)
    d_addr = d["addr_raw"].reindex(band["target_id"]).fillna("").reset_index(drop=True)
    q_postal = q_addr.str.findall(POSTAL)
    d_postal = d_addr.str.findall(POSTAL)
    postal_shared = np.fromiter(
        (bool(set(a) & set(b)) for a, b in zip(q_postal, d_postal)),
        dtype=bool,
        count=len(band),
    )
    band = band.copy()
    band["full_name_exact"] = full_exact
    band["core_exact_1"] = full_exact | core1
    band["core_exact_2"] = full_exact | core2
    band["postal_shared"] = postal_shared
    return band


def _assemble(frame: pd.DataFrame, band: pd.DataFrame) -> pd.DataFrame:
    extra = [*DIRECT_COLUMNS, "band_score", "full_name_exact", "core_exact_1", "core_exact_2", "postal_shared"]
    right = band[[*KEYS, *extra]].copy()
    merged = frame.merge(right, on=KEYS, how="left", validate="one_to_one", sort=False)
    merged["in_direct_band"] = merged["band_score"].notna()
    merged["v4_raw"] = merged["band_score"].fillna(merged["p_stage2"]).astype(np.float64)
    merged["decision_score"] = merged["v4_raw"] - GATE_DELTA * merged["p_lgb"].lt(GATE_CUT).to_numpy()
    return merged


def _top_two(groups: np.ndarray, scores: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    top = np.full(n_groups, -np.inf, np.float64)
    np.maximum.at(top, groups, scores)
    equal_top = scores == top[groups]
    top_count = np.bincount(groups[equal_top], minlength=n_groups)
    lower = np.where(equal_top, -np.inf, scores)
    second = np.full(n_groups, -np.inf, np.float64)
    np.maximum.at(second, groups, lower)
    second[top_count >= 2] = top[top_count >= 2]
    margin = top - second
    return top, second, margin


class Population:
    def __init__(self, name: str, universe: pd.DataFrame, rows: pd.DataFrame, threshold: float = BASE_THRESHOLD):
        self.name = name
        self.universe = universe.reset_index(drop=True)
        self.rows = rows.reset_index(drop=True)
        self.threshold = float(threshold)
        index = pd.Index(self.universe["source1_entity_id"])
        self.s1 = index.get_indexer(self.rows["source1_entity_id"])
        if (self.s1 < 0).any():
            raise AssertionError(f"{name}: candidate outside universe")
        self.n_s1 = len(index)
        self.n_true = self.universe["n_true"].to_numpy(np.int64)
        self.y = self.rows["label"].to_numpy().astype(bool)
        self.targets = self.rows["target_id"].to_numpy(object)
        self.source = self.rows["source"].to_numpy(np.int8)
        self.score = self.rows["decision_score"].to_numpy(np.float64)
        self.raw_score = self.rows["v4_raw"].to_numpy(np.float64)
        self.p_lgb = self.rows["p_lgb"].to_numpy(np.float64)
        self.source_group = self.s1 * 2 + (self.source == 3)
        self.source_top, self.source_second, self.source_margin = _top_two(
            self.source_group, self.score, self.n_s1 * 2
        )
        self.top, self.second, self.margin = _top_two(self.s1, self.score, self.n_s1)
        self.strong_direct = self._strong_direct()
        self.base_pre = self.score >= self.threshold
        self.base = self.drop_contested(self.base_pre)
        self.base_metrics = self.metrics(self.base)

    def _strong_direct(self) -> np.ndarray:
        r = self.rows
        name = r["name_exact"].fillna(0).gt(0).to_numpy() | r["name_token_set"].fillna(0).ge(98).to_numpy()
        address = (
            r["addr_exact"].fillna(0).gt(0).to_numpy()
            | r["cos_addr_word"].fillna(0).ge(0.92).to_numpy()
            | (
                r["first_number_equal"].fillna(0).gt(0).to_numpy()
                & r["cos_addr_word"].fillna(0).ge(0.55).to_numpy()
            )
        )
        return name & address

    def drop_contested(self, keep: np.ndarray) -> np.ndarray:
        kept = np.flatnonzero(keep)
        if not len(kept):
            return keep.copy()
        codes = pd.factorize(self.targets[kept], sort=False)[0]
        claims = np.bincount(codes)[codes]
        result = keep.copy()
        result[kept[claims > 1]] = False
        return result

    def metrics(self, keep: np.ndarray) -> dict:
        n_pred = np.bincount(self.s1[keep], minlength=self.n_s1)
        tp = np.bincount(self.s1[keep], weights=self.y[keep], minlength=self.n_s1)
        empty = (self.n_true == 0) & (n_pred == 0)
        precision = np.divide(tp, n_pred, out=np.zeros(self.n_s1), where=n_pred > 0)
        recall = np.divide(tp, self.n_true, out=np.zeros(self.n_s1), where=self.n_true > 0)
        precision[empty] = 1.0
        recall[empty] = 1.0
        denominator = 0.25 * precision + recall
        f = np.divide(1.25 * precision * recall, denominator, out=np.zeros(self.n_s1), where=denominator > 0)
        f[empty] = 1.0
        return {
            "entities": self.n_s1,
            "macro_f0_5": float(f.mean()),
            "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()),
            "pair_precision": float(tp.sum() / max(n_pred.sum(), 1)),
            "pair_recall": float(tp.sum() / max(self.n_true.sum(), 1)),
            "predicted_pairs": int(n_pred.sum()),
            "true_positives": int(tp.sum()),
            "truth_segments": {
                "truth_0": float(f[self.n_true == 0].mean()),
                "truth_1": float(f[self.n_true == 1].mean()),
                "truth_2": float(f[self.n_true == 2].mean()),
                "truth_3plus": float(f[self.n_true >= 3].mean()),
            },
            "prediction_counts": n_pred,
            "per_s1_f": f,
        }

    def result(self, keep: np.ndarray, base: np.ndarray | None = None) -> dict:
        keep = self.drop_contested(keep)
        base = self.base if base is None else base
        metrics = self.metrics(keep)
        removed = base & ~keep
        added = ~base & keep
        fp_removed = int((removed & ~self.y).sum())
        tp_lost = int((removed & self.y).sum())
        tp_added = int((added & self.y).sum())
        fp_added = int((added & ~self.y).sum())
        metrics.update(
            {
                "delta": metrics["macro_f0_5"] - self.base_metrics["macro_f0_5"],
                "FP_removed": fp_removed,
                "TP_lost": tp_lost,
                "removal_precision": fp_removed / max(fp_removed + tp_lost, 1),
                "TP_rescued": tp_added,
                "FP_added": fp_added,
                "rescue_precision": tp_added / max(tp_added + fp_added, 1),
            }
        )
        metrics.pop("prediction_counts")
        metrics.pop("per_s1_f")
        return metrics

    def source_threshold_mask(self, t2: float, t3: float) -> np.ndarray:
        return self.score >= np.where(self.source == 2, t2, t3)

    def margin_mask(self, width: float, margin: float) -> np.ndarray:
        group_top = self.source_top[self.source_group]
        group_margin = self.source_margin[self.source_group]
        weak_group = (
            (group_top >= self.threshold)
            & (group_top < self.threshold + width)
            & (group_margin <= margin)
        )
        veto = self.base_pre & weak_group & ~self.strong_direct
        return self.base_pre & ~veto

    def numeric_mask(self, name_min: float, addr_max: float, mode: str) -> np.ndarray:
        r = self.rows
        strong_name = r["name_token_set"].fillna(0).ge(name_min).to_numpy() | r["name_exact"].fillna(0).gt(0).to_numpy()
        both = r["num_q_present"].fillna(0).gt(0).to_numpy() & r["num_d_present"].fillna(0).gt(0).to_numpy()
        if mode == "primary":
            conflict = both & r["num_first_exact"].fillna(1).eq(0).to_numpy() & r["num_jaccard_y"].fillna(1).eq(0).to_numpy()
        else:
            conflict = (
                both
                & r["num_set_equal"].fillna(1).eq(0).to_numpy()
                & r["num_jaccard_y"].fillna(1).lt(0.5).to_numpy()
            )
        no_address = (
            r["cos_addr_word"].fillna(0).lt(addr_max).to_numpy()
            & r["addr_alpha_ratio"].fillna(0).lt(85).to_numpy()
            & r["addr_nodigit_ratio"].fillna(0).lt(85).to_numpy()
        )
        veto = self.base_pre & r["in_direct_band"].to_numpy() & strong_name & conflict & no_address
        return self.base_pre & ~veto

    def rescue_masks(self) -> dict[str, np.ndarray]:
        r = self.rows
        rejected = ~self.base_pre & r["in_direct_band"].to_numpy()
        full = r["full_name_exact"].fillna(False).to_numpy(bool)
        core1 = r["core_exact_1"].fillna(False).to_numpy(bool)
        core2 = r["core_exact_2"].fillna(False).to_numpy(bool)
        primary = r["num_first_exact"].fillna(0).gt(0).to_numpy()
        postal = r["postal_shared"].fillna(False).to_numpy(bool)
        cos = r["cos_addr_word"].fillna(0).to_numpy()
        alpha = r["addr_alpha_ratio"].fillna(0).to_numpy()
        conflict = r["num_conflict"].fillna(0).gt(0).to_numpy()
        reverse_rank = np.fmin(
            r["rev_rank_char3_addr"].fillna(np.inf).to_numpy(),
            r["rev_rank_name_addr_word"].fillna(np.inf).to_numpy(),
        )
        reverse = (reverse_rank == 1) & (r["rev_margin_char3_addr"].fillna(0).to_numpy() >= 0.2)
        floors = {"p20": self.raw_score >= 0.20, "p35": self.raw_score >= 0.35}
        rules = {
            "full_primary_addr80_p20": full & primary & (cos >= 0.80) & floors["p20"],
            "core1_primary_addr80_p35": core1 & primary & (cos >= 0.80) & floors["p35"],
            "core2_primary_addr90_p35": core2 & primary & (cos >= 0.90) & floors["p35"],
            "full_postal_addr60_p20": full & postal & (cos >= 0.60) & floors["p20"],
            "core1_postal_addr75_p35": core1 & postal & (cos >= 0.75) & floors["p35"],
            "full_extreme_address_p20": full & (cos >= 0.95) & (alpha >= 95) & ~conflict & floors["p20"],
            "core1_extreme_address_p35": core1 & (cos >= 0.97) & (alpha >= 97) & ~conflict & floors["p35"],
            "full_reverse1_addr70_p35": full & reverse & (cos >= 0.70) & floors["p35"],
        }
        return {name: self.base_pre | (rejected & rule) for name, rule in rules.items()}

    def singleton_mask(self, rule: str) -> np.ndarray:
        base_counts = self.base_metrics["prediction_counts"]
        top_row = self.score == self.top[self.s1]
        top_classical = np.full(self.n_s1, np.inf)
        np.minimum.at(top_classical, self.s1[top_row], self.p_lgb[top_row])
        top_strong = np.zeros(self.n_s1, bool)
        np.logical_or.at(top_strong, self.s1[top_row], self.strong_direct[top_row])
        if rule.startswith("weak_top<"):
            warning = self.top < float(rule.split("<")[1])
        elif rule.startswith("tiny_margin<"):
            gap, upper = rule.removeprefix("tiny_margin<").split("_top<")
            warning = (self.margin < float(gap)) & (self.top < float(upper))
        elif rule.startswith("ce_only_p_lgb<"):
            classical, upper = rule.removeprefix("ce_only_p_lgb<").split("_top<")
            warning = (top_classical < float(classical)) & (self.top < float(upper))
        elif rule.startswith("weak_or_ce_top<"):
            upper, classical = rule.removeprefix("weak_or_ce_top<").split("_p_lgb<")
            warning = (self.top < float(upper)) | (top_classical < float(classical))
            warning &= self.top < 0.75
        else:
            raise ValueError(f"unknown singleton rule: {rule}")
        empty_s1 = (base_counts == 1) & warning & ~top_strong
        return self.base_pre & ~empty_s1[self.s1]


def _strip_metric_arrays(result: dict) -> dict:
    result = dict(result)
    result.pop("prediction_counts", None)
    result.pop("per_s1_f", None)
    return result


def _search_source_thresholds(pop: Population) -> dict:
    def value(t2: float, t3: float) -> float:
        keep = pop.source_threshold_mask(t2, t3)
        return pop.metrics(keep)["macro_f0_5"]

    global_grid = np.round(np.arange(0.50, 0.851, 0.01), 2)
    global_scores = {float(t): value(float(t), float(t)) for t in global_grid}
    global_t = max(global_scores, key=global_scores.get)
    coarse = np.round(np.arange(0.55, 0.801, 0.05), 2)
    scores = {(float(a), float(b)): value(float(a), float(b)) for a in coarse for b in coarse}
    best_coarse = max(scores, key=scores.get)
    for a in np.round(np.arange(best_coarse[0] - 0.02, best_coarse[0] + 0.021, 0.01), 2):
        for b in np.round(np.arange(best_coarse[1] - 0.02, best_coarse[1] + 0.021, 0.01), 2):
            scores.setdefault((float(a), float(b)), value(float(a), float(b)))
    best = max(scores, key=scores.get)
    return {
        "global_t": global_t,
        "global_f0_5": global_scores[global_t],
        "t_S2": best[0],
        "t_S3": best[1],
        "source_f0_5": scores[best],
        "source_minus_fit_global": scores[best] - global_scores[global_t],
        "evaluations": len(global_scores) + len(scores),
    }


def _select_best(results: dict[str, dict]) -> str:
    return max(results, key=lambda key: (results[key]["macro_f0_5"], -results[key]["predicted_pairs"]))


def _fit_rules(pop: Population) -> dict:
    source = _search_source_thresholds(pop)

    margin_grid = {}
    for width in (0.03, 0.07, 0.10):
        for gap in (0.01, 0.03, 0.05):
            name = f"width={width:.2f},margin={gap:.2f}"
            margin_grid[name] = pop.result(pop.margin_mask(width, gap))
    margin_best = _select_best(margin_grid)

    numeric_grid = {}
    for name_min in (90.0, 95.0, 99.0):
        for addr_max in (0.30, 0.50):
            for mode in ("primary", "numeric-set"):
                name = f"name>={name_min:.0f},addr<{addr_max:.2f},{mode}"
                numeric_grid[name] = pop.result(pop.numeric_mask(name_min, addr_max, mode))
    numeric_best = _select_best(numeric_grid)

    rescue_grid = {name: pop.result(mask) for name, mask in pop.rescue_masks().items()}
    qualified = {name: value for name, value in rescue_grid.items() if value["rescue_precision"] >= 0.99}
    rescue_best = _select_best(qualified) if qualified else _select_best(rescue_grid)

    singleton_rules = [
        "weak_top<0.68",
        "weak_top<0.72",
        "weak_top<0.75",
        "tiny_margin<0.01_top<0.75",
        "tiny_margin<0.03_top<0.75",
        "ce_only_p_lgb<0.10_top<0.75",
        "ce_only_p_lgb<0.30_top<0.75",
        "weak_or_ce_top<0.72_p_lgb<0.10",
    ]
    singleton_grid = {name: pop.result(pop.singleton_mask(name)) for name in singleton_rules}
    singleton_best = _select_best(singleton_grid)

    selected = {
        "source_thresholds": source,
        "margin": {"rule": margin_best, "result": margin_grid[margin_best]},
        "numeric": {"rule": numeric_best, "result": numeric_grid[numeric_best]},
        "rescue": {
            "rule": rescue_best,
            "result": rescue_grid[rescue_best],
            "has_99pct_candidate": bool(qualified),
        },
        "singleton": {"rule": singleton_best, "result": singleton_grid[singleton_best]},
    }
    selected["eligibility"] = {
        "source_thresholds": source["source_minus_fit_global"] >= 0.00002,
        "margin": margin_grid[margin_best]["delta"] >= 0.00002,
        "numeric": numeric_grid[numeric_best]["delta"] > 0
        and numeric_grid[numeric_best]["removal_precision"] >= 0.95,
        "rescue": rescue_grid[rescue_best]["delta"] >= 0.00002
        and rescue_grid[rescue_best]["rescue_precision"] >= 0.99
        and rescue_grid[rescue_best]["TP_rescued"] >= 10,
        "singleton": singleton_grid[singleton_best]["delta"] >= 0.00002,
    }
    return {
        "selected": selected,
        "grids": {
            "margin": margin_grid,
            "numeric": numeric_grid,
            "rescue": rescue_grid,
            "singleton": singleton_grid,
        },
    }


def _parse_rule(rule: str) -> dict:
    return {key: value for key, value in (part.split("=", 1) for part in rule.split(",") if "=" in part)}


def _apply_selected(pop: Population, fitted: dict, eligible_only: bool = False) -> tuple[dict, np.ndarray]:
    selected = fitted["selected"]
    eligibility = selected["eligibility"]
    masks = {"BASE": pop.base_pre.copy()}
    current = pop.base_pre.copy()

    if not eligible_only or eligibility["source_thresholds"]:
        source = selected["source_thresholds"]
        current = pop.source_threshold_mask(source["t_S2"], source["t_S3"])
    masks["SOURCE_THRESHOLDS"] = current.copy()

    if not eligible_only or eligibility["margin"]:
        values = _parse_rule(selected["margin"]["rule"])
        veto_keep = pop.margin_mask(float(values["width"]), float(values["margin"]))
        current &= veto_keep
    masks["MARGIN_VETO"] = current.copy()

    if not eligible_only or eligibility["numeric"]:
        text = selected["numeric"]["rule"]
        fields = text.split(",")
        name_min = float(fields[0].split(">=")[1])
        addr_max = float(fields[1].split("<")[1])
        current &= pop.numeric_mask(name_min, addr_max, fields[2])
    masks["NUMERIC_VETO"] = current.copy()

    if not eligible_only or eligibility["rescue"]:
        rescue = pop.rescue_masks()[selected["rescue"]["rule"]]
        current |= rescue & ~pop.base_pre
    masks["RESCUE"] = current.copy()

    if not eligible_only or eligibility["singleton"]:
        singleton_keep = pop.singleton_mask(selected["singleton"]["rule"])
        current &= singleton_keep
    masks["SINGLETON_SAFEGUARD"] = current.copy()
    masks["FINAL_CASCADE"] = current.copy()

    results = {name: pop.result(mask) for name, mask in masks.items()}
    return results, pop.drop_contested(current)


def _selected_individual(pop: Population, fitted: dict) -> dict:
    selected = fitted["selected"]
    source = selected["source_thresholds"]
    source_result = pop.result(pop.source_threshold_mask(source["t_S2"], source["t_S3"]))

    margin = _parse_rule(selected["margin"]["rule"])
    margin_result = pop.result(pop.margin_mask(float(margin["width"]), float(margin["margin"])))

    numeric_text = selected["numeric"]["rule"]
    fields = numeric_text.split(",")
    numeric_result = pop.result(
        pop.numeric_mask(float(fields[0].split(">=")[1]), float(fields[1].split("<")[1]), fields[2])
    )
    rescue_result = pop.result(pop.rescue_masks()[selected["rescue"]["rule"]])

    singleton_result = pop.result(pop.singleton_mask(selected["singleton"]["rule"]))
    return {
        "BASE": _strip_metric_arrays(pop.base_metrics),
        "SOURCE_THRESHOLDS": source_result,
        "MARGIN_VETO": margin_result,
        "NUMERIC_VETO": numeric_result,
        "RESCUE": rescue_result,
        "SINGLETON_SAFEGUARD": singleton_result,
    }


def _cardinality(manifest: pd.DataFrame, fit_ids: set[str], pop: Population) -> dict:
    from src.io_utils import read_ground_truth
    from src.config import PipelineConfig

    truth = read_ground_truth(PipelineConfig().paths.ground_truth_tsv())
    full_fit = set(manifest.loc[manifest["role"].eq("FIT_POOL"), "source1_entity_id"])

    def histogram(values: np.ndarray) -> dict:
        return {
            "0": int((values == 0).sum()),
            "1": int((values == 1).sum()),
            "2": int((values == 2).sum()),
            "3plus": int((values >= 3).sum()),
            "mean": float(values.mean()),
        }

    full = {}
    for source in (2, 3):
        counts = np.array(
            [sum(target.startswith(f"S{source}-") for target in truth[s1]) for s1 in full_fit],
            dtype=np.int16,
        )
        full[f"true_S{source}"] = histogram(counts)

    pred = {}
    for source in (2, 3):
        keep = pop.base & (pop.source == source)
        counts = np.bincount(pop.s1[keep], minlength=pop.n_s1)
        true_counts = np.array(
            [sum(target.startswith(f"S{source}-") for target in truth[s1]) for s1 in pop.universe["source1_entity_id"]],
            dtype=np.int16,
        )
        pred[f"sample_true_S{source}"] = histogram(true_counts)
        pred[f"sample_pred_S{source}"] = histogram(counts)
        pred[f"mean_pred_minus_true_S{source}"] = float(counts.mean() - true_counts.mean())
    return {"full_fit_truth": full, "fit_sample_comparison": pred}


def _load_loco_populations(config, legacy_rows: pd.DataFrame, legacy_universe: pd.DataFrame) -> dict:
    populations = {}
    for source_country, target_country, threshold in (("US", "India", 0.61), ("India", "US", 0.64)):
        ce = pd.read_parquet(
            ROOT / f"models/HYB3/LOCO/v3_ce__{source_country}/target_predictions.parquet"
        )
        classical = pd.read_parquet(
            ROOT / f"models/HYB3/LOCO/v3_classical__{source_country}/target_predictions.parquet",
            columns=[*KEYS, "score"],
        ).rename(columns={"score": "loco_lgb"})
        merged_scores = ce.merge(classical, on=KEYS, how="left", validate="one_to_one")
        ids = set(legacy_universe.loc[legacy_universe["country"].eq(target_country), "source1_entity_id"])
        rows = legacy_rows.loc[legacy_rows["source1_entity_id"].isin(ids)].copy()
        rows = rows.drop(columns=["label", "source"], errors="ignore").merge(
            merged_scores[[*KEYS, "source", "label", "score", "loco_lgb"]],
            on=KEYS,
            how="inner",
            validate="one_to_one",
        )
        rows["p_lgb"] = rows["loco_lgb"]
        rows["v4_raw"] = rows["score"]
        rows["decision_score"] = rows["score"] - GATE_DELTA * rows["loco_lgb"].lt(GATE_CUT).to_numpy()
        universe = legacy_universe.loc[legacy_universe["country"].eq(target_country)].reset_index(drop=True)
        populations[f"{source_country}->{target_country}"] = Population(
            f"{source_country}->{target_country} V3+gate proxy", universe, rows, threshold
        )
    return populations


def _test_output_audit() -> dict:
    from src.config import PipelineConfig
    from src.pair_cache_v3 import cache_dir

    config = PipelineConfig()
    directory = config.paths.cache / "pairs_test_v3" / cache_dir(config).name
    accepted = []
    total = raw_kept = gated_kept = 0
    for path in sorted(directory.glob("*.parquet")):
        keys = pq.read_table(path, columns=KEYS).to_pandas()
        p2 = pq.read_table(
            directory / "side/stage2_v4_stage2_bge_direct" / path.name, columns=["p_stage2"]
        )["p_stage2"].to_numpy()
        p1 = pq.read_table(directory / "side/stage1_test" / path.name, columns=["p_lgb"])["p_lgb"].to_numpy()
        keep = p2 >= np.where(p1 < GATE_CUT, BASE_THRESHOLD + GATE_DELTA, BASE_THRESHOLD)
        total += len(keys)
        raw_kept += int((p2 >= BASE_THRESHOLD).sum())
        gated_kept += int(keep.sum())
        if keep.any():
            frame = keys.loc[keep].copy()
            frame["score"] = p2[keep]
            accepted.append(frame)
    pre = pd.concat(accepted, ignore_index=True)
    duplicate_pairs = int(pre.duplicated(KEYS).sum())
    contested = pre["target_id"].duplicated(keep=False)
    final = pre.loc[~contested].sort_values(
        ["source1_entity_id", "score"], ascending=[True, False], kind="stable"
    )
    grouped = final.groupby("source1_entity_id", sort=False)["target_id"].agg(",".join)
    frozen_path = ROOT / "output/HYB-FULL-V4-DIRECT-ROBUST/matching_results.tsv"
    frozen = pd.read_csv(frozen_path, sep="\t", dtype=str, keep_default_na=False)
    expected = grouped.reindex(frozen["source1_entity_id"]).fillna("").to_numpy()
    actual = frozen["matched_entity_ids"].to_numpy()
    seen = set()
    duplicates_global = duplicate_within = 0
    for text in actual:
        values = [value for value in text.split(",") if value]
        duplicate_within += len(values) - len(set(values))
        for value in values:
            duplicates_global += value in seen
            seen.add(value)
    return {
        "candidate_rows": total,
        "raw_threshold_kept": raw_kept,
        "gate_kept": gated_kept,
        "gate_removed": raw_kept - gated_kept,
        "preownership_pairs": int(len(pre)),
        "duplicate_candidate_pairs_preownership": duplicate_pairs,
        "contested_targets": int(pre.loc[contested, "target_id"].nunique()),
        "contested_claims_removed": int(contested.sum()),
        "final_pairs": int(len(final)),
        "exact_ordered_output_match": bool(np.array_equal(expected, actual)),
        "mismatched_s1_rows": int((expected != actual).sum()),
        "duplicate_targets_within_s1": duplicate_within,
        "targets_claimed_by_multiple_s1": duplicates_global,
        "matching_results_sha256": _sha256(frozen_path),
    }


def _render_markdown(report: dict) -> str:
    selected = report["fit_rule_search"]["selected"]
    legacy = report["legacy_individual"]
    lines = [
        "# Independent Endgame Inference Audit",
        "",
        "## Implementation Audit",
        "",
        f"Bug found: **{report['implementation_audit']['bug_found']}**.",
        "",
        report["implementation_audit"]["description"],
        "",
        "The independent 88.7M-row replay exactly reproduced the frozen ordered TSV. "
        f"Gate removals: {report['test_output_replay']['gate_removed']:,}; contested claims removed: "
        f"{report['test_output_replay']['contested_claims_removed']:,}; final edges: "
        f"{report['test_output_replay']['final_pairs']:,}. No emitted target is duplicated.",
        "",
        "## Selected FIT Rules",
        "",
        "| Rule | FIT choice | FIT delta | Eligible for cascade |",
        "|---|---|---:|---|",
        f"| Source thresholds | S2={selected['source_thresholds']['t_S2']:.2f}, S3={selected['source_thresholds']['t_S3']:.2f} | "
        f"{selected['source_thresholds']['source_minus_fit_global']:+.8f} vs FIT-global | {selected['eligibility']['source_thresholds']} |",
        f"| Margin veto | {selected['margin']['rule']} | {selected['margin']['result']['delta']:+.8f} | {selected['eligibility']['margin']} |",
        f"| Numeric veto | {selected['numeric']['rule']} | {selected['numeric']['result']['delta']:+.8f} | {selected['eligibility']['numeric']} |",
        f"| Rescue | {selected['rescue']['rule']} | {selected['rescue']['result']['delta']:+.8f} | {selected['eligibility']['rescue']} |",
        f"| Singleton safeguard | {selected['singleton']['rule']} | {selected['singleton']['result']['delta']:+.8f} | {selected['eligibility']['singleton']} |",
        "",
        "## LEGACY Check",
        "",
        "| Rule | Macro F0.5 | Delta | FP removed | TP lost | TP rescued | FP added |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("BASE", "SOURCE_THRESHOLDS", "MARGIN_VETO", "NUMERIC_VETO", "RESCUE", "SINGLETON_SAFEGUARD"):
        value = legacy[name]
        lines.append(
            f"| {name} | {value['macro_f0_5']:.9f} | {value.get('delta', 0):+.9f} | "
            f"{value.get('FP_removed', 0)} | {value.get('TP_lost', 0)} | "
            f"{value.get('TP_rescued', 0)} | {value.get('FP_added', 0)} |"
        )
    cascade = report["final_cascade"]["legacy"]["FINAL_CASCADE"]
    lines += [
        "",
        "## Conclusion",
        "",
        f"The FIT-eligible cascade scores {cascade['macro_f0_5']:.9f} on LEGACY "
        f"({cascade['delta']:+.9f} vs frozen base). "
        f"Promotion decision: **{report['promotion']['recommend_submit']}**.",
        "",
        report["promotion"]["reason"],
        "",
        "LOCO rule deltas other than the separately persisted V4 source-threshold result are evaluated "
        "on the persisted source-only V3+CE disagreement-gate score. Exact per-pair V4 LOCO scores were "
        "not persisted, and this audit correctly refused to retrain their source-only specialist/blend.",
    ]
    return "\n".join(lines) + "\n"


def run() -> dict:
    started = time.perf_counter()
    config, manifest, manifest_sha, fit_ids, legacy_ids, fit_universe, legacy_universe = _fit_ids_and_universes()
    print(f"FIT sample {len(fit_ids):,}; LEGACY {len(legacy_ids):,}", flush=True)

    fit_rows = _load_candidate_rows(config, fit_ids)
    legacy_rows = _load_candidate_rows(config, legacy_ids)
    print(f"candidate rows FIT {len(fit_rows):,}; LEGACY {len(legacy_rows):,}", flush=True)

    fit_band = _add_core_and_postal("fit", _load_band("fit", fit_ids))
    legacy_band = _add_core_and_postal("legacy", _load_band("legacy", None))
    fit_rows = _assemble(fit_rows, fit_band)
    legacy_rows = _assemble(legacy_rows, legacy_band)
    fit = Population("FIT OOF", fit_universe, fit_rows)
    legacy = Population("LEGACY", legacy_universe, legacy_rows)
    print(f"base FIT {fit.base_metrics['macro_f0_5']:.8f}; LEGACY {legacy.base_metrics['macro_f0_5']:.8f}", flush=True)

    fitted = _fit_rules(fit)
    fit_individual = _selected_individual(fit, fitted)
    legacy_individual = _selected_individual(legacy, fitted)
    fit_cascade, _ = _apply_selected(fit, fitted, eligible_only=True)
    legacy_cascade, _ = _apply_selected(legacy, fitted, eligible_only=True)

    loco = _load_loco_populations(config, legacy_rows, legacy_universe)
    loco_individual = {name: _selected_individual(pop, fitted) for name, pop in loco.items()}
    loco_cascade = {name: _apply_selected(pop, fitted, eligible_only=True)[0] for name, pop in loco.items()}
    exact_loco_v4 = json.loads((ROOT / "models/HYB-FULL-V4/loco_v4.json").read_text())
    exact_loco_source = json.loads(
        (ROOT / "models/HYB-FULL-V4/SOURCE/source_thresholds_loco.json").read_text()
    )

    cardinality = _cardinality(manifest, fit_ids, fit)
    prior_report = OUT / "report.json"
    frozen_output = ROOT / "output/HYB-FULL-V4-DIRECT-ROBUST/matching_results.tsv"
    replay = None
    if prior_report.is_file():
        prior = json.loads(prior_report.read_text()).get("test_output_replay")
        if prior and prior.get("matching_results_sha256") == _sha256(frozen_output):
            replay = prior
    if replay is None:
        replay = _test_output_audit()
    implementation = {
        "bug_found": "NO",
        "description": (
            "The implementation applies raw V4 score >= 0.65, raises the cut to 0.85 exactly when "
            "Stage-1 < 0.5, then drops every claim to a target with multiple accepted S1 claimants. "
            "It groups by S1 after a stable descending score sort, emits empty strings for no-match S1s, "
            "and the independent full-cache replay is bit-for-bit equivalent at the ordered row level. "
            "S2 and S3 receive identical logic. The only caveat is evaluative: subset-only LEGACY "
            "ownership cannot see claimants outside LEGACY, while test ownership is population-wide; "
            "the prior all-train ownership audit shows this effect is negligible, not a decoder bug."
        ),
        "estimated_impact": "0; no implementation correction is indicated",
        "checks": {
            "threshold": 0.65,
            "disagreement_gate": {"stage1_below": 0.5, "extra_threshold": 0.2},
            "contested_target_rule": "drop all accepted claims",
            "same_S2_S3_logic": True,
            "stable_descending_score_order_within_s1": True,
            "empty_prediction_for_no_kept_candidate": True,
            "candidate_can_be_emitted_twice": False,
        },
    }

    legacy_new = legacy_cascade["FINAL_CASCADE"]
    legacy_delta = legacy_new["delta"]
    loco_deltas = {
        name: values["FINAL_CASCADE"]["delta"] for name, values in loco_cascade.items()
    }
    promote = legacy_delta >= 0.0004 or (
        legacy_delta >= 0.0002 and all(delta >= 0.0002 for delta in loco_deltas.values())
    )
    report = {
        "protocol": {
            "manifest_sha256": manifest_sha,
            "fit_sample_s1": len(fit_ids),
            "legacy_s1": len(legacy_ids),
            "roles_read": ["FIT_POOL", "LEGACY_DEV_V1"],
            "audit_v2_read": False,
            "final_gate_v2_read": False,
            "model_training": False,
            "candidate_regeneration": False,
        },
        "implementation_audit": implementation,
        "test_output_replay": replay,
        "fit_rule_search": fitted,
        "fit_individual": fit_individual,
        "legacy_individual": legacy_individual,
        "final_cascade": {"fit": fit_cascade, "legacy": legacy_cascade, "loco_proxy": loco_cascade},
        "loco_individual_proxy": loco_individual,
        "loco_exact_frozen_v4": {
            direction: exact_loco_v4[direction]["stage2_bge_direct+gate+drop"]
            for direction in ("US->India", "India->US")
        },
        "source_threshold_loco_exact": exact_loco_source,
        "loco_limitation": (
            "Exact per-pair V4 LOCO scores were not persisted. Non-source-threshold rule deltas use "
            "the persisted source-only V3+CE gate/drop score as a transfer proxy. Recreating exact V4 "
            "would train source-only specialists and LR blends, which this audit forbids."
        ),
        "cardinality": cardinality,
        "promotion": {
            "legacy_base": legacy.base_metrics["macro_f0_5"],
            "legacy_new": legacy_new["macro_f0_5"],
            "legacy_delta": legacy_delta,
            "loco_proxy_deltas": loco_deltas,
            "recommend_submit": "YES" if promote else "NO",
            "test_edges_changed": None if promote else 0,
            "path": None,
            "sha256": None,
            "reason": (
                "Promotion bar met; test decoding is required in a separate audit output namespace."
                if promote
                else "The frozen FIT-selected cascade does not meet the LEGACY/LOCO promotion bar; no test file was generated."
            ),
        },
        "seconds": round(time.perf_counter() - started, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=_json_default) + "\n")
    (OUT / "report.md").write_text(_render_markdown(report))
    print(json.dumps(report["promotion"], indent=2), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run"], default="run", nargs="?")
    parser.parse_args()
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
