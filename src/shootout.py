"""Model-family shootout, Tracks A/B (DEC-020): XGBoost, CatBoost and an MLP on feat-v1.

Every model uses the same all-S1 pair cache, the same nested FIT_POOL sample and the
same early-stopping entities as the LightGBM ladder point it is compared with, and is
evaluated on LEGACY_DEV_V1 with the DEC-012 threshold procedure. AUDIT_V2 and
FINAL_GATE_V2 are not read here. Runs in the separate ``ber310-shootout`` env.

    python -m src.shootout xgboost  --exp EXP-006B --train-s1 1000000 --reference models/EXP-005D
    python -m src.shootout catboost --exp EXP-006C --train-s1 1000000 --reference models/EXP-005D
    python -m src.shootout mlp      --exp EXP-006D --train-s1 1000000 --reference models/EXP-005D
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, PipelineConfig
from .experiment import _entity_hash_fraction, evaluate_validation
from .ladder import META, _feature_names, _manifest_v2, _universe, _vm_gb
from .pair_cache import load_pairs, pair_signature
from .split import ROLE_LEGACY_DEV, fit_sample_ids, role_ids

NONLATIN_COLUMNS = ("name_nonlatin_q", "name_nonlatin_d")
CPU_THREADS = 8  # CPU threads for data prep; set from --cpu-threads


def _load(config: PipelineConfig, train_s1: int | None, features: list[str]):
    manifest, manifest_sha = _manifest_v2(config)
    fit_ids = fit_sample_ids(manifest, train_s1)
    rows = load_pairs(config, fit_ids, columns=["source1_entity_id", "label", *features])
    es = _entity_hash_fraction(rows["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    y = rows["label"].to_numpy(np.int8)
    x = rows[features].to_numpy(np.float32)
    del rows
    gc.collect()
    legacy_ids = role_ids(manifest, ROLE_LEGACY_DEV)
    val = load_pairs(config, legacy_ids, columns=[*META, *features])
    universe = _universe(config, legacy_ids)
    return x, y, es, val, universe, manifest_sha, len(fit_ids)


# ---- Track A: XGBoost / CatBoost -------------------------------------------------------

def fit_xgboost(x, y, es, features, rounds, seed, device):
    import xgboost as xgb

    params = {
        "objective": "binary:logistic", "eval_metric": ["logloss", "auc"], "tree_method": "hist",
        "device": device, "eta": 0.05, "grow_policy": "lossguide", "max_leaves": 63, "max_depth": 0,
        "subsample": 0.8, "colsample_bytree": 0.8, "lambda": 1.0, "seed": seed, "max_bin": 256,
        "nthread": CPU_THREADS,
    }
    dtrain = xgb.QuantileDMatrix(x[~es], label=y[~es], feature_names=features)
    dvalid = xgb.QuantileDMatrix(x[es], label=y[es], feature_names=features, ref=dtrain)
    booster = xgb.train(params, dtrain, num_boost_round=rounds, evals=[(dvalid, "early_stopping")],
                        early_stopping_rounds=50, verbose_eval=250)
    info = {"params": params, "best_iteration": int(booster.best_iteration) + 1,
            "trees": int(booster.best_iteration) + 1, "leaves_per_tree_max": 63}

    def predict(frame: pd.DataFrame) -> np.ndarray:
        d = xgb.DMatrix(frame[features].to_numpy(np.float32), feature_names=features)
        return booster.predict(d, iteration_range=(0, booster.best_iteration + 1)).astype(np.float32)

    return booster, info, predict


def fit_catboost(x, y, es, features, rounds, seed, device):
    from catboost import CatBoostClassifier, Pool

    params = {
        "iterations": rounds, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 3.0,
        "loss_function": "Logloss", "eval_metric": "Logloss", "od_type": "Iter", "od_wait": 50,
        "random_seed": seed, "task_type": "GPU" if device == "cuda" else "CPU", "border_count": 254,
        "use_best_model": True, "verbose": 250, "thread_count": CPU_THREADS,
    }
    if device == "cuda":
        params["devices"] = "0"
    model = CatBoostClassifier(**params)
    model.fit(Pool(x[~es], y[~es], feature_names=features), eval_set=Pool(x[es], y[es], feature_names=features))
    info = {"params": params, "best_iteration": int(model.get_best_iteration()) + 1,
            "trees": int(model.tree_count_), "depth": params["depth"]}

    def predict(frame: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(frame[features].to_numpy(np.float32))[:, 1].astype(np.float32)

    return model, info, predict


# ---- Track B: MLP -----------------------------------------------------------------------

def fit_mlp(x, y, es, features, rounds, seed, device):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    train_x, valid_x = x[~es], x[es]
    nan_cols = np.flatnonzero(np.isnan(train_x).any(axis=0))
    fill = np.nanmedian(train_x[:, nan_cols], axis=0) if len(nan_cols) else np.zeros(0, np.float32)

    def prepare(matrix: np.ndarray) -> np.ndarray:
        indicators = np.isnan(matrix[:, nan_cols]).astype(np.float32)
        filled = matrix.copy()
        for j, col in enumerate(nan_cols):
            column = filled[:, col]
            column[np.isnan(column)] = fill[j]
        return np.concatenate([filled, indicators], axis=1)

    tx = prepare(train_x)
    mean, std = tx.mean(axis=0), tx.std(axis=0) + 1e-6
    tx = (tx - mean) / std
    vx = (prepare(valid_x) - mean) / std
    dev = torch.device(device)
    t_x = torch.from_numpy(tx.astype(np.float32)).to(dev)
    t_y = torch.from_numpy(y[~es].astype(np.float32)).to(dev)
    v_x = torch.from_numpy(vx.astype(np.float32)).to(dev)
    v_y = torch.from_numpy(y[es].astype(np.float32)).to(dev)
    del tx, vx

    n_in = t_x.shape[1]
    model = nn.Sequential(
        nn.BatchNorm1d(n_in),
        nn.Linear(n_in, 256), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(128, 64), nn.GELU(),
        nn.Linear(64, 1),
    ).to(dev)
    positives = float(t_y.sum())
    pos_weight = float(np.sqrt((len(t_y) - positives) / positives))  # moderate re-weighting
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=dev))
    eval_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    max_epochs = max(1, rounds)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    batch = 8192
    best, best_state, best_epoch, patience, history = np.inf, None, 0, 0, []
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(t_y), device=dev)
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(t_x[idx]).squeeze(1), t_y[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(v_x[s:s + 65536]).squeeze(1) for s in range(0, len(v_y), 65536)])
            valid_loss = float(eval_fn(logits, v_y))
        history.append({"epoch": epoch + 1, "valid_logloss": valid_loss})
        print(f"[mlp] epoch {epoch + 1} valid_logloss {valid_loss:.5f}", flush=True)
        if valid_loss < best - 1e-5:
            best, best_epoch, patience = valid_loss, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 3:
                break
    model.load_state_dict(best_state)
    model.eval()
    info = {
        "architecture": "BN-256-GELU-DO0.1-128-GELU-DO0.1-64-GELU-1",
        "inputs": int(n_in), "nan_indicator_columns": [features[c] for c in nan_cols],
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "pos_weight": pos_weight, "optimizer": "AdamW lr 2e-3 wd 1e-4 cosine", "batch": batch,
        "best_epoch": best_epoch, "best_iteration": best_epoch, "best_valid_logloss": best, "history": history,
    }

    def predict(frame: pd.DataFrame) -> np.ndarray:
        matrix = (prepare(frame[features].to_numpy(np.float32)) - mean) / std
        out = []
        with torch.no_grad():
            for s in range(0, len(matrix), 262144):
                chunk = torch.from_numpy(matrix[s:s + 262144].astype(np.float32)).to(dev)
                out.append(torch.sigmoid(model(chunk).squeeze(1)).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    return model, info, predict


def calibration(scores: np.ndarray, labels: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(scores, edges) - 1, 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        m = which == b
        if not m.any():
            continue
        conf, acc = float(scores[m].mean()), float(labels[m].mean())
        ece += m.mean() * abs(conf - acc)
        table.append({"bin": b, "n": int(m.sum()), "mean_score": conf, "positive_rate": acc})
    return {"ece": float(ece), "bins": table}


# ---- Pair-level error comparison against LightGBM ----------------------------------------

def error_comparison(val: pd.DataFrame, new_scores: np.ndarray, new_t: float, ref: pd.DataFrame,
                     ref_t: float, universe: pd.DataFrame) -> dict:
    ref = ref.set_index(["source1_entity_id", "target_id"])["score"]
    keys = pd.MultiIndex.from_frame(val[["source1_entity_id", "target_id"]])
    ref_scores = ref.reindex(keys).to_numpy()
    if np.isnan(ref_scores).any():
        raise ValueError("reference predictions do not cover the same candidate pairs")
    label = val["label"].to_numpy().astype(bool)
    new_pred, ref_pred = new_scores >= new_t, ref_scores >= ref_t
    new_ok, ref_ok = new_pred == label, ref_pred == label
    country = val["source1_entity_id"].map(dict(zip(universe["source1_entity_id"], universe["country"]))).to_numpy()

    def collisions(pred: np.ndarray) -> np.ndarray:
        targets = val["target_id"].to_numpy()[pred]
        counts = pd.Series(targets).value_counts()
        flag = np.zeros(len(val), dtype=bool)
        flag[np.flatnonzero(pred)] = pd.Series(targets).map(counts).to_numpy() > 1
        return flag

    segments = {
        "all": np.ones(len(val), dtype=bool),
        "India": country == "India",
        "US": country == "US",
        "indic_latin_mismatch": (val["name_nonlatin_q"].to_numpy() != val["name_nonlatin_d"].to_numpy()),
        "us_missing_address": (country == "US") & ((val["addr_missing_d"].to_numpy() == 1) | (val["addr_len_q"].to_numpy() == 0)),
        "true_pairs_below_lgb_threshold": label & (ref_scores < ref_t),
        "collision_cases": collisions(new_pred) | collisions(ref_pred),
    }
    out = {}
    for name, m in segments.items():
        out[name] = {
            "pairs": int(m.sum()),
            "LIGHTGBM_CORRECT_NEW_MODEL_WRONG": int((m & ref_ok & ~new_ok).sum()),
            "NEW_MODEL_CORRECT_LIGHTGBM_WRONG": int((m & new_ok & ~ref_ok).sum()),
            "BOTH_CORRECT": int((m & new_ok & ref_ok).sum()),
            "BOTH_WRONG": int((m & ~new_ok & ~ref_ok).sum()),
        }
    out["score_correlation"] = {
        "pearson": float(np.corrcoef(new_scores, ref_scores)[0, 1]),
        "spearman": float(pd.Series(new_scores).rank().corr(pd.Series(ref_scores).rank())),
    }
    return out


def compare(reference: Path, exps: list[str], out: Path, lgb_threads: int = 8) -> pd.DataFrame:
    """Model-comparison table on LEGACY_DEV_V1 with paired S1 bootstrap deltas vs LightGBM."""

    import lightgbm as lgb

    from .conflict_study import paired_bootstrap
    from .ladder import _per_s1_f
    from .train import load_model

    config = PipelineConfig()
    manifest, _ = _manifest_v2(config)
    universe = _universe(config, role_ids(manifest, ROLE_LEGACY_DEV))
    country = universe["country"].to_numpy()
    features = _feature_names(config)
    ref_report = json.loads((reference / "report.json").read_text())
    ref_pred = pd.read_parquet(reference / "legacy_dev_predictions.parquet")
    ref_f = _per_s1_f(universe, ref_pred, ref_pred["score"].to_numpy() >= ref_report["validation"]["threshold"])

    booster, _ = load_model(reference)
    val = load_pairs(config, role_ids(manifest, ROLE_LEGACY_DEV), columns=[*META, *features])
    started = time.perf_counter()
    booster.predict(val[features], num_threads=lgb_threads)
    lgb_infer = time.perf_counter() - started
    dump = booster.dump_model()
    lgb_leaves = sum(tree["num_leaves"] for tree in dump["tree_info"])

    def row(name, report, family, device, params, train_s, infer_s, per_s1):
        v = report["validation"]
        m = v["at_tuned_threshold"]
        delta = per_s1 - ref_f
        boot = paired_bootstrap(delta, 10_000, config.split.seed + 23) if name != "LightGBM" else None
        return {
            "MODEL": name, "FAMILY": family, "TRAIN_S1": report.get("train_s1") or report["training"]["sample_s1"],
            "FEATURES": "feat-v1 (52)", "PARAMETERS": params, "GPU/CPU": device,
            "BEST_THRESHOLD": v["threshold"], "MACRO_F0_5": m["macro_f0_5"],
            "MACRO_PRECISION": m["macro_precision"], "MACRO_RECALL": m["macro_recall"],
            "PAIR_PRECISION": m["pair_precision"], "PAIR_RECALL": m["pair_recall"],
            "SINGLETON_ACC": m["singleton_accuracy"],
            "INDIA_F0_5": v["macro_f0_5_by_country"]["India"], "US_F0_5": v["macro_f0_5_by_country"]["US"],
            "TRAIN_TIME_S": train_s, "INFERENCE_TIME_S": infer_s,
            "DELTA_VS_LIGHTGBM": float(delta.mean()),
            "DELTA_CI95": boot["ci95"] if boot else None,
            "DELTA_INDIA": float(delta[country == "India"].mean()), "DELTA_US": float(delta[country == "US"].mean()),
        }

    rows = [row("LightGBM", ref_report, "lightgbm", f"CPU {ref_report['threads']['lightgbm']} threads",
                f"{len(dump['tree_info'])} trees / {lgb_leaves} leaves", ref_report["training"]["train_seconds"],
                round(lgb_infer, 1), ref_f)]
    for exp in exps:
        model_dir = config.paths.models / exp
        report = json.loads((model_dir / "report.json").read_text())
        pred = pd.read_parquet(model_dir / "legacy_dev_predictions.parquet")
        per_s1 = _per_s1_f(universe, pred, pred["score"].to_numpy() >= report["validation"]["threshold"])
        info = report["model"]
        params = (f"{info['parameters']} weights" if "parameters" in info
                  else f"{info.get('trees')} trees" + (f", depth {info['depth']}" if "depth" in info else ", <=63 leaves"))
        device = f"GPU A100 + {report.get('cpu_threads', '?')} CPU threads" if report["device"] == "cuda" else "CPU"
        rows.append(row(f"{exp} {report['family']}", report, report["family"], device, params,
                        report["runtime_seconds"]["train"], report["runtime_seconds"]["legacy_dev_inference"], per_s1))
    table = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".json").write_text(json.dumps({"reference": str(reference.relative_to(ROOT)),
                                                    "lightgbm_inference_threads": lgb_threads,
                                                    "rows": rows}, indent=2, default=str))
    print(table.drop(columns=["FEATURES"]).to_string(index=False), flush=True)
    return table


FITTERS = {"xgboost": fit_xgboost, "catboost": fit_catboost, "mlp": fit_mlp}


def run(family: str, exp_id: str, train_s1: int | None, reference: Path, rounds: int, device: str) -> dict:
    config = PipelineConfig()
    model_dir = config.paths.models / exp_id
    if model_dir.exists():
        raise SystemExit(f"{model_dir} exists; refusing to overwrite")
    features = _feature_names(config)
    started = time.perf_counter()
    x, y, es, val, universe, manifest_sha, sample_s1 = _load(config, train_s1, features)
    load_seconds = time.perf_counter() - started
    train_started = time.perf_counter()
    _, info, predict = FITTERS[family](x, y, es, features, rounds, config.split.seed, device)
    train_seconds = time.perf_counter() - train_started
    train_pos, train_rows = int(y.sum()), int(len(y))
    del x, y
    gc.collect()

    infer_started = time.perf_counter()
    val["score"] = predict(val)
    infer_seconds = time.perf_counter() - infer_started
    validation, sweep = evaluate_validation(val, universe, config)
    ref_report = json.loads((reference / "report.json").read_text())
    ref_pred = pd.read_parquet(reference / "legacy_dev_predictions.parquet")
    comparison = error_comparison(val, val["score"].to_numpy(), validation["threshold"], ref_pred,
                                  ref_report["validation"]["threshold"], universe)
    ref_f = ref_report["validation"]["at_tuned_threshold"]["macro_f0_5"]
    report = {
        "experiment_id": exp_id,
        "family": family,
        "device": device,
        "cpu_threads": CPU_THREADS,
        "evaluation_population": ROLE_LEGACY_DEV,
        "pair_signature": pair_signature(config),
        "manifest_v2_sha256": manifest_sha,
        "train_s1": sample_s1,
        "training_rows": train_rows,
        "training_positive_pairs": train_pos,
        "model": info,
        "validation": validation,
        "calibration_legacy_dev": calibration(val["score"].to_numpy(), val["label"].to_numpy()),
        "reference": {"model_dir": str(reference.relative_to(ROOT)), "macro_f0_5": ref_f,
                      "threshold": ref_report["validation"]["threshold"]},
        "delta_vs_lightgbm": validation["at_tuned_threshold"]["macro_f0_5"] - ref_f,
        "error_comparison": comparison,
        "runtime_seconds": {"load": round(load_seconds, 1), "train": round(train_seconds, 1),
                            "legacy_dev_inference": round(infer_seconds, 1),
                            "legacy_dev_pairs": int(len(val))},
        "peak_ram_gb": _vm_gb("VmHWM"),
        "host": platform.node(),
    }
    model_dir.mkdir(parents=True)
    sweep.to_csv(model_dir / "threshold_sweep.csv", index=False)
    val[[*META, "score"]].to_parquet(model_dir / "legacy_dev_predictions.parquet", index=False)
    (model_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    summary = {k: report[k] for k in ("experiment_id", "family", "delta_vs_lightgbm", "peak_ram_gb", "runtime_seconds")}
    summary["validation"] = {"threshold": validation["threshold"], **{
        k: validation["at_tuned_threshold"][k] for k in ("macro_f0_5", "macro_precision", "macro_recall",
                                                          "pair_precision", "pair_recall", "singleton_accuracy")},
        "by_country": validation["macro_f0_5_by_country"]}
    summary["error_comparison_all"] = comparison["all"]
    print(json.dumps(summary, indent=2), flush=True)
    return report


def main() -> int:
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        cmp = argparse.ArgumentParser()
        cmp.add_argument("compare")
        cmp.add_argument("--reference", required=True)
        cmp.add_argument("--exps", nargs="+", required=True)
        cmp.add_argument("--out", default="artifacts/benchmarks/exp006_shootout")
        cmp.add_argument("--lgb-threads", type=int, default=8)
        a = cmp.parse_args()
        compare(ROOT / a.reference, a.exps, ROOT / a.out, a.lgb_threads)
        return 0
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=sorted(FITTERS))
    parser.add_argument("--exp", required=True)
    parser.add_argument("--train-s1", type=int, default=None)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--rounds", type=int, default=None, help="boosting rounds cap / MLP max epochs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()
    global CPU_THREADS
    CPU_THREADS = args.cpu_threads
    import pyarrow as pa

    pa.set_cpu_count(CPU_THREADS)
    pa.set_io_thread_count(CPU_THREADS)
    if args.family == "mlp":
        import torch

        torch.set_num_threads(CPU_THREADS)
    rounds = args.rounds or (40 if args.family == "mlp" else 6000)
    run(args.family, args.exp, args.train_s1, ROOT / args.reference, rounds, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
