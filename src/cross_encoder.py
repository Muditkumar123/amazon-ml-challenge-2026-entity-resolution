"""Phase-2 Step 5 (DEC-036): hard-pair cross-encoder reranker at the 250k ablation scale.

Model: BAAI/bge-reranker-v2-m3 (Apache-2.0, 568M, XLM-R; pinned revision), fine-tuned as a
binary matcher on FIT hard pairs only. Input pair:
  "[S1 NAME] <name> [S1 ADDRESS] <address>"  /  "[TARGET NAME] <name> [TARGET ADDRESS] <address>"
(raw text; no external data).

Hard set (label-free selection from OOF Stage-1 scores of the neural stack, side stage1_n):
  Stage-1 mean p in [0.01, 0.99]  OR  (target competitor margin < 0.1 and p >= 0.005)
  OR  ((cross-script name or target address <= 2 tokens) and p >= 0.005).
OOF: 3 S1 folds (stacking.fold_of) — fold model f is fine-tuned on the hard pairs of the
other two folds and scores fold f; LEGACY_DEV_V1 hard pairs get the mean of the 3 fold models.
Pairs outside the hard set get NaN (Stage-2 handles missing values).

    python -m src.cross_encoder hardset
    python -m src.cross_encoder train --fold 0 --device cuda:0
    python -m src.cross_encoder side
    python -m src.cross_encoder stage2
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import ROOT
from .hybrid import OUT, _config, _files, load, side_dir
from .ladder import _manifest_v2, _vm_gb
from .preprocessing import load_normalized
from .split import ROLE_LEGACY_DEV, fit_sample_ids, role_ids

MODEL_ID = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
CE_DIR = ROOT / OUT / "CE"
MAX_LEN = 128
FOLDS = 3


def _text(names: pd.Series, addrs: pd.Series, who: str) -> list[str]:
    n = names.fillna("").astype(str).str.strip()
    a = addrs.fillna("").astype(str).str.strip()
    return (f"[{who} NAME] " + n + f" [{who} ADDRESS] " + a).tolist()


def build_hardset() -> dict:
    from .stacking import fold_of

    config = _config()
    manifest, _ = _manifest_v2(config)
    sample = fit_sample_ids(manifest, 250_000)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    raw = {1: load_normalized("train", 1, config.paths, columns=["entity_id", "name_raw", "addr_raw"]).set_index("entity_id")}
    raw_t = pd.concat([load_normalized("train", s, config.paths, columns=["entity_id", "name_raw", "addr_raw"]) for s in (2, 3)]).set_index("entity_id")
    CE_DIR.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, ids in (("sample", sample), ("legacy", legacy)):
        f = load(config, ids, ["source1_entity_id", "target_id", "label", "name_nonlatin_q", "name_nonlatin_d", "ntok_d_addr_word"],
                 ["stage1_n", "stage2feat_n"])
        pm = (0.5 * (f["p_lgb"] + f["p_xgb"])).to_numpy()
        hard = (((pm >= 0.01) & (pm <= 0.99))
                | ((f["t_margin_mean"].to_numpy() < 0.1) & (pm >= 0.005))
                | (((f["name_nonlatin_q"] != f["name_nonlatin_d"]).to_numpy() | (f["ntok_d_addr_word"].to_numpy() <= 2)) & (pm >= 0.005)))
        h = f.loc[hard, ["source1_entity_id", "target_id", "label"]].reset_index(drop=True)
        h["p_stage1_mean"] = pm[hard]
        q = raw[1].loc[h["source1_entity_id"]]
        d = raw_t.loc[h["target_id"]]
        h["text_q"] = _text(q["name_raw"].reset_index(drop=True), q["addr_raw"].reset_index(drop=True), "S1")
        h["text_d"] = _text(d["name_raw"].reset_index(drop=True), d["addr_raw"].reset_index(drop=True), "TARGET")
        h["fold"] = fold_of(h["source1_entity_id"]) if name == "sample" else -1
        h.to_parquet(CE_DIR / f"hardset_{name}.parquet", index=False)
        info[name] = {"pairs": int(len(h)), "positives": int(h["label"].sum()), "all_pairs": int(len(f))}
    (CE_DIR / "hardset.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    return info


def _batches(frame: pd.DataFrame, tokenizer, batch: int, shuffle: bool, seed: int = 2026):
    idx = np.arange(len(frame))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for s in range(0, len(idx), batch):
        rows = frame.iloc[idx[s:s + batch]]
        enc = tokenizer(rows["text_q"].tolist(), rows["text_d"].tolist(), truncation=True, max_length=MAX_LEN,
                        padding=True, return_tensors="pt")
        yield enc, rows


def _country_map() -> dict:
    manifest, _ = _manifest_v2(_config())
    return dict(zip(manifest["source1_entity_id"], manifest["country"]))


def train_fold(fold: int, device: str, epochs: int = 1, batch: int = 32, lr: float = 2e-5,
               source: str | None = None) -> dict:
    """``source`` (LOCO): fine-tune only on that country's sample hard pairs; held-out = that
    country's fold; LEGACY scores for all countries. Outputs under CE/LOCO_<source>/."""

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(2026 + fold)
    data = pd.read_parquet(CE_DIR / "hardset_sample.parquet")
    out_dir = CE_DIR
    if source is not None:
        country = _country_map()
        data = data[data["source1_entity_id"].map(country) == source].reset_index(drop=True)
        out_dir = CE_DIR / f"LOCO_{source}"
        out_dir.mkdir(parents=True, exist_ok=True)
    train = data[data["fold"] != fold].reset_index(drop=True)
    held = data[data["fold"] == fold].reset_index(drop=True)
    legacy = pd.read_parquet(CE_DIR / "hardset_legacy.parquet")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=REVISION, num_labels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(train) / batch)
    warm = int(0.05 * steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(warm, 1)) * max(0.0, (steps - s) / max(steps - warm, 1)))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    started = time.perf_counter()
    model.train()
    step = 0
    for epoch in range(epochs):
        for enc, rows in _batches(train, tok, batch, shuffle=True, seed=2026 + fold + epoch):
            enc = {k: v.to(device) for k, v in enc.items()}
            y = torch.tensor(rows["label"].to_numpy(np.float32), device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 1000 == 0:
                print(f"[ce fold {fold}] step {step}/{steps} loss {loss.item():.4f} {time.perf_counter() - started:.0f}s", flush=True)
    train_seconds = time.perf_counter() - started
    model.eval()

    def predict(frame: pd.DataFrame) -> np.ndarray:
        out = []
        with torch.no_grad():
            for enc, _ in _batches(frame, tok, 256, shuffle=False):
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out.append(torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    t0 = time.perf_counter()
    held["ce"] = predict(held)
    legacy["ce"] = predict(legacy)
    held[["source1_entity_id", "target_id", "ce"]].to_parquet(out_dir / f"oof_fold{fold}.parquet", index=False)
    legacy[["source1_entity_id", "target_id", "ce"]].to_parquet(out_dir / f"legacy_fold{fold}.parquet", index=False)
    info = {"fold": fold, "train_pairs": int(len(train)), "train_positives": int(train["label"].sum()), "steps": steps,
            "epochs": epochs, "batch": batch, "lr": lr, "max_len": MAX_LEN, "train_seconds": round(train_seconds, 1),
            "predict_seconds": round(time.perf_counter() - t0, 1), "held_pairs": int(len(held)), "legacy_pairs": int(len(legacy)),
            "gpu_peak_gb": round(torch.cuda.max_memory_allocated(device) / 1024**3, 2), "model": MODEL_ID, "revision": REVISION}
    info["source"] = source
    (out_dir / f"train_fold{fold}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    return info


def build_loco_side(source: str) -> dict:
    """Side 'ce_loco_<source>': ce_score from source-only CE models (OOF for source sample rows,
    fold mean for LEGACY rows); NaN elsewhere."""

    config = _config()
    d = CE_DIR / f"LOCO_{source}"
    oof = pd.concat([pd.read_parquet(d / f"oof_fold{f}.parquet") for f in range(FOLDS)])
    leg = [pd.read_parquet(d / f"legacy_fold{f}.parquet") for f in range(FOLDS)]
    legacy = leg[0][["source1_entity_id", "target_id"]].copy()
    legacy["ce"] = np.mean([x["ce"].to_numpy() for x in leg], axis=0)
    scores = pd.concat([oof, legacy]).set_index(["source1_entity_id", "target_id"])["ce"]
    out = side_dir(config, f"ce_loco_{source}")
    out.mkdir(parents=True, exist_ok=True)
    for part in _files(config):
        keys = pq.read_table(part, columns=["source1_entity_id", "target_id"]).to_pandas()
        ce = scores.reindex(pd.MultiIndex.from_frame(keys)).to_numpy(np.float32)
        pq.write_table(pa.table({"ce_score": ce}), out / part.name, compression="zstd")
    return {"source": source}


def build_side() -> dict:
    """Row-aligned side file 'ce' on the ret-v2 cache: ce_score, ce_vs_lgb, ce_vs_stage2 (NaN outside hard set)."""

    config = _config()
    oof = pd.concat([pd.read_parquet(CE_DIR / f"oof_fold{f}.parquet") for f in range(FOLDS)])
    leg = [pd.read_parquet(CE_DIR / f"legacy_fold{f}.parquet") for f in range(FOLDS)]
    legacy = leg[0][["source1_entity_id", "target_id"]].copy()
    legacy["ce"] = np.mean([x["ce"].to_numpy() for x in leg], axis=0)
    scores = pd.concat([oof, legacy]).set_index(["source1_entity_id", "target_id"])["ce"]
    out = side_dir(config, "ce")
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for part in _files(config):
        keys = pq.read_table(part, columns=["source1_entity_id", "target_id"]).to_pandas()
        s1 = pq.read_table(side_dir(config, "stage1_n") / part.name).to_pandas()
        s2 = pq.read_table(side_dir(config, "stage2_n") / part.name).to_pandas()
        ce = scores.reindex(pd.MultiIndex.from_frame(keys)).to_numpy(np.float32)
        total += int((~np.isnan(ce)).sum())
        pq.write_table(pa.table({"ce_score": ce, "ce_vs_lgb": (ce - s1["p_lgb"].to_numpy(np.float32)).astype(np.float32),
                                 "ce_vs_stage2": (ce - s2["p_stage2"].to_numpy(np.float32)).astype(np.float32)}),
                       out / part.name, compression="zstd")
    info = {"rows_with_ce": total}
    (CE_DIR / "side.json").write_text(json.dumps(info))
    print(json.dumps(info), flush=True)
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["hardset", "train", "side", "loco-side"])
    parser.add_argument("--source", default=None, choices=[None, "US", "India"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.command == "hardset":
        build_hardset()
    elif args.command == "train":
        train_fold(args.fold, args.device, args.epochs, source=args.source)
    elif args.command == "loco-side":
        build_loco_side(args.source)
    else:
        build_side()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
