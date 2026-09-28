"""Phase-2 Step 3 (DEC-035): neural reverse retrieval with bge-m3 (ret-v3 candidate study).

Every train S2/S3 record searches ALL train S1 of its country by exact cosine of
L2-normalised bge-m3 embeddings (GPU matrix product + top-k; exact search, no ANN, no
external service). Fields: ``name`` (business name) and ``combined``
("[NAME] ... [ADDRESS] ..."). Top-8 rows + scores are stored in the retrieval_v2 unit
format (family ``nreverse``), then evaluated on LEGACY_DEV_V1 against the ACTUAL ret-v2
candidate set (all-S1 cache bef744a47c83).

    python -m src.retrieval_v3 embed-missing --device cuda:1
    python -m src.retrieval_v3 search --device cuda:1
    python -m src.retrieval_v3 evaluate
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import PipelineConfig
from .embeddings import MODELS, EmbeddingCache, Encoder
from .experiment import _safe
from .preprocessing import load_normalized
from .retrieval_v2 import NONLATIN, SHORT_ADDR_TOKENS, _save_unit, out_dir

K = 8
FIELDS = {"emb_name": "name", "emb_comb": "combined"}


def _cache(config):
    return EmbeddingCache(config, MODELS["bge-m3"])


def embed_missing(device: str) -> dict:
    config = PipelineConfig()
    frames = [load_normalized("train", s, config.paths, columns=["entity_id", "name_raw", "addr_raw"]) for s in (1, 2, 3)]
    records = pd.concat(frames, ignore_index=True)
    cache = _cache(config)
    encoder = Encoder(MODELS["bge-m3"], device)
    stats = {f: cache.ensure(records, f, encoder) for f in ("name", "combined")}
    print(json.dumps(stats), flush=True)
    return stats


def _gather(cache: EmbeddingCache, field: str, ids: np.ndarray) -> np.ndarray:
    """Rows for ``ids`` read chunk by chunk from memory-mapped files (never the whole cache)."""

    directory = cache.root / field
    out, found = None, np.zeros(len(ids), bool)
    want = pd.Index(ids)
    for part in sorted(directory.glob("chunk_*.ids.parquet")):
        chunk_ids = pd.read_parquet(part)["entity_id"].to_numpy(object)
        pos = want.get_indexer(chunk_ids)
        hit = pos >= 0
        if not hit.any():
            continue
        mat = np.load(str(part).replace(".ids.parquet", ".npy"), mmap_mode="r")
        if out is None:
            out = np.empty((len(ids), mat.shape[1]), np.float16)
        out[pos[hit]] = mat[np.flatnonzero(hit)]
        found[pos[hit]] = True
    if out is None or not found.all():
        raise KeyError(f"{int((~found).sum())} ids without embeddings")
    return out


def search(device: str, batch: int = 2_048) -> None:
    import torch

    config = PipelineConfig()
    directory = out_dir(config, "nreverse")
    cache = _cache(config)
    countries = sorted(load_normalized("train", 1, config.paths, columns=["country"])["country"].unique())
    dev = torch.device(device)
    for country in countries:
        s1 = load_normalized("train", 1, config.paths, columns=["entity_id"], country=country)
        s1 = s1.sort_values("entity_id", kind="stable").reset_index(drop=True)
        s1_ids = s1["entity_id"].to_numpy(object)
        units = [s for s in (2, 3) if not (directory / f"{_safe(country)}_s{s}.json").exists()]
        if not units:
            continue
        corpora = {ch: torch.from_numpy(_gather(cache, field, s1_ids)).to(dev) for ch, field in FIELDS.items()}
        for source in (2, 3):
            unit = f"{_safe(country)}_s{source}"
            if (directory / f"{unit}.json").exists():
                continue
            targets = load_normalized("train", source, config.paths, columns=["entity_id"], country=country)
            t_ids = targets["entity_id"].to_numpy(object)
            started = time.perf_counter()
            results = {}
            for ch, field in FIELDS.items():
                q_all = _gather(cache, field, t_ids)
                docs = np.empty((len(t_ids), K), np.int32)
                scores = np.empty((len(t_ids), K), np.float32)
                with torch.no_grad():
                    for s in range(0, len(t_ids), batch):
                        q = torch.from_numpy(q_all[s:s + batch]).to(dev)
                        sim = q @ corpora[ch].T
                        val, pos = torch.topk(sim, K, dim=1)
                        docs[s:s + batch] = pos.cpu().numpy()
                        scores[s:s + batch] = val.float().cpu().numpy()
                results[ch] = (docs, scores)
                del q_all
            _save_unit(directory, unit, t_ids, s1_ids, results, time.perf_counter() - started)
            print(f"[nreverse] {unit}: {len(t_ids):,} targets x {len(s1_ids):,} S1 in {time.perf_counter() - started:.1f}s", flush=True)
        del corpora
        torch.cuda.empty_cache()


def evaluate(extra: dict | None = None) -> dict:
    """Recall on LEGACY_DEV_V1: ret-v2 (actual cache candidates) ∪ neural reverse options."""

    from .io_utils import read_ground_truth
    from .ladder import _manifest_v2
    from .pair_cache_v2 import cache_dir
    from .retrieval_v2 import _family_pairs
    from .split import ROLE_LEGACY_DEV, role_ids

    config = PipelineConfig()
    manifest, _ = _manifest_v2(config)
    legacy = sorted(role_ids(manifest, ROLE_LEGACY_DEV))
    s1_index = {s: i for i, s in enumerate(legacy)}
    truth = read_ground_truth(config.paths.ground_truth_tsv())
    country = dict(zip(manifest["source1_entity_id"], manifest["country"]))
    true = pd.DataFrame([(s, t) for s in legacy for t in truth[s]], columns=["source1_entity_id", "target_id"])
    names = pd.concat([load_normalized("train", s, config.paths, columns=["entity_id", "name_norm", "addr_norm"]) for s in (2, 3)])
    target_codes = pd.Index(names["entity_id"])
    n_t = np.int64(len(target_codes))
    names = names.set_index("entity_id")
    t_true = names.loc[true["target_id"]]
    ntok = t_true["addr_norm"].str.split().str.len().fillna(0).to_numpy()
    q_latin = True  # all LEGACY S1 names are Latin (DEC-027)
    seg = {
        "India": (true["source1_entity_id"].map(country) == "India").to_numpy(),
        "US": (true["source1_entity_id"].map(country) == "US").to_numpy(),
        "indic_latin": t_true["name_norm"].str.contains(NONLATIN).to_numpy() & q_latin,
        "addr_missing": ntok == 0,
        "addr_short_1_2": (ntok >= 1) & (ntok <= SHORT_ADDR_TOKENS),
    }

    def encode(s1_ids, t_ids):
        s = pd.Series(s1_ids).map(s1_index).to_numpy(np.int64)
        return s * n_t + target_codes.get_indexer(t_ids).astype(np.int64)

    true_keys = encode(true["source1_entity_id"], true["target_id"])
    value_set = pa.array(legacy, type=pa.string())
    import pyarrow.compute as pc
    base_parts = []
    for part in sorted(cache_dir(config).glob("*.parquet")):
        tbl = pq.read_table(part, columns=["source1_entity_id", "target_id"])
        tbl = tbl.filter(pc.is_in(tbl["source1_entity_id"], value_set=value_set))
        base_parts.append(encode(tbl["source1_entity_id"].to_numpy(zero_copy_only=False), tbl["target_id"].to_numpy(zero_copy_only=False)))
    base = np.unique(np.concatenate(base_parts))
    base_found = np.isin(true_keys, base)
    nrev = _family_pairs(config, "nreverse", set(legacy))
    nkey = encode(nrev["source1_entity_id"], nrev["target_id"])
    nch, nrank, nscore = nrev["channel"].to_numpy(), nrev["rank"].to_numpy(), nrev["score"].to_numpy()

    def neural_keys(spec: dict) -> np.ndarray:
        cap = spec.get("_cap")
        mask = np.zeros(len(nkey), bool)
        for ch, k in spec.items():
            if ch != "_cap":
                mask |= (nch == ch) & (nrank <= k)
        keys, scores = nkey[mask], nscore[mask]
        if cap:
            order = np.lexsort((-scores, keys)); keys, scores = keys[order], scores[order]
            first = np.r_[True, keys[1:] != keys[:-1]]; keys, scores = keys[first], scores[first]
            s1 = keys // n_t
            order = np.lexsort((-scores, s1)); s_sorted = s1[order]
            start = np.r_[0, np.flatnonzero(np.diff(s_sorted)) + 1]
            pos = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
            keys = keys[order][pos < cap]
        return np.unique(keys)

    def measure(spec) -> dict:
        # spec: None (ret-v2 only), a dict, or a list of dicts (union; each with its own cap)
        if spec is None:
            cands = base
        else:
            parts = spec if isinstance(spec, list) else [spec]
            cands = np.union1d(base, np.unique(np.concatenate([neural_keys(s) for s in parts])))
        found = np.isin(true_keys, cands)
        per_s1 = np.bincount((cands // n_t).astype(np.int64), minlength=len(legacy))
        out = {"recall": float(found.mean()), "candidates_per_s1": float(len(cands) / len(legacy)),
               "added_per_s1": float((len(cands) - len(base)) / len(legacy)),
               "p95": float(np.percentile(per_s1, 95)), "max": int(per_s1.max()),
               "missed": int((~found).sum()), "recovered_of_retv2_misses": int((found & ~base_found).sum())}
        for name, m in seg.items():
            out[f"recall_{name}"] = float(found[m].mean())
        return out

    specs = {"ret-v2 (cache)": None}
    for k in (1, 3, 5, 8):
        specs[f"+name@{k}"] = {"emb_name": k}
        specs[f"+comb@{k}"] = {"emb_comb": k}
        specs[f"+name@{k}+comb@{k}"] = {"emb_name": k, "emb_comb": k}
    specs.update(extra or {})
    rows = {name: measure(spec) for name, spec in specs.items()}
    result = {"legacy_true_pairs": int(len(true)), "retv2_misses": int((~base_found).sum()),
              "segment_true_pairs": {k: int(v.sum()) for k, v in seg.items()}, "rows": rows,
              "specs": {k: v for k, v in specs.items()}}
    path = out_dir(config, "nreverse").parent / "evaluation_v3_legacy.json"
    path.write_text(json.dumps(result, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["embed-missing", "search", "evaluate"])
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.command == "embed-missing":
        embed_missing(args.device)
    elif args.command == "search":
        search(args.device)
    else:
        r = evaluate()
        print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
