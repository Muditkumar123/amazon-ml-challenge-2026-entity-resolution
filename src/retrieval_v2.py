"""Phase 1 retrieval ensemble (Hybrid Ensemble, DEC-028): EXP-R1 / R2 / R3.

Three candidate families are added to the existing forward Config A (S1 -> S2/S3):

  reverse   (EXP-R1) every S2/S3 record of a country searches ALL train S1 of that
            country (IDF fitted on the S1 corpus); a target proposes the S1s in its
            top-k. Transductive and label-free, identical at test time.
  fallback  (EXP-R2) name-only forward search of every S1 over the sub-corpus of targets
            whose address is empty or very short (<= 2 tokens).
  mapped    (EXP-R3) forward search over targets whose name contains non-Latin tokens,
            after rewriting those tokens with a token map learned ONLY from FIT_POOL
            ground-truth pairs.

Raw per-channel top-10 lists (rows + scores) are cached per (country, source) so any
k <= 10 can be evaluated without re-searching. ``evaluate`` reports recall and
candidate volume on LEGACY_DEV_V1 (labels used only for measurement).

    python -m src.retrieval_v2 reverse
    python -m src.retrieval_v2 fallback
    python -m src.retrieval_v2 learn-map
    python -m src.retrieval_v2 mapped
    python -m src.retrieval_v2 evaluate
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .blocking import generate_candidates
from .config import BlockingConfig, ChannelConfig, PipelineConfig
from .experiment import TEXT_COLUMNS, _safe
from .io_utils import read_ground_truth
from .pair_cache import load_pairs
from .preprocessing import load_normalized

RETRIEVAL_VERSION = "ret-v2a"
K = 10
FAMILY_CHANNELS = {
    "reverse": [
        ChannelConfig("name_char3", "name", "char3", top_k=K),
        ChannelConfig("name_word", "name", "word", top_k=K),
        ChannelConfig("addr_word", "addr", "word", top_k=K),
        ChannelConfig("name_addr_word", "", "", top_k=K, components=("name_word", "addr_word")),
        ChannelConfig("char3_addr", "", "", top_k=K, components=("name_char3", "addr_word")),
    ],
    "fallback": [
        ChannelConfig("name_char3", "name", "char3", top_k=K),
        ChannelConfig("name_word", "name", "word", top_k=K),
    ],
    "mapped": [
        ChannelConfig("name_char3", "name", "char3", top_k=K),
        ChannelConfig("name_word", "name", "word", top_k=K),
        ChannelConfig("addr_word", "addr", "word", top_k=0),
        ChannelConfig("char3_addr", "", "", top_k=K, components=("name_char3", "addr_word")),
    ],
}
NONLATIN = re.compile(r"[^\x00-\x7f]")
SHORT_ADDR_TOKENS = 2


def out_dir(config: PipelineConfig, family: str) -> Path:
    return config.paths.cache / "retrieval_v2" / RETRIEVAL_VERSION / family


def _blocking(family: str) -> BlockingConfig:
    blocking = BlockingConfig()
    blocking.channels = FAMILY_CHANNELS[family]
    return blocking


def _save_unit(directory: Path, unit: str, q_ids: np.ndarray, d_ids: np.ndarray, results: dict, seconds: float) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, (docs, scores) in results.items():
        arrays[f"docs__{name}"] = docs.astype(np.int32)
        arrays[f"scores__{name}"] = scores.astype(np.float32)
    np.savez(directory / f"{unit}.npz", **arrays)
    pd.DataFrame({"id": q_ids}).to_parquet(directory / f"{unit}.queries.parquet", index=False)
    pd.DataFrame({"id": d_ids}).to_parquet(directory / f"{unit}.docs.parquet", index=False)
    (directory / f"{unit}.json").write_text(json.dumps({"queries": int(len(q_ids)), "docs": int(len(d_ids)),
                                                        "seconds": round(seconds, 1)}))


def _countries(config: PipelineConfig) -> list[str]:
    return sorted(load_normalized("train", 1, config.paths, columns=["country"])["country"].unique())


def run_reverse(config: PipelineConfig) -> None:
    directory = out_dir(config, "reverse")
    for country in _countries(config):
        s1 = load_normalized("train", 1, config.paths, columns=TEXT_COLUMNS, country=country)
        s1 = s1.sort_values("entity_id", kind="stable").reset_index(drop=True)
        for source in (2, 3):
            unit = f"{_safe(country)}_s{source}"
            if (directory / f"{unit}.json").exists():
                continue
            targets = load_normalized("train", source, config.paths, columns=TEXT_COLUMNS, country=country)
            started = time.perf_counter()
            cand = generate_candidates(targets, s1, _blocking("reverse"), config.n_jobs)
            _save_unit(directory, unit, targets["entity_id"].to_numpy(object), s1["entity_id"].to_numpy(object),
                       cand.results, time.perf_counter() - started)
            print(f"[reverse] {unit}: {len(targets):,} targets x {len(s1):,} S1 in {time.perf_counter() - started:.1f}s", flush=True)
            del cand, targets
            gc.collect()


def _short_address(frame: pd.DataFrame) -> np.ndarray:
    return (frame["addr_norm"].str.split().str.len().fillna(0) <= SHORT_ADDR_TOKENS).to_numpy()


def run_fallback(config: PipelineConfig) -> None:
    directory = out_dir(config, "fallback")
    for country in _countries(config):
        s1 = load_normalized("train", 1, config.paths, columns=TEXT_COLUMNS, country=country)
        s1 = s1.sort_values("entity_id", kind="stable").reset_index(drop=True)
        for source in (2, 3):
            unit = f"{_safe(country)}_s{source}"
            if (directory / f"{unit}.json").exists():
                continue
            targets = load_normalized("train", source, config.paths, columns=TEXT_COLUMNS, country=country)
            targets = targets[_short_address(targets)].reset_index(drop=True)
            started = time.perf_counter()
            cand = generate_candidates(s1, targets, _blocking("fallback"), config.n_jobs)
            _save_unit(directory, unit, s1["entity_id"].to_numpy(object), targets["entity_id"].to_numpy(object),
                       cand.results, time.perf_counter() - started)
            print(f"[fallback] {unit}: {len(s1):,} S1 x {len(targets):,} short-address targets", flush=True)
            del cand, targets
            gc.collect()


# ---- EXP-R3 learned token map -------------------------------------------------------------

MAP_MIN_SUPPORT = 10
MAP_MIN_CONFIDENCE = 0.6
MAP_MAX_RUNNER_UP_RATIO = 0.5


def map_path(config: PipelineConfig) -> Path:
    return out_dir(config, "mapped").parent / "learned_token_map.json"


def learn_token_map(config: PipelineConfig) -> dict:
    """Non-Latin token -> Latin token, learned ONLY from FIT_POOL ground-truth pairs.

    Alignment is positional: for true pairs whose (Latin) S1 name and (partly non-Latin)
    target name have the same number of tokens, token i of the target is aligned with
    token i of the S1 name (95% of such pairs have equal token counts; names are
    word-by-word transliterations). A mapping a -> b is kept when support(a, b) >=
    MAP_MIN_SUPPORT, P(b | a) >= MAP_MIN_CONFIDENCE and the runner-up Latin token has at most
    MAP_MAX_RUNNER_UP_RATIO of b's support. No external transliteration resource is used.
    """

    from .ladder import _manifest_v2
    from .split import fit_sample_ids

    manifest, manifest_sha = _manifest_v2(config)
    fit_ids = fit_sample_ids(manifest, None)
    truth = read_ground_truth(config.paths.ground_truth_tsv())
    s1 = load_normalized("train", 1, config.paths, columns=["entity_id", "name_norm"]).set_index("entity_id")["name_norm"]
    targets = pd.concat([load_normalized("train", s, config.paths, columns=["entity_id", "name_norm"]) for s in (2, 3)])
    targets = targets[targets["name_norm"].str.contains(NONLATIN)].set_index("entity_id")["name_norm"]
    pair_count, a_count = Counter(), Counter()
    pairs_seen = pairs_aligned = 0
    for s1_id in fit_ids:
        q_tokens = s1.get(s1_id, "").split()
        if not q_tokens or any(NONLATIN.search(tok) for tok in q_tokens):
            continue
        for target in truth.get(s1_id, ()):
            name = targets.get(target)
            if name is None:
                continue
            pairs_seen += 1
            d_tokens = name.split()
            if len(d_tokens) != len(q_tokens):
                continue
            pairs_aligned += 1
            for a, b in zip(d_tokens, q_tokens):
                if NONLATIN.search(a):
                    pair_count[(a, b)] += 1
                    a_count[a] += 1
    by_a = defaultdict(list)
    for (a, b), n in pair_count.items():
        by_a[a].append((n, b))
    mapping, rejected = {}, Counter()
    for a, options in by_a.items():
        options.sort(reverse=True)
        n, b = options[0]
        runner = options[1][0] if len(options) > 1 else 0
        confidence = n / a_count[a]
        if n < MAP_MIN_SUPPORT:
            rejected["support"] += 1
        elif confidence < MAP_MIN_CONFIDENCE:
            rejected["confidence"] += 1
        elif runner > MAP_MAX_RUNNER_UP_RATIO * n:
            rejected["ambiguous"] += 1
        else:
            mapping[a] = {"to": b, "support": int(n), "confidence": round(confidence, 4), "runner_up": int(runner)}
    result = {"version": RETRIEVAL_VERSION, "method": "positional alignment, equal token counts",
              "learned_from": "FIT_POOL ground truth only", "manifest_v2_sha256": manifest_sha,
              "pairs_with_nonlatin_target": pairs_seen, "pairs_aligned": pairs_aligned,
              "nonlatin_tokens_seen": len(by_a), "mappings": len(mapping), "rejected": dict(rejected),
              "thresholds": {"support": MAP_MIN_SUPPORT, "confidence": MAP_MIN_CONFIDENCE,
                             "runner_up_ratio": MAP_MAX_RUNNER_UP_RATIO},
              "map": mapping}
    path = map_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "map"}), flush=True)
    return result


def apply_token_map(names: pd.Series, mapping: dict[str, str]) -> pd.Series:
    return names.map(lambda text: " ".join(mapping.get(tok, tok) for tok in text.split()))


def run_mapped(config: PipelineConfig) -> None:
    directory = out_dir(config, "mapped")
    mapping = {a: v["to"] for a, v in json.loads(map_path(config).read_text())["map"].items()}
    for country in _countries(config):
        s1 = load_normalized("train", 1, config.paths, columns=TEXT_COLUMNS, country=country)
        s1 = s1.sort_values("entity_id", kind="stable").reset_index(drop=True)
        for source in (2, 3):
            unit = f"{_safe(country)}_s{source}"
            if (directory / f"{unit}.json").exists():
                continue
            targets = load_normalized("train", source, config.paths, columns=TEXT_COLUMNS, country=country)
            targets = targets[targets["name_norm"].str.contains(NONLATIN)].reset_index(drop=True)
            if targets.empty:
                continue
            targets["name_norm"] = apply_token_map(targets["name_norm"], mapping)
            started = time.perf_counter()
            cand = generate_candidates(s1, targets, _blocking("mapped"), config.n_jobs)
            _save_unit(directory, unit, s1["entity_id"].to_numpy(object), targets["entity_id"].to_numpy(object),
                       cand.results, time.perf_counter() - started)
            print(f"[mapped] {unit}: {len(s1):,} S1 x {len(targets):,} non-Latin-name targets", flush=True)
            del cand, targets
            gc.collect()


# ---- evaluation on LEGACY_DEV_V1 ------------------------------------------------------------

def _family_pairs(config: PipelineConfig, family: str, s1_ids: set[str]) -> pd.DataFrame:
    """Long form (source1_entity_id, target_id, channel, rank, score) restricted to ``s1_ids``."""

    directory = out_dir(config, family)
    frames = []
    for meta in sorted(directory.glob("*.json")):
        unit = meta.stem
        arrays = np.load(directory / f"{unit}.npz")
        q_ids = pd.read_parquet(directory / f"{unit}.queries.parquet")["id"].to_numpy(object)
        d_ids = pd.read_parquet(directory / f"{unit}.docs.parquet")["id"].to_numpy(object)
        channels = [k.split("__", 1)[1] for k in arrays.files if k.startswith("docs__")]
        if family in ("reverse", "nreverse"):  # queries are targets, docs are S1
            wanted = pd.Index(d_ids).isin(s1_ids)
            for ch in channels:
                docs, scores = arrays[f"docs__{ch}"], arrays[f"scores__{ch}"]
                valid = docs >= 0
                hit = valid & wanted[np.where(valid, docs, 0)]
                t_row, col = np.nonzero(hit)
                frames.append(pd.DataFrame({"source1_entity_id": d_ids[docs[t_row, col]], "target_id": q_ids[t_row],
                                            "channel": ch, "rank": (col + 1).astype(np.int8),
                                            "score": scores[t_row, col]}))
        else:  # queries are S1, docs are targets
            keep = np.nonzero(pd.Index(q_ids).isin(s1_ids))[0]
            for ch in channels:
                docs, scores = arrays[f"docs__{ch}"][keep], arrays[f"scores__{ch}"][keep]
                q_row, col = np.nonzero(docs >= 0)
                frames.append(pd.DataFrame({"source1_entity_id": q_ids[keep[q_row]], "target_id": d_ids[docs[q_row, col]],
                                            "channel": ch, "rank": (col + 1).astype(np.int8),
                                            "score": scores[q_row, col]}))
    return pd.concat(frames, ignore_index=True)


def _forward_pairs(config: PipelineConfig, s1_ids: set[str]) -> pd.DataFrame:
    frame = load_pairs(config, s1_ids, columns=["source1_entity_id", "target_id"])
    return frame.assign(channel="configA", rank=np.int8(1), score=np.float32(1))


def evaluate(config: PipelineConfig, extra_specs: dict | None = None) -> dict:
    """Recall / candidate volume on LEGACY_DEV_V1 for forward, reverse, fallback, mapped and unions.

    Pairs are encoded as int64 keys (S1 index * n_targets + target index) for speed.
    """

    from .ladder import _manifest_v2
    from .split import ROLE_LEGACY_DEV, role_ids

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
    seg = {
        "India": (true["source1_entity_id"].map(country) == "India").to_numpy(),
        "US": (true["source1_entity_id"].map(country) == "US").to_numpy(),
        "S2": (true["target_id"].str[:2] == "S2").to_numpy(),
        "S3": (true["target_id"].str[:2] == "S3").to_numpy(),
        "indic_name": t_true["name_norm"].str.contains(NONLATIN).to_numpy(),
        "addr_empty_or_short": (t_true["addr_norm"].str.split().str.len().fillna(0) <= SHORT_ADDR_TOKENS).to_numpy(),
    }

    def encode(s1_ids, t_ids) -> np.ndarray:
        s = pd.Series(s1_ids).map(s1_index).to_numpy(np.int64)
        return s * n_t + target_codes.get_indexer(t_ids).astype(np.int64)

    true_keys = encode(true["source1_entity_id"], true["target_id"])
    fam = {}
    for family in ("forward", "reverse", "fallback", "mapped"):
        if family == "forward":
            frame = _forward_pairs(config, set(legacy))
        elif out_dir(config, family).exists() and any(out_dir(config, family).glob("*.json")):
            frame = _family_pairs(config, family, set(legacy))
        else:
            continue
        fam[family] = {"key": encode(frame["source1_entity_id"], frame["target_id"]),
                       "channel": frame["channel"].to_numpy(), "rank": frame["rank"].to_numpy(),
                       "score": frame["score"].to_numpy(np.float32)}

    def measure(spec: dict[str, dict[str, int]]) -> dict:
        parts = []
        for family, channels in spec.items():
            f = fam[family]
            channels = dict(channels)
            cap = channels.pop("_cap", None)  # per-S1 cap on this family's candidates (top by score)
            mask = np.zeros(len(f["key"]), dtype=bool)
            for channel, k in channels.items():
                mask |= (f["channel"] == channel) & (f["rank"] <= k)
            keys, scores = f["key"][mask], f["score"][mask]
            if cap is not None:
                order = np.lexsort((-scores, keys))
                keys, scores = keys[order], scores[order]
                first = np.r_[True, keys[1:] != keys[:-1]]
                keys, scores = keys[first], scores[first]  # one row per pair (best score)
                s1 = keys // n_t
                order = np.lexsort((-scores, s1))
                s1_sorted = s1[order]
                start = np.r_[0, np.flatnonzero(np.diff(s1_sorted)) + 1]
                position = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
                keys = keys[order][position < cap]
            parts.append(keys)
        cands = np.unique(np.concatenate(parts))
        found = np.isin(true_keys, cands, assume_unique=False)
        per_s1 = np.bincount((cands // n_t).astype(np.int64), minlength=len(legacy))
        out = {"recall": float(found.mean()), "candidates_per_s1": float(len(cands) / len(legacy)),
               "p95_candidates": float(np.percentile(per_s1, 95)), "max_candidates": int(per_s1.max()),
               "missed_true_pairs": int((~found).sum())}
        for name, m in seg.items():
            out[f"recall_{name}"] = float(found[m].mean())
        return out

    forward = {"forward": {"configA": 1}}
    rev = [c.name for c in FAMILY_CHANNELS["reverse"]]
    specs = {"forward_only": forward}
    if "reverse" in fam:
        for k in (1, 3, 5, 8, 10):
            specs[f"reverse_only_all@{k}"] = {"reverse": {c: k for c in rev}}
            for c in rev:
                specs[f"forward+reverse_{c}@{k}"] = {**forward, "reverse": {c: k}}
            specs[f"forward+reverse_all@{k}"] = {**forward, "reverse": {c: k for c in rev}}
    if "fallback" in fam:
        for k in (1, 3, 5, 10):
            for c in ("name_char3", "name_word"):
                specs[f"forward+fallback_{c}@{k}"] = {**forward, "fallback": {c: k}}
    if "mapped" in fam:
        for k in (1, 3, 5, 10):
            for c in ("name_char3", "name_word", "char3_addr"):
                specs[f"forward+mapped_{c}@{k}"] = {**forward, "mapped": {c: k}}
    specs.update(extra_specs or {})
    results = {"legacy_true_pairs": int(len(true)), "rows": {name: measure(spec) for name, spec in specs.items()},
               "specs": specs}
    path = out_dir(config, "reverse").parent / "evaluation_legacy.json"
    path.write_text(json.dumps(results, indent=2))
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["reverse", "fallback", "learn-map", "mapped", "evaluate"])
    parser.add_argument("--n-jobs", type=int, default=32)
    args = parser.parse_args()
    config = PipelineConfig()
    config.n_jobs = args.n_jobs
    {"reverse": run_reverse, "fallback": run_fallback, "learn-map": learn_token_map, "mapped": run_mapped,
     "evaluate": lambda c: print(json.dumps(evaluate(c), indent=1))}[args.command](config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
