"""Retrieval-only blocking study (executes the audit's EXP-001 plan plus extensions).

For the val-dev S1 subset, every channel retrieves its top-``k_max`` candidates from
the full Source-2/3 corpus of the country. Exact normalized name/address channels
(EXP-001A/B) are added with a block-size cap. The per-pair rank in every channel is
stored, so recall and candidate volume for any combination of per-channel k values
can be computed afterwards without re-running retrieval.

    python -m src.blocking_study
"""

from __future__ import annotations

import gc
import itertools
import json
import time

import numpy as np
import pandas as pd

from .blocking import generate_candidates
from .config import BlockingConfig, ChannelConfig, PipelineConfig
from .experiment import TEXT_COLUMNS, _safe, _truth_owner
from .preprocessing import load_normalized
from .split import make_split_manifest

K_MAX = 30
EXACT_CAP = 50

STUDY_CHANNELS = [
    ChannelConfig("name_char3", "name", "char3", top_k=K_MAX),
    ChannelConfig("name_word", "name", "word", top_k=K_MAX),
    ChannelConfig("addr_word", "addr", "word", top_k=K_MAX),
    ChannelConfig("name_addr_word", "", "", top_k=K_MAX, components=("name_word", "addr_word")),
    ChannelConfig("char3_addr", "", "", top_k=K_MAX, components=("name_char3", "addr_word")),
]
EXACT_CHANNELS = {"name_exact": "name_norm", "addr_exact": "addr_norm"}


def _exact_channel(queries: pd.DataFrame, corpus: pd.DataFrame, column: str) -> pd.DataFrame:
    """(query_row, doc_row, rank) for exact equality of a non-empty normalized field."""

    q = pd.DataFrame({"key": queries[column].to_numpy(), "query_row": np.arange(len(queries))})
    d = pd.DataFrame({"key": corpus[column].to_numpy(), "doc_row": np.arange(len(corpus))})
    q = q[q["key"] != ""]
    d = d[d["key"] != ""]
    d = d[d["key"].isin(set(q["key"]))]
    merged = q.merge(d, on="key", how="inner").sort_values(["query_row", "doc_row"])
    merged["rank"] = merged.groupby("query_row").cumcount() + 1
    merged = merged[merged["rank"] <= EXACT_CAP]
    return merged[["query_row", "doc_row", "rank"]]


def run_study(config: PipelineConfig) -> pd.DataFrame:
    out_dir = config.paths.cache / "blocking_study"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = make_split_manifest(config)
    universe = manifest[manifest["val_dev"]]
    scope_ids = set(universe["source1_entity_id"])
    owner = _truth_owner(config, scope_ids)
    blocking = BlockingConfig(channels=STUDY_CHANNELS, hash_features=config.blocking.hash_features)

    timings = {}
    for country in sorted(universe["country"].unique()):
        s1 = load_normalized("train", 1, config.paths, columns=TEXT_COLUMNS, country=country)
        queries = s1[s1["entity_id"].isin(scope_ids)].reset_index(drop=True)
        del s1
        for source in (2, 3):
            part = out_dir / f"{_safe(country)}_s{source}.parquet"
            if part.is_file():
                continue
            corpus = load_normalized("train", source, config.paths, columns=TEXT_COLUMNS, country=country)
            started = time.perf_counter()
            candidates = generate_candidates(queries, corpus, blocking, config.n_jobs)
            n_docs = len(corpus)
            keys = candidates.query_rows.astype(np.int64) * n_docs + candidates.doc_rows
            frame = pd.DataFrame({"key": keys})
            for name, rank in candidates.ranks.items():
                frame[name] = rank
            exact_seconds = time.perf_counter()
            for name, column in EXACT_CHANNELS.items():
                exact = _exact_channel(queries, corpus, column)
                exact_keys = exact["query_row"].to_numpy(np.int64) * n_docs + exact["doc_row"].to_numpy(np.int64)
                frame = frame.merge(
                    pd.DataFrame({"key": exact_keys, name: exact["rank"].to_numpy(np.float32)}),
                    on="key",
                    how="outer",
                )
            exact_seconds = time.perf_counter() - exact_seconds
            query_rows = (frame["key"].to_numpy() // n_docs).astype(np.int64)
            doc_rows = (frame["key"].to_numpy() % n_docs).astype(np.int64)
            frame.insert(0, "source1_entity_id", queries["entity_id"].to_numpy(object)[query_rows])
            frame.insert(1, "target_id", corpus["entity_id"].to_numpy(object)[doc_rows])
            frame["source"] = np.int8(source)
            frame["label"] = (
                frame["target_id"].map(owner).to_numpy(object) == frame["source1_entity_id"].to_numpy(object)
            ).astype(np.int8)
            frame.drop(columns=["key"]).to_parquet(part, index=False)
            timings[f"{country}|S{source}"] = {
                "queries": len(queries),
                "corpus": n_docs,
                "channels": candidates.diagnostics,
                "exact_seconds": round(exact_seconds, 2),
                "total_seconds": round(time.perf_counter() - started, 2),
            }
            print(f"[study] {country} S{source}: {json.dumps(timings[f'{country}|S{source}'])}", flush=True)
            del candidates, frame, corpus
            gc.collect()
    if timings:
        (out_dir / "timings.json").write_text(json.dumps(timings, indent=2))
    return pd.concat([pd.read_parquet(p) for p in sorted(out_dir.glob("*.parquet"))], ignore_index=True)


def _evaluate(frame: pd.DataFrame, ks: dict[str, int], total_true: int, n_s1: int) -> dict:
    selected = np.zeros(len(frame), dtype=bool)
    for name, k in ks.items():
        if k > 0:
            rank = frame[name].to_numpy()
            selected |= rank <= k
    labels = frame["label"].to_numpy().astype(bool)
    return {
        **{f"k_{n}": k for n, k in ks.items()},
        "recall": float((selected & labels).sum() / total_true),
        "cands_per_s1": float(selected.sum() / n_s1),
    }


def analyze(frame: pd.DataFrame, manifest: pd.DataFrame) -> dict:
    universe = manifest[manifest["val_dev"]]
    total_true = int(universe["n_true"].sum())
    n_s1 = len(universe)
    channels = [c.name for c in STUDY_CHANNELS] + list(EXACT_CHANNELS)
    zero = {c: 0 for c in channels}

    single = []
    for name in channels:
        for k in (1, 3, 5, 10, 15, 20, 30):
            if name in EXACT_CHANNELS and k not in (EXACT_CAP, 30):
                continue
            single.append({"channel": name, **_evaluate(frame, {**zero, name: k}, total_true, n_s1)})

    exp001_sequence = []
    for k in (10, 20, 30):
        steps = [
            ("A name_exact", {"name_exact": EXACT_CAP}),
            ("B +addr_exact", {"name_exact": EXACT_CAP, "addr_exact": EXACT_CAP}),
            ("C +name_char3", {"name_exact": EXACT_CAP, "addr_exact": EXACT_CAP, "name_char3": k}),
            ("D +addr_word", {"name_exact": EXACT_CAP, "addr_exact": EXACT_CAP, "name_char3": k, "addr_word": k}),
        ]
        for label, ks in steps:
            exp001_sequence.append({"step": label, "k": k, **_evaluate(frame, {**zero, **ks}, total_true, n_s1)})

    grid = []
    options = (0, 5, 10, 20, 30)
    for k_c3, k_nw, k_aw, k_naw, k_c3a in itertools.product(options, repeat=5):
        ks = {**zero, "name_char3": k_c3, "name_word": k_nw, "addr_word": k_aw,
              "name_addr_word": k_naw, "char3_addr": k_c3a}
        if not any(ks.values()):
            continue
        grid.append(_evaluate(frame, ks, total_true, n_s1))
    grid_frame = pd.DataFrame(grid).sort_values("cands_per_s1")
    frontier = grid_frame[grid_frame["recall"] > grid_frame["recall"].cummax().shift(fill_value=-1)]

    labels = frame["label"].to_numpy().astype(bool)
    return {
        "val_dev_s1": n_s1,
        "true_pairs": total_true,
        "true_pairs_retrieved_by_any_channel_any_k": float(labels.sum() / total_true),
        "single_channel": single,
        "exp001_sequence": exp001_sequence,
        "frontier": frontier.to_dict(orient="records"),
    }


def main() -> int:
    config = PipelineConfig()
    frame = run_study(config)
    manifest = make_split_manifest(config)
    report = analyze(frame, manifest)
    out = config.paths.cache / "blocking_study" / "report.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "single_channel"}, indent=2))
    print(pd.DataFrame(report["single_channel"]).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
