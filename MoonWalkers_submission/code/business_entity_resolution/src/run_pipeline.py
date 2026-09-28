"""MoonWalkers — end-to-end reproduction of the final submission HYB-FULL-V4-DIRECT-ROBUST.

Runs the real stage commands, in order, as child processes (``python -m src.<module> ...``), so each
stage can also be re-run on its own. Every stage writes versioned artifacts under ``artifacts/``,
``manifests/`` and ``models/`` (relative to the package root, or to $BER_ROOT) and skips work whose
artifacts already exist where the underlying module supports it.

    python -m src.run_pipeline --list
    python -m src.run_pipeline                          # everything, train + test
    python -m src.run_pipeline --from stage1_train_fold0  # resume
    python -m src.run_pipeline --only write_submission  # one stage

Final outputs: ``output/matching_results.tsv`` and ``output/candidate_pairs.tsv`` (+ inference_report.json).
GPU stages (bge-m3 embeddings, neural reverse search, cross-encoder fine-tuning and scoring) use
--gpu0 / --gpu1; all other stages are CPU.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]


def _embed(split: str, device: str) -> None:
    """bge-m3 embeddings (name / addr / combined) for every record of a split (Source 1, 2, 3)."""

    import pandas as pd

    from .config import PipelineConfig
    from .embeddings import MODELS, EmbeddingCache, Encoder
    from .preprocessing import load_normalized

    config = PipelineConfig()
    records = pd.concat([load_normalized(split, s, config.paths, columns=["entity_id", "name_raw", "addr_raw"]) for s in (1, 2, 3)],
                        ignore_index=True)
    cache, encoder = EmbeddingCache(config, MODELS["bge-m3"]), Encoder(MODELS["bge-m3"], device)
    for field in ("name", "addr", "combined"):
        print(field, cache.ensure(records, field, encoder), flush=True)


def _split_manifests() -> None:
    from .config import PipelineConfig
    from .split import make_split_manifest, write_split_manifest_v2

    config = PipelineConfig()
    make_split_manifest(config)
    print(write_split_manifest_v2(config)["roles"].keys(), flush=True)


def stages(a) -> list[tuple[str, list, dict]]:
    """(name, command or python callable, extra env) in execution order."""

    m = [sys.executable, "-m"]
    v3 = {"HYB_CACHE": "v3"}
    th = [*m, "src.test_hybrid"]
    out = [
        # ---- data preparation (CPU) ----
        ("preprocess", [*m, "src.pipeline", "preprocess", "--split", "all"], {}),
        ("split_manifests", _split_manifests, {}),
        # ---- ret-v2 sparse retrieval families on train (CPU) ----
        ("ret_reverse", [*m, "src.retrieval_v2", "reverse", "--n-jobs", str(a.jobs)], {}),
        ("ret_fallback", [*m, "src.retrieval_v2", "fallback", "--n-jobs", str(a.jobs)], {}),
        ("ret_learn_token_map", [*m, "src.retrieval_v2", "learn-map", "--n-jobs", str(a.jobs)], {}),
        ("ret_mapped", [*m, "src.retrieval_v2", "mapped", "--n-jobs", str(a.jobs)], {}),
        # ---- bge-m3 embeddings + ret-v3 neural reverse retrieval on train (GPU) ----
        ("embed_train", lambda: _embed("train", a.gpu0), {}),
        ("ret_neural_reverse", [*m, "src.retrieval_v3", "search", "--device", a.gpu0], {}),
        # ---- ret-v3 candidate + pair-feature cache, side features (CPU) ----
        ("pair_cache_v3", [*m, "src.pair_cache_v3", "build", "--n-jobs", str(a.jobs)], {}),
        ("competition_features", [*m, "src.hybrid", "competition"], v3),
        *[(f"bge_cosine_{f}", [*m, "src.neural_v2", "features", "--field", f], v3) for f in ("name", "addr", "combined")],
        # ---- Stage-1 LightGBM, 3-fold S1-level OOF on FIT_POOL (CPU) ----
        *[(f"stage1_train_fold{f}", [*m, "src.stack_v3", "stage1-train", "--folds", str(f), "--threads", str(a.threads)], v3) for f in range(3)],
        ("stage1_predict", [*m, "src.stack_v3", "stage1-predict"], v3),
        ("stage2_features", [*m, "src.stack_v3", "stage2-features"], v3),
        # ---- bge-reranker-v2-m3 hard-pair cross-encoder, 3 folds (GPU) ----
        ("ce_hardset", [*m, "src.stack_v3", "ce-hardset"], v3),
        *[(f"ce_train_fold{f}", [*m, "src.stack_v3", "ce-train", "--fold", str(f), "--device", a.gpu0], v3) for f in range(3)],
        ("ce_side", [*m, "src.stack_v3", "ce-side"], v3),
        # ---- Stage-2 LightGBM, 3-fold cross-fit (CPU) ----
        ("stage2_train", [*m, "src.stack_v3", "stage2-train", "--threads", str(a.threads)], v3),
        # ---- test side: same frozen components on the test split ----
        ("test_embed", [*th, "embed", "--fields", "name", "addr", "combined", "--device", a.gpu0], {}),
        ("test_ret_v2_families", [*th, "retrieve"], {}),
        ("test_ret_neural_reverse", [*th, "nsearch", "--device", a.gpu0], {}),
        ("test_pair_cache_v3", [*th, "cache", "--arch", "v3"], {}),
        ("test_competition_features", [*th, "competition", "--arch", "v3"], {}),
        *[(f"test_bge_cosine_{f}", [*th, "neural", "--field", f, "--arch", "v3"], {}) for f in ("name", "addr", "combined")],
        ("test_stage1", [*th, "stage1", "--arch", "v3"], {}),
        ("test_stage2_features", [*th, "s2feat", "--arch", "v3"], {}),
        ("test_ce_hardset", [*th, "ce-hardset", "--arch", "v3"], {}),
        *[(f"test_ce_score_fold{f}", [*th, "ce-score", "--fold", str(f), "--device", a.gpu0], {}) for f in range(3)],
        ("test_ce_side", [*th, "ce-side", "--arch", "v3"], {}),
        ("test_stage2", [*th, "stage2", "--arch", "v3"], {}),
        # ---- V4 direct-evidence specialist + final blend (CPU) ----
        *[(f"direct_features_{p}", [*m, "src.v4_dualce", "direct-features", "--part", p], {}) for p in ("fit", "legacy", "test")],
        ("direct_specialist_train", [*m, "src.v4_dualce", "direct-train"], {}),
        ("final_blend", [*m, "src.v4_dualce", "final-blend"], {}),
        ("test_final_score", [*m, "src.v4_dualce", "test-side", "--blend", "stage2_bge_direct"], {}),
        # ---- frozen decode: t=0.65, disagreement gate, drop-contested ownership; writes output/ ----
        ("write_submission", [*th, "write", "--arch", "v3", "--threshold", "0.65", "--gate", "--ownership", "drop",
                              "--score-side", "stage2_v4_stage2_bge_direct", "--out-dir", str(Path(a.root) / "output")], {}),
    ]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--from", dest="start", default=None)
    parser.add_argument("--only", default=None)
    parser.add_argument("--gpu0", default="cuda:0")
    parser.add_argument("--gpu1", default="cuda:1")
    parser.add_argument("--threads", type=int, default=32, help="LightGBM threads")
    parser.add_argument("--jobs", type=int, default=32, help="retrieval / feature worker processes")
    parser.add_argument("--root", default=os.environ.get("BER_ROOT", str(PKG_ROOT)),
                        help="working root holding dataset/, artifacts/, manifests/, models/, output/ (default: package root or $BER_ROOT)")
    a = parser.parse_args()
    os.environ["BER_ROOT"] = str(Path(a.root).resolve())
    plan = stages(a)
    names = [n for n, _, _ in plan]
    if a.list:
        print("\n".join(names))
        return 0
    if a.only:
        plan = [s for s in plan if s[0] == a.only]
    elif a.start:
        plan = plan[names.index(a.start):]
    if not plan:
        raise SystemExit("no matching stage; use --list")
    for name, cmd, env in plan:
        started = time.time()
        print(f"=== {name} ===", flush=True)
        if callable(cmd):
            cmd()
        else:
            full_env = {**os.environ, "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS", "8"),
                        "TOKENIZERS_PARALLELISM": "false", **env}
            if "HYB_CACHE" not in env:
                full_env.pop("HYB_CACHE", None)
            subprocess.run(cmd, check=True, cwd=PKG_ROOT, env=full_env)
        print(f"=== {name} done in {time.time() - started:.0f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
