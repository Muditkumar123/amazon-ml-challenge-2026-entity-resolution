"""Neural text-embedding features (Track C, DEC-020/DEC-026) — cache, encoding, pair cosines.

Embeddings are computed from the RAW source text (generic, script-preserving; the
multilingual encoders do their own tokenization), per record and per field:

    name      business_name
    addr      business_address
    combined  "[NAME] <business_name> [ADDRESS] <business_address>"

Cache layout (one directory per content signature = model id + pinned revision + text
version + prefix + max length + dtype; one sub-directory per field). Each append writes
``chunk_NNN.ids.parquet`` + ``chunk_NNN.npy`` (L2-normalised float16). Only ids not yet
cached are encoded, so identical embeddings are never duplicated between experiments.

    python -m src.embeddings bench --model e5-small --device cuda:0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig

TEXT_VERSION = "raw-v1"  # bump if text construction changes (DEC-024)
FIELDS = ("name", "addr", "combined")


@dataclass(frozen=True)
class EmbeddingModel:
    key: str
    hf_id: str
    revision: str  # pinned commit (verified licence at this revision)
    license: str
    parameters: int
    dim: int
    max_seq_length: int  # used for encoding (business names/addresses are short)
    prefix: str = ""


MODELS = {
    "e5-small": EmbeddingModel("e5-small", "intfloat/multilingual-e5-small",
                               "614241f622f53c4eeff9890bdc4f31cfecc418b3", "MIT", 117_654_272, 384, 128, "query: "),
    "labse": EmbeddingModel("labse", "sentence-transformers/LaBSE",
                            "836121a0533e5664b21c7aacc5d22951f2b8b25b", "Apache-2.0", 470_927_360, 768, 128),
    "bge-m3": EmbeddingModel("bge-m3", "BAAI/bge-m3",
                             "5617a9f61b028005a4858fdac845db406aefb181", "MIT", 567_754_752, 1024, 128),  # counted from loaded weights
}


def signature(model: EmbeddingModel) -> str:
    payload = json.dumps({"model": asdict(model), "text": TEXT_VERSION, "dtype": "float16", "normalized": True},
                         sort_keys=True)
    return f"{model.key}-{hashlib.sha1(payload.encode()).hexdigest()[:10]}"


def build_texts(names: pd.Series, addrs: pd.Series, field: str) -> list[str]:
    names = names.fillna("").astype(str).str.strip()
    addrs = addrs.fillna("").astype(str).str.strip()
    if field == "name":
        return names.tolist()
    if field == "addr":
        return addrs.tolist()
    if field == "combined":
        return ("[NAME] " + names + " [ADDRESS] " + addrs).tolist()
    raise ValueError(field)


class Encoder:
    def __init__(self, model: EmbeddingModel, device: str, batch_size: int = 1024):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model = model
        self.st = SentenceTransformer(model.hf_id, revision=model.revision, device=device,
                                      model_kwargs={"torch_dtype": torch.float16})
        self.st.max_seq_length = model.max_seq_length
        self.batch_size = batch_size
        self.torch = torch

    def encode(self, texts: list[str]) -> np.ndarray:
        texts = [self.model.prefix + t for t in texts]
        # Sort by length so padded batches stay short; restore order afterwards.
        order = np.argsort([len(t) for t in texts], kind="stable")
        out = self.st.encode([texts[i] for i in order], batch_size=self.batch_size, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False)
        result = np.empty_like(out)
        result[order] = out
        return result.astype(np.float16)


class EmbeddingCache:
    def __init__(self, config: PipelineConfig, model: EmbeddingModel):
        self.model = model
        self.root = config.paths.cache / "embeddings" / signature(model)

    def _dir(self, field: str) -> Path:
        return self.root / field

    def cached_ids(self, field: str) -> pd.Index:
        parts = sorted(self._dir(field).glob("chunk_*.ids.parquet"))
        if not parts:
            return pd.Index([], dtype=object)
        return pd.Index(pd.concat([pd.read_parquet(p)["entity_id"] for p in parts], ignore_index=True))

    def ensure(self, frame: pd.DataFrame, field: str, encoder: Encoder | None, chunk: int = 2_000_000) -> dict:
        """Encode the rows of ``frame`` (entity_id, name_raw, addr_raw) not yet cached."""

        directory = self._dir(field)
        directory.mkdir(parents=True, exist_ok=True)
        have = self.cached_ids(field)
        todo = frame[~frame["entity_id"].isin(have)].drop_duplicates("entity_id")
        stats = {"requested": int(frame["entity_id"].nunique()), "cached_before": int(len(have)),
                 "encoded": int(len(todo)), "seconds": 0.0}
        if todo.empty:
            return stats
        if encoder is None:
            raise ValueError("encoder required to fill missing embeddings")
        started = time.perf_counter()
        next_id = len(list(directory.glob("chunk_*.ids.parquet")))
        for start in range(0, len(todo), chunk):
            part = todo.iloc[start:start + chunk]
            vectors = encoder.encode(build_texts(part["name_raw"], part["addr_raw"], field))
            np.save(directory / f"chunk_{next_id:03d}.npy", vectors)
            part[["entity_id"]].to_parquet(directory / f"chunk_{next_id:03d}.ids.parquet", index=False)
            next_id += 1
        stats["seconds"] = round(time.perf_counter() - started, 1)
        (self.root / "model.json").write_text(json.dumps(asdict(self.model), indent=2))
        return stats

    def lookup(self, field: str) -> tuple[pd.Index, np.ndarray]:
        """All cached (ids, float16 matrix) for a field (row i of the matrix = ids[i])."""

        directory = self._dir(field)
        parts = sorted(directory.glob("chunk_*.ids.parquet"))
        ids = pd.concat([pd.read_parquet(p)["entity_id"] for p in parts], ignore_index=True)
        mats = [np.load(str(p).replace(".ids.parquet", ".npy"), mmap_mode="r") for p in parts]
        return pd.Index(ids), np.concatenate(mats)


def pair_cosines(q_ids: np.ndarray, d_ids: np.ndarray, index: pd.Index, matrix: np.ndarray,
                 block: int = 2_000_000) -> np.ndarray:
    """cos(q, d) for aligned id arrays (vectors are L2-normalised)."""

    qi, di = index.get_indexer(q_ids), index.get_indexer(d_ids)
    if (qi < 0).any() or (di < 0).any():
        raise KeyError(f"{int((qi < 0).sum())} query / {int((di < 0).sum())} doc ids missing from the cache")
    out = np.empty(len(qi), dtype=np.float32)
    for s in range(0, len(qi), block):
        a = matrix[qi[s:s + block]].astype(np.float32)
        b = matrix[di[s:s + block]].astype(np.float32)
        out[s:s + block] = np.einsum("ij,ij->i", a, b)
    return out


def bench(model_key: str, device: str, n: int) -> dict:
    import torch

    config = PipelineConfig()
    model = MODELS[model_key]
    from .preprocessing import load_normalized

    frames = [load_normalized("train", s, config.paths, columns=["name_raw", "addr_raw", "country"]) for s in (2, 3)]
    sample = pd.concat(frames).sample(n=n, random_state=7)
    t0 = time.perf_counter()
    enc = Encoder(model, device)
    load_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats(device)
    result = {"model": asdict(model), "device": device, "load_seconds": round(load_s, 1),
              "parameters_counted": int(sum(p.numel() for p in enc.st.parameters())), "fields": {}}
    for field in FIELDS:
        texts = build_texts(sample["name_raw"], sample["addr_raw"], field)
        tok = enc.st.tokenizer([model.prefix + t for t in texts[:5000]], add_special_tokens=True)["input_ids"]
        lengths = np.array([len(x) for x in tok])
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        vec = enc.encode(texts)
        torch.cuda.synchronize(device)
        secs = time.perf_counter() - t0
        result["fields"][field] = {"texts": n, "seconds": round(secs, 2), "texts_per_second": round(n / secs),
                                   "token_len_p50": float(np.median(lengths)), "token_len_p99": float(np.percentile(lengths, 99)),
                                   "truncated_share_at_max": float((lengths > model.max_seq_length).mean()),
                                   "dim": int(vec.shape[1])}
    result["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / 1024**3, 2)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--model", required=True, choices=sorted(MODELS))
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--n", type=int, default=50_000)
    b.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.command == "bench":
        result = bench(args.model, args.device, args.n)
        print(json.dumps(result, indent=2))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
