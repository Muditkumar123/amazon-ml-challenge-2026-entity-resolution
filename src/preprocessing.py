"""Generic, country-agnostic text normalization and the cached preprocessing stage.

Normalization (``norm-v1``):

1. Casefold.
2. Remove diacritics from *Latin* letters only (noise injects random accents such as
   "Léarning"; stripping marks after non-Latin letters would destroy Indic vowel
   signs).
3. ``&`` -> `` and ``.
4. Apostrophes are deleted without a space ("Winni's" -> "winnis").
5. A dot between two letters is deleted ("M.D." -> "md", "S.No" -> "sno"); a dot
   next to a digit becomes a separator ("No.502" -> "no 502").
6. Every other character that is not a letter, digit, or combining mark becomes a
   separator; whitespace is collapsed.
7. Leading zeros are removed from tokens that start with a digit ("0701" -> "701").

No legal-suffix removal, abbreviation expansion, transliteration, or country-specific
rule is applied here; those are separate, measurable experiments.
"""

from __future__ import annotations

import re
import time
import unicodedata
from multiprocessing import Pool

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import NORMALIZATION_VERSION, Paths
from .io_utils import SOURCE_COLUMNS

_APOSTROPHES = "'‘’ʼ`´"
_APOS_RE = re.compile(f"[{_APOSTROPHES}]")
_DOT_BETWEEN_LETTERS = re.compile(r"(?<=[^\W\d_])\.(?=[^\W\d_])")
_NON_ALNUM_ASCII = re.compile(r"[^a-z0-9]+")
_LEADING_ZEROS = re.compile(r"\b0+(?=\d)")
_LATIN_LIMIT = "ɐ"  # end of Latin Extended-B


def _map_non_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    out = []
    previous_latin = False
    for char in decomposed:
        category = unicodedata.category(char)
        major = category[0]
        if major == "M":
            if previous_latin:
                continue  # Latin diacritic
            out.append(char)
        elif major in ("L", "N"):
            out.append(char)
            previous_latin = major == "L" and char < _LATIN_LIMIT
        else:
            out.append(" ")
            previous_latin = False
    return unicodedata.normalize("NFC", "".join(out))


def normalize_text(value: str | None) -> str:
    """Deterministic normalization of a business name or address (see module doc)."""

    if not value:
        return ""
    text = value.casefold()
    text = text.replace("&", " and ")
    text = _APOS_RE.sub("", text)
    text = _DOT_BETWEEN_LETTERS.sub("", text)
    if text.isascii():
        text = _NON_ALNUM_ASCII.sub(" ", text)
    else:
        text = _map_non_ascii(text)
    text = " ".join(text.split())
    return _LEADING_ZEROS.sub("", text)


def normalize_record(record: dict) -> dict:
    """Normalize one raw source record (dict with the four TSV columns)."""

    return {
        "entity_id": record["entity_id"].strip(),
        "country": (record.get("country") or "").strip(),
        "name_norm": normalize_text(record.get("business_name")),
        "addr_norm": normalize_text(record.get("business_address")),
    }


def _normalize_many(values: list[str]) -> list[str]:
    return [normalize_text(value) for value in values]


def _parallel_normalize(values: list[str], pool: Pool, chunk: int = 50_000) -> list[str]:
    chunks = [values[i : i + chunk] for i in range(0, len(values), chunk)]
    out: list[str] = []
    for part in pool.imap(_normalize_many, chunks):
        out.extend(part)
    return out


def preprocess_split(
    split: str, paths: Paths, n_jobs: int = 8, force: bool = False, chunksize: int = 500_000
) -> None:
    """Normalize every source file of a split once and cache it as parquet.

    Streams the TSV in chunks to keep memory bounded. Cached columns: entity_id,
    country, name_norm, addr_norm, name_raw, addr_raw.
    """

    todo = [s for s in (1, 2, 3) if force or not paths.normalized(split, s).is_file()]
    if not todo:
        return
    with Pool(n_jobs) as pool:
        for source in todo:
            started = time.perf_counter()
            prefix = f"S{source}-"
            target = paths.normalized(split, source)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".partial")
            writer = None
            rows = 0
            reader = pd.read_csv(
                paths.source_tsv(split, source),
                sep="\t",
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                chunksize=chunksize,
            )
            for frame in reader:
                if list(frame.columns) != SOURCE_COLUMNS:
                    raise ValueError(f"{split} source{source}: columns {list(frame.columns)}")
                bad = ~frame["entity_id"].str.startswith(prefix)
                if bad.any():
                    raise ValueError(f"{split} source{source}: {int(bad.sum())} ids lack {prefix}")
                out = pd.DataFrame(
                    {
                        "entity_id": frame["entity_id"].str.strip(),
                        "country": frame["country"].str.strip(),
                        "name_norm": _parallel_normalize(frame["business_name"].tolist(), pool),
                        "addr_norm": _parallel_normalize(frame["business_address"].tolist(), pool),
                        "name_raw": frame["business_name"],
                        "addr_raw": frame["business_address"],
                    }
                )
                table = pa.Table.from_pandas(out, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(partial, table.schema)
                writer.write_table(table)
                rows += len(out)
            if writer is None:
                raise ValueError(f"{split} source{source}: empty file")
            writer.close()
            ids = pq.read_table(partial, columns=["entity_id"]).column("entity_id")
            if pc.count_distinct(ids).as_py() != rows:
                raise ValueError(f"{split} source{source}: duplicate entity ids")
            partial.replace(target)
            print(
                f"[preprocess] {split} source{source}: {rows:,} rows "
                f"({NORMALIZATION_VERSION}) in {time.perf_counter() - started:.1f}s",
                flush=True,
            )


def load_normalized(
    split: str,
    source: int,
    paths: Paths,
    columns: list[str] | None = None,
    country: str | None = None,
) -> pd.DataFrame:
    filters = [("country", "==", country)] if country is not None else None
    return pd.read_parquet(paths.normalized(split, source), columns=columns, filters=filters)
