#!/usr/bin/env python3
"""Build the reproducible EDA notebook without embedding generated outputs."""

import platform
from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "01_eda_and_baseline.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


cells = [
    md(
        """
        # Amazon ML Challenge 2026 — EDA and Baseline

        This is the primary interactive analysis notebook for the business entity
        resolution challenge. It separates descriptive analysis, validation design,
        candidate generation, scoring, and error analysis so experiments remain
        controlled. It uses only the supplied TSV files—no external identity lookup,
        geocoding, or data augmentation.

        The raw dataset is roughly 2.5 GB. To remain runnable on a laptop, the
        notebook loads deterministic row samples for interactive tables while using
        the full streaming audit in `analysis/initial_dataset_audit.py` for exact
        shapes, missingness, country counts, ground-truth distributions, and
        normalized exact-match rates.
        """
    ),
    md(
        """
        ## 1. Challenge Setup

        Fix randomness and resolve paths independently of whether Jupyter starts in
        the project root or the `notebooks/` directory. Capturing package versions
        makes later experiment comparisons reproducible.
        """
    ),
    code(
        """
        from __future__ import annotations

        import json
        import platform
        import random
        import re
        import sys
        import unicodedata
        from pathlib import Path

        import matplotlib
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from IPython.display import display

        SEED = 2026
        random.seed(SEED)
        np.random.seed(SEED)

        ROOT = Path.cwd().resolve()
        if ROOT.name == "notebooks":
            ROOT = ROOT.parent
        if not (ROOT / "dataset").is_dir():
            raise FileNotFoundError("Run this notebook from the project root or notebooks/ directory.")
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))

        PATHS = {
            "train_source1": ROOT / "dataset/train/train_source1.tsv",
            "train_source2": ROOT / "dataset/train/train_source2.tsv",
            "train_source3": ROOT / "dataset/train/train_source3.tsv",
            "train_ground_truth": ROOT / "dataset/train/train_ground_truth.tsv",
            "test_source1": ROOT / "dataset/test/test_source1.tsv",
            "test_source2": ROOT / "dataset/test/test_source2.tsv",
            "test_source3": ROOT / "dataset/test/test_source3.tsv",
        }
        missing_files = [str(path) for path in PATHS.values() if not path.is_file()]
        if missing_files:
            raise FileNotFoundError("Missing required files: " + ", ".join(missing_files))

        versions = {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        }
        versions
        """
    ),
    md(
        """
        ## 2. Load Training Data

        Interactive work defaults to the first 100,000 rows of each table to keep
        memory predictable. Set `LOAD_FULL_TABLES=True` only on a machine with enough
        RAM. Full-dataset measurements are produced separately by the streaming audit,
        so sampled rows are never mislabeled as complete statistics.
        """
    ),
    code(
        """
        LOAD_FULL_TABLES = False
        SAMPLE_ROWS = 100_000
        NROWS = None if LOAD_FULL_TABLES else SAMPLE_ROWS

        def load_tsv(path: Path, nrows=NROWS) -> pd.DataFrame:
            return pd.read_csv(
                path,
                sep="\\t",
                dtype="string",
                keep_default_na=False,
                na_filter=False,
                nrows=nrows,
            )

        train_source1 = load_tsv(PATHS["train_source1"])
        train_source2 = load_tsv(PATHS["train_source2"])
        train_source3 = load_tsv(PATHS["train_source3"])
        train_ground_truth = load_tsv(PATHS["train_ground_truth"])

        train_tables = {
            "train_source1": train_source1,
            "train_source2": train_source2,
            "train_source3": train_source3,
            "train_ground_truth": train_ground_truth,
        }
        pd.Series({name: len(frame) for name, frame in train_tables.items()}, name="loaded_rows")
        """
    ),
    md(
        """
        ## 3. Load Test Data

        Test tables are inspected only for schema, missingness, text behavior, and
        open-set country support. They are not used for threshold selection or
        validation scoring.
        """
    ),
    code(
        """
        test_source1 = load_tsv(PATHS["test_source1"])
        test_source2 = load_tsv(PATHS["test_source2"])
        test_source3 = load_tsv(PATHS["test_source3"])

        test_tables = {
            "test_source1": test_source1,
            "test_source2": test_source2,
            "test_source3": test_source3,
        }
        pd.Series({name: len(frame) for name, frame in test_tables.items()}, name="loaded_rows")
        """
    ),
    md(
        """
        ## 4. Basic Dataset Inspection

        Confirm separators, schemas, string dtypes, example values, and ID uniqueness
        before deriving features. Duplicate checks below apply to the loaded tables;
        the full audit supplies complete shape and ground-truth integrity checks.
        """
    ),
    code(
        """
        all_tables = {**train_tables, **test_tables}
        inspection = []
        for name, frame in all_tables.items():
            inspection.append({
                "table": name,
                "loaded_shape": frame.shape,
                "columns": list(frame.columns),
                "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
            })
        pd.DataFrame(inspection)
        """
    ),
    code(
        """
        for name, frame in all_tables.items():
            print(f"\\n{name}")
            display(frame.head(3))
        """
    ),
    code(
        """
        duplicate_checks = []
        for name, frame in all_tables.items():
            id_column = "source1_entity_id" if name == "train_ground_truth" else "entity_id"
            duplicate_checks.append({
                "table": name,
                "scope": "loaded rows",
                "duplicate_id_rows": int(frame[id_column].duplicated().sum()),
            })
        pd.DataFrame(duplicate_checks)
        """
    ),
    md(
        """
        ### Full streaming audit

        This cell reuses the repository audit script. If its JSON result is absent,
        it scans all seven TSVs in chunks and writes both JSON and Markdown reports.
        This can take several minutes but avoids loading all tables simultaneously.
        """
    ),
    code(
        """
        from analysis.initial_dataset_audit import audit_dataset, render_markdown

        AUDIT_JSON = ROOT / "analysis/initial_dataset_audit.json"
        AUDIT_MD = ROOT / "analysis/initial_dataset_audit.md"
        if AUDIT_JSON.is_file():
            audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
        else:
            audit = audit_dataset(ROOT, chunksize=200_000)
            AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
            AUDIT_MD.write_text(render_markdown(audit), encoding="utf-8")

        full_shapes = pd.DataFrame([
            {"table": name, "rows": stats["rows"], "columns": stats["columns"]}
            for name, stats in audit["files"].items()
        ])
        full_shapes
        """
    ),
    md(
        """
        ## 5. Missing Value Analysis

        Missing names and addresses change which similarity features are meaningful.
        Empty strings are treated as missing, and empty-empty is never evidence of a
        match.
        """
    ),
    code(
        """
        missing_rows = []
        for table, stats in audit["files"].items():
            for column, values in stats["missing"].items():
                missing_rows.append({"table": table, "column": column, **values})
        missing_summary = pd.DataFrame(missing_rows)
        missing_summary
        """
    ),
    md(
        """
        ## 6. Country Distribution

        Country is useful as a compatibility signal, but it must remain an open-set
        string feature because France appears only in test data.
        """
    ),
    code(
        """
        country_rows = []
        for table, stats in audit["files"].items():
            for country, count in stats["countries"].items():
                country_rows.append({"table": table, "country": country, "count": count})
        country_distribution = pd.DataFrame(country_rows)
        display(country_distribution)
        country_distribution.pivot(index="table", columns="country", values="count").fillna(0).plot(
            kind="bar", figsize=(11, 4), title="Country distribution (full data)"
        )
        plt.ylabel("records")
        plt.tight_layout()
        """
    ),
    md(
        """
        ## 7. Ground Truth Parsing

        Parse comma-separated target IDs into lists without treating an empty string
        as a target. Keeping the S1 ID beside every pair preserves entity grouping.
        """
    ),
    code(
        """
        def parse_match_ids(value: str) -> list[str]:
            return [item.strip() for item in str(value).split(",") if item.strip()]

        parsed_ground_truth = train_ground_truth.assign(
            matched_ids=train_ground_truth["matched_entity_ids"].map(parse_match_ids)
        )
        parsed_ground_truth[["source1_entity_id", "matched_ids"]].head()
        """
    ),
    md(
        """
        ## 8. Match Distribution

        Macro F0.5 gives each S1 entity equal weight. Measure zero-, one-, and
        multi-match entities separately, and distinguish S2 from S3 links.
        """
    ),
    code(
        """
        match_stats = parsed_ground_truth[["source1_entity_id", "matched_ids"]].copy()
        match_stats["match_count"] = match_stats["matched_ids"].str.len()
        match_stats["s2_count"] = match_stats["matched_ids"].map(
            lambda ids: sum(item.startswith("S2-") for item in ids)
        )
        match_stats["s3_count"] = match_stats["matched_ids"].map(
            lambda ids: sum(item.startswith("S3-") for item in ids)
        )

        loaded_match_summary = pd.Series({
            "loaded_s1_entities": len(match_stats),
            "singletons": int(match_stats["match_count"].eq(0).sum()),
            "singleton_percentage": float(match_stats["match_count"].eq(0).mean() * 100),
            "multi_match_entities": int(match_stats["match_count"].gt(1).sum()),
            "s2_true_pairs": int(match_stats["s2_count"].sum()),
            "s3_true_pairs": int(match_stats["s3_count"].sum()),
        })
        display(loaded_match_summary)
        display(match_stats["match_count"].value_counts().sort_index().rename("loaded_entities"))
        display(pd.Series(audit["ground_truth"], name="full_dataset"))
        """
    ),
    md(
        """
        ## 9. Basic Text Statistics

        Length and token-count distributions reveal field sparsity and extreme values
        that can distort edit similarities. These diagnostics use the loaded sample.
        """
    ),
    code(
        """
        def text_statistics(frame: pd.DataFrame, table: str) -> pd.DataFrame:
            rows = []
            for field in ("business_name", "business_address"):
                text = frame[field].fillna("").astype(str)
                lengths = text.str.len()
                token_counts = text.str.split().str.len().fillna(0)
                rows.append({
                    "table": table,
                    "field": field,
                    "empty": int(text.str.strip().eq("").sum()),
                    "length_mean": float(lengths.mean()),
                    "length_p50": float(lengths.quantile(0.50)),
                    "length_p95": float(lengths.quantile(0.95)),
                    "length_max": int(lengths.max()),
                    "tokens_mean": float(token_counts.mean()),
                    "tokens_p95": float(token_counts.quantile(0.95)),
                })
            return pd.DataFrame(rows)

        text_summary = pd.concat(
            [text_statistics(frame, name) for name, frame in all_tables.items() if "business_name" in frame],
            ignore_index=True,
        )
        text_summary
        """
    ),
    md(
        """
        ## 10. Initial Normalization Exploration

        Start conservatively: Unicode NFKC, case folding, punctuation-to-space, and
        whitespace collapse. Do not yet remove legal suffixes, transliterate scripts,
        or apply country-specific address rules; each aggressive step needs an
        isolated experiment.
        """
    ),
    code(
        """
        def normalize_text(value: str) -> str:
            value = unicodedata.normalize("NFKC", str(value)).casefold()
            return " ".join("".join(ch if ch.isalnum() else " " for ch in value).split())

        normalization_examples = pd.concat([
            train_source1[["business_name", "business_address"]].head(5),
            train_source2[["business_name", "business_address"]].head(5),
            test_source2[["business_name", "business_address"]].head(5),
        ], ignore_index=True)
        normalization_examples["normalized_name"] = normalization_examples["business_name"].map(normalize_text)
        normalization_examples["normalized_address"] = normalization_examples["business_address"].map(normalize_text)
        normalization_examples
        """
    ),
    md(
        """
        ## 11. True-Pair Similarity Analysis

        Exact normalized agreement estimates how far simple equality can go. Token
        Jaccard examples expose true matches that require fuzzy retrieval. The pair
        table here is the overlap of the loaded samples; full exact-agreement rates
        come from the streaming audit and are displayed first.
        """
    ),
    code(
        """
        exact_full = []
        for field, groups in audit["exact_normalized_true_pair_matches"].items():
            for source, values in groups.items():
                exact_full.append({"field": field, "source": source, **values})
        pd.DataFrame(exact_full)
        """
    ),
    code(
        """
        s1_pair_fields = train_source1[["entity_id", "business_name", "business_address"]].rename(
            columns={
                "entity_id": "source1_entity_id",
                "business_name": "s1_name",
                "business_address": "s1_address",
            }
        )
        target_fields = pd.concat([
            train_source2[["entity_id", "business_name", "business_address"]],
            train_source3[["entity_id", "business_name", "business_address"]],
        ], ignore_index=True).rename(columns={
            "entity_id": "target_entity_id",
            "business_name": "target_name",
            "business_address": "target_address",
        })
        exploded = parsed_ground_truth[["source1_entity_id", "matched_ids"]].explode("matched_ids").rename(
            columns={"matched_ids": "target_entity_id"}
        )
        sampled_true_pairs = (
            exploded[exploded["target_entity_id"].astype(str).ne("")]
            .merge(s1_pair_fields, on="source1_entity_id", how="inner", validate="many_to_one")
            .merge(target_fields, on="target_entity_id", how="inner", validate="many_to_one")
        )
        print(f"True pairs present in all loaded samples: {len(sampled_true_pairs):,}")
        sampled_true_pairs.head()
        """
    ),
    code(
        """
        def token_jaccard(left: str, right: str) -> float:
            left_tokens = set(normalize_text(left).split())
            right_tokens = set(normalize_text(right).split())
            if not left_tokens or not right_tokens:
                return 0.0
            return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)

        if not sampled_true_pairs.empty:
            sampled_true_pairs = sampled_true_pairs.copy()
            sampled_true_pairs["exact_name"] = sampled_true_pairs.apply(
                lambda row: bool(normalize_text(row.s1_name)) and normalize_text(row.s1_name) == normalize_text(row.target_name), axis=1
            )
            sampled_true_pairs["exact_address"] = sampled_true_pairs.apply(
                lambda row: bool(normalize_text(row.s1_address)) and normalize_text(row.s1_address) == normalize_text(row.target_address), axis=1
            )
            sampled_true_pairs["name_token_jaccard"] = sampled_true_pairs.apply(
                lambda row: token_jaccard(row.s1_name, row.target_name), axis=1
            )
            sampled_true_pairs["address_token_jaccard"] = sampled_true_pairs.apply(
                lambda row: token_jaccard(row.s1_address, row.target_address), axis=1
            )
            display(sampled_true_pairs[["exact_name", "exact_address", "name_token_jaccard", "address_token_jaccard"]].describe())
            difficult = sampled_true_pairs.assign(
                combined_overlap=sampled_true_pairs["name_token_jaccard"] + sampled_true_pairs["address_token_jaccard"]
            ).nsmallest(15, "combined_overlap")
            display(difficult[[
                "source1_entity_id", "target_entity_id", "s1_name", "target_name",
                "s1_address", "target_address", "name_token_jaccard", "address_token_jaccard",
            ]])
        else:
            print("No true pairs overlap the loaded row samples; increase SAMPLE_ROWS for examples.")
        """
    ),
    md(
        """
        ## 12. Validation Split Exploration

        Split on S1 entities—not candidate-pair rows—so every pair for one reference
        entity stays in exactly one fold. Then check whether any S2/S3 target ID is
        linked to S1 entities on both sides; such cross-entity reuse would create a
        secondary leakage path.
        """
    ),
    code(
        """
        unique_s1 = parsed_ground_truth["source1_entity_id"].drop_duplicates().to_numpy()
        rng = np.random.default_rng(SEED)
        shuffled = rng.permutation(unique_s1)
        split_at = int(0.8 * len(shuffled))
        fit_s1 = set(shuffled[:split_at])
        validation_s1 = set(shuffled[split_at:])

        split_pairs = exploded[exploded["target_entity_id"].astype(str).ne("")].copy()
        fit_targets = set(split_pairs.loc[split_pairs["source1_entity_id"].isin(fit_s1), "target_entity_id"])
        validation_targets = set(split_pairs.loc[split_pairs["source1_entity_id"].isin(validation_s1), "target_entity_id"])

        split_diagnostics = pd.Series({
            "fit_s1": len(fit_s1),
            "validation_s1": len(validation_s1),
            "s1_overlap": len(fit_s1 & validation_s1),
            "target_ids_crossing_s1_splits": len(fit_targets & validation_targets),
        })
        split_diagnostics
        """
    ),
    md(
        """
        ## 13. Candidate Generation Baseline

        **Deferred until the initial EDA is reviewed.** The first controlled baseline
        will union conservative normalized-exact blocks with top-k character n-gram
        TF-IDF retrieval for name and address, measuring candidate recall before any
        classifier is introduced. The implementation should live in reusable project
        code once the production owner defines that interface; this notebook will
        orchestrate and visualize the experiment rather than duplicate the pipeline.
        """
    ),
    code(
        """
        candidate_baseline_status = pd.Series({
            "experiment_id": "EXP-001",
            "status": "proposed_not_run",
            "candidate_method": "exact-normalized union top-k char-TFIDF name/address",
            "blocking_recall": np.nan,
            "mean_candidates_per_s1": np.nan,
        })
        candidate_baseline_status
        """
    ),
    md(
        """
        ## 14. Baseline Evaluation

        When EXP-001 is run, evaluate candidate recall independently, then tune the
        final decision threshold directly on entity-level macro F0.5. Always report
        singleton accuracy and non-singleton F0.5 alongside pair precision/recall.
        """
    ),
    code(
        """
        from validation.metrics import score_entity, score_predictions

        metric_sanity_check = score_entity(
            truth=["S2-00047", "S3-00812"],
            prediction=["S2-00047", "S2-00193", "S3-00812"],
        )
        metric_sanity_check
        """
    ),
    md(
        """
        ## 15. Error Analysis

        Populate this section only after a scored baseline exists. Preserve separate
        tables for false positives, false negatives after scoring, true pairs absent
        from the candidate set, and singleton false merges. This separation prevents
        blocking failures from being mistaken for classifier failures.
        """
    ),
    code(
        """
        error_analysis_tables = {
            "false_positives": pd.DataFrame(),
            "false_negatives": pd.DataFrame(),
            "missed_candidates": pd.DataFrame(),
            "singleton_failures": pd.DataFrame(),
        }
        {name: len(frame) for name, frame in error_analysis_tables.items()}
        """
    ),
    md(
        """
        ## 16. Experiment Summary

        Append one row per controlled experiment. Metrics remain missing until they
        have actually been computed; planned work is not reported as a result.
        """
    ),
    code(
        """
        experiment_summary = pd.DataFrame([
            {
                "experiment_id": "EXP-001",
                "change": "Initial exact + char-TFIDF candidate union",
                "validation_setup": "entity-level S1 split (planned)",
                "blocking_recall": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "macro_f0_5": np.nan,
                "singleton_accuracy": np.nan,
                "runtime_seconds": np.nan,
                "verdict": "Proposed; not executed",
            }
        ])
        experiment_summary
        """
    ),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": platform.python_version()},
    },
)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(OUTPUT)
