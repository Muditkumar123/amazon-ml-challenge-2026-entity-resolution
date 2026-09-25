"""Unit tests for the production pipeline in src/ (owner: pipeline).

Run from the repository root:  python -m unittest discover -s tests -v
"""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.blocking import (
    build_inverted_index,
    prune_terms,
    topk_search,
    topk_search_sharded,
    union_candidates,
)
from src.inference import select_matches
from src.io_utils import parse_id_list, read_ground_truth, write_id_list_tsv
from src.metrics import evaluate_entity_level, evaluate_predictions, threshold_sweep
from src.preprocessing import normalize_record, normalize_text
from src.text_vectors import (
    analyze_char3,
    document_frequency,
    hash_counts,
    idf_from_df,
    pair_cosine,
    pair_overlap,
    tfidf,
)
from validation.metrics import score_predictions as reference_score_predictions


class NormalizationTests(unittest.TestCase):
    CASES = {
        "Darelle Verhagen, DPM, M.D., P.C.": "darelle verhagen dpm md pc",
        "TN, 0701 OLD GLORY ROAD": "tn 701 old glory road",
        "LLC Moncada Léarning Center": "llc moncada learning center",
        "Winni's Pizza Partners": "winnis pizza partners",
        "FLAT NO.502, B WING": "flat no 502 b wing",
        "Johnson & Johnson": "johnson and johnson",
        "AMERICAN CHOICE SERVICE [[LLC]]": "american choice service llc",
        "": "",
    }

    def test_expected_outputs(self):
        for raw, expected in self.CASES.items():
            self.assertEqual(normalize_text(raw), expected, raw)

    def test_deterministic_and_idempotent(self):
        rng = random.Random(7)
        alphabet = "abcXYZ 0123.,&'-/éüßरॉयलಕ#"
        for _ in range(500):
            raw = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
            once = normalize_text(raw)
            self.assertEqual(once, normalize_text(raw))
            self.assertEqual(once, normalize_text(once))

    def test_indic_vowel_signs_preserved(self):
        # Combining vowel signs must not split Devanagari words.
        self.assertEqual(normalize_text("रॉयल कंसल्टिंग"), "रॉयल कंसल्टिंग")

    def test_normalize_record_open_set_country(self):
        record = normalize_record(
            {"entity_id": " S1-1 ", "business_name": "Café Rue", "business_address": "5 bis Rue", "country": "France"}
        )
        self.assertEqual(record, {"entity_id": "S1-1", "country": "France", "name_norm": "cafe rue", "addr_norm": "5 bis rue"})


class GroundTruthTests(unittest.TestCase):
    def test_parse_id_list(self):
        self.assertEqual(parse_id_list(""), [])
        self.assertEqual(parse_id_list("S2-1,S3-2, S2-1 ,"), ["S2-1", "S3-2"])

    def test_read_ground_truth_with_singletons(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gt.tsv"
            path.write_text("source1_entity_id\tmatched_entity_ids\nS1-a\tS2-1,S3-2\nS1-b\t\n", encoding="utf-8")
            self.assertEqual(read_ground_truth(path), {"S1-a": ["S2-1", "S3-2"], "S1-b": []})

    def test_read_ground_truth_rejects_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gt.tsv"
            path.write_text("source1_entity_id\tmatched_entity_ids\nS1-a\tS2-1\nS1-a\t\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_ground_truth(path)


class RetrievalTests(unittest.TestCase):
    def _vectors(self, docs, queries, analyzer="char3"):
        d_counts = hash_counts(docs, analyzer, 2**16, n_jobs=1)
        df = document_frequency(d_counts)
        idf = idf_from_df(df, len(docs))
        return tfidf(hash_counts(queries, analyzer, 2**16, n_jobs=1), idf), tfidf(d_counts, idf), df

    def test_topk_matches_brute_force(self):
        rng = random.Random(3)
        words = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "zeta"]
        docs = [" ".join(rng.sample(words, 3)) for _ in range(300)]
        queries = [" ".join(rng.sample(words, 2)) for _ in range(40)]
        q, d, df = self._vectors(docs, queries, "word")
        index = build_inverted_index(d, df, max_df=10**9)
        top_docs, top_scores = topk_search(q, index, k=5)
        dense = (q @ d.T).toarray()
        for row in range(len(queries)):
            expected = np.sort(dense[row])[::-1][:5]
            np.testing.assert_allclose(top_scores[row], expected, rtol=1e-5, atol=1e-6)
            for doc, score in zip(top_docs[row], top_scores[row]):
                self.assertAlmostEqual(dense[row, doc], score, places=5)

    def test_sharded_search_equals_unsharded_including_ties(self):
        rng = random.Random(5)
        words = ["alpha", "beta", "gamma", "delta", "omega"]
        # Many exact duplicates create score ties at the top-k boundary.
        docs = [" ".join(rng.sample(words, 2)) for _ in range(500)]
        queries = [" ".join(rng.sample(words, 2)) for _ in range(60)]
        q, d, df = self._vectors(docs, queries, "word")
        full_docs, full_scores = topk_search(q, build_inverted_index(d, df, 10**9), k=7)
        for shard in (1, 13, 64, 499, 1000):
            docs_s, scores_s = topk_search_sharded(q, prune_terms(d, df, 10**9), k=7, shard_docs=shard)
            np.testing.assert_array_equal(docs_s, full_docs)
            np.testing.assert_array_equal(scores_s, full_scores)
        # Ties resolve to the lowest doc index.
        for row in range(len(queries)):
            ordered = list(zip(-full_scores[row], full_docs[row]))
            self.assertEqual(ordered, sorted(ordered))

    def test_df_pruning_drops_frequent_terms(self):
        q, d, df = self._vectors(["common rare", "common other"], ["common"], "word")
        index = build_inverted_index(d, df, max_df=1)
        top_docs, _ = topk_search(q, index, k=2)
        self.assertTrue((top_docs == -1).all())

    def test_union_removes_duplicate_candidates(self):
        channel_a = (np.array([[3, 1], [2, -1]], dtype=np.int32), np.ones((2, 2), np.float32))
        channel_b = (np.array([[1, 4], [2, 0]], dtype=np.int32), np.ones((2, 2), np.float32))
        q_rows, d_rows, ranks = union_candidates({"a": channel_a, "b": channel_b}, n_docs=10)
        pairs = list(zip(q_rows.tolist(), d_rows.tolist()))
        self.assertEqual(pairs, [(0, 1), (0, 3), (0, 4), (1, 0), (1, 2)])
        self.assertEqual(len(pairs), len(set(pairs)))
        np.testing.assert_array_equal(ranks["a"], np.array([2, 1, np.nan, np.nan, 1], dtype=np.float32))
        np.testing.assert_array_equal(ranks["b"], np.array([1, np.nan, 2, 2, 1], dtype=np.float32))

    def test_pair_cosine_and_overlap(self):
        q, d, _ = self._vectors(["abc def", "xyz"], ["abc def", "abc"], "word")
        rows_q = np.array([0, 1, 0])
        rows_d = np.array([0, 0, 1])
        dense = (q @ d.T).toarray()
        np.testing.assert_allclose(pair_cosine(q, d, rows_q, rows_d), dense[rows_q, rows_d], rtol=1e-5)
        np.testing.assert_array_equal(pair_overlap(q, d, rows_q, rows_d), [2, 1, 0])

    def test_char3_handles_concatenated_names(self):
        self.assertEqual(set(analyze_char3("ab c")), {"abc"})
        self.assertEqual(analyze_char3("ab"), ["ab"])
        self.assertEqual(analyze_char3(""), [])


class MetricTests(unittest.TestCase):
    def test_singleton_scoring(self):
        n_true = np.array([0, 0])
        metrics = evaluate_entity_level(n_true, np.array([1]), np.array([False]))
        self.assertEqual(metrics["macro_f0_5"], 0.5)
        self.assertEqual(metrics["singleton_accuracy"], 0.5)

    def test_readme_example(self):
        metrics = evaluate_predictions(
            {"S1-1": ["S2-00047", "S3-00812"]}, {"S1-1": ["S2-00047", "S2-00193", "S3-00812"]}
        )
        self.assertAlmostEqual(metrics["macro_f0_5"], 5 / 7)

    def test_matches_reference_implementation(self):
        rng = random.Random(11)
        for _ in range(50):
            truth, prediction = {}, {}
            for i in range(rng.randint(1, 30)):
                s1 = f"S1-{i}"
                pool = [f"S2-{j}" for j in range(6)] + [f"S3-{j}" for j in range(6)]
                truth[s1] = rng.sample(pool, rng.randint(0, 4))
                if rng.random() < 0.8:
                    prediction[s1] = rng.sample(pool, rng.randint(0, 4))
            ours = evaluate_predictions(truth, prediction)
            ref = reference_score_predictions(truth, prediction)
            self.assertAlmostEqual(ours["macro_f0_5"], ref["macro_f_beta"], places=12)
            self.assertAlmostEqual(ours["singleton_accuracy"], ref["singleton_accuracy"], places=12)
            self.assertAlmostEqual(ours["pair_precision"], ref["pair_precision"], places=12)
            self.assertAlmostEqual(ours["pair_recall"], ref["pair_recall"], places=12)
            self.assertAlmostEqual(ours["non_singleton_f0_5"], ref["non_singleton_f_beta"], places=12)

    def test_threshold_sweep_monotone_prediction_count(self):
        sweep = threshold_sweep(
            np.array([1, 0]), np.array([0, 0, 1]), np.array([True, False, False]),
            np.array([0.9, 0.4, 0.6]), [0.3, 0.5, 0.7],
        )
        self.assertEqual(sweep["predicted_pairs"].tolist(), [3, 2, 1])
        self.assertAlmostEqual(sweep.loc[sweep["threshold"] == 0.7, "macro_f0_5"].item(), 1.0)


class SubmissionTests(unittest.TestCase):
    def test_matches_subset_of_candidates_and_singletons_empty(self):
        s1 = np.array(["S1-a", "S1-a", "S1-b", "S1-c"], dtype=object)
        targets = np.array(["S2-1", "S3-2", "S2-3", "S3-4"], dtype=object)
        scores = np.array([0.9, 0.2, 0.1, 0.7], dtype=np.float32)
        matches = select_matches(s1, targets, scores, 0.5)
        self.assertEqual(matches, {"S1-a": ["S2-1"], "S1-c": ["S3-4"]})
        candidates = {}
        for a, b in zip(s1, targets):
            candidates.setdefault(a, []).append(b)
        for key, ids in matches.items():
            self.assertTrue(set(ids) <= set(candidates[key]))
        per_source = select_matches(s1, targets, scores, {"S2": 0.95, "S3": 0.5})
        self.assertEqual(per_source, {"S1-c": ["S3-4"]})

    def test_tsv_format_and_row_completeness(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matching_results.tsv"
            rows = write_id_list_tsv(
                path, ["S1-a", "S1-b", "S1-c"], {"S1-a": ["S2-1", "S3-2", "S2-1"], "S1-c": []}, "matched_entity_ids"
            )
            self.assertEqual(rows, 3)
            content = path.read_bytes().decode("utf-8")
            self.assertNotIn("\r", content)
            self.assertEqual(
                content,
                "source1_entity_id\tmatched_entity_ids\nS1-a\tS2-1,S3-2\nS1-b\t\nS1-c\t\n",
            )
            frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
            self.assertEqual(frame["source1_entity_id"].is_unique, True)

    def test_duplicate_s1_rows_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_id_list_tsv(Path(tmp) / "x.tsv", ["S1-a", "S1-a"], {}, "matched_entity_ids")


if __name__ == "__main__":
    unittest.main()
