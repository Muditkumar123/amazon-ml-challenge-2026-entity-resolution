"""Invariants behind the split-independent all-S1 pair cache and the v2 manifest roles."""

from __future__ import annotations

import random
import unittest

import numpy as np
import pandas as pd

from src.config import BlockingConfig
from src.pairs import iter_unit_pairs
from src.split import ROLE_FINAL_GATE, ROLE_FIT, fit_sample_ids, role_ids

WORDS = ["acme", "star", "bakery", "motors", "delhi", "main", "street", "road", "plaza", "india", "sharma",
         "trading", "co", "llc", "park", "sector", "12", "45", "7b", "nagar", "house", "blue", "green"]


def _frame(prefix: str, n: int, rng: random.Random) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": [f"{prefix}-{i}" for i in range(n)],
            "name_norm": [" ".join(rng.choices(WORDS, k=rng.randint(1, 3))) for _ in range(n)],
            "addr_norm": [" ".join(rng.choices(WORDS, k=rng.randint(0, 4))) for _ in range(n)],
        }
    )


def _pairs(queries: pd.DataFrame, corpus: pd.DataFrame, config: BlockingConfig) -> pd.DataFrame:
    frames = [p for p, _ in iter_unit_pairs(queries, corpus, 2, config, n_jobs=1)]
    frame = pd.concat(frames, ignore_index=True)
    return frame.sort_values(["source1_entity_id", "target_id"]).reset_index(drop=True)


class SubsetInvarianceTests(unittest.TestCase):
    def test_subset_rows_equal_full_query_set_rows(self):
        rng = random.Random(7)
        queries = _frame("S1", 120, rng)
        corpus = _frame("S2", 400, rng)
        config = BlockingConfig()
        config.query_block = 37  # several feature blocks; must not change any value
        full = _pairs(queries, corpus, config)
        subset = queries.sample(n=45, random_state=3).reset_index(drop=True)
        part = _pairs(subset, corpus, config)
        expected = full[full["source1_entity_id"].isin(set(subset["entity_id"]))].reset_index(drop=True)
        self.assertEqual(list(part.columns), list(expected.columns))
        self.assertEqual(len(part), len(expected))
        for column in part.columns:
            a, b = part[column].to_numpy(), expected[column].to_numpy()
            if a.dtype.kind == "f":
                np.testing.assert_array_equal(a, b, err_msg=column)
            else:
                self.assertTrue((a == b).all(), column)


class ManifestRoleTests(unittest.TestCase):
    def setUp(self):
        self.manifest = pd.DataFrame(
            {
                "source1_entity_id": [f"S1-{i}" for i in range(8)],
                "role": [ROLE_FIT] * 5 + ["LEGACY_DEV_V1", "AUDIT_V2", ROLE_FINAL_GATE],
                "fit_rank": [3, 0, 4, 1, 2, -1, -1, -1],
            }
        )

    def test_final_gate_sealed(self):
        with self.assertRaises(PermissionError):
            role_ids(self.manifest, ROLE_FINAL_GATE)
        self.assertEqual(role_ids(self.manifest, ROLE_FINAL_GATE, allow_final_gate=True), {"S1-7"})

    def test_fit_samples_nested(self):
        small = fit_sample_ids(self.manifest, 2)
        large = fit_sample_ids(self.manifest, 4)
        self.assertEqual(small, {"S1-1", "S1-3"})
        self.assertTrue(small < large)
        self.assertEqual(fit_sample_ids(self.manifest, None), {f"S1-{i}" for i in range(5)})


if __name__ == "__main__":
    unittest.main()
