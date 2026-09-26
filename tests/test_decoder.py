"""Expected-F0.5 decoder matches brute-force enumeration over all outcome vectors."""

import itertools
import unittest

import numpy as np

from src.decoder import _best_k, expected_f_decode


def brute(p, k, b2=0.25):
    e = 0.0
    for bits in itertools.product([0, 1], repeat=len(p)):
        pr = np.prod([p[i] if bits[i] else 1 - p[i] for i in range(len(p))])
        nt, tp = sum(bits), sum(bits[:k])
        f = (1.0 if nt == 0 else 0.0) if k == 0 else (0.0 if tp == 0 else 1.25 * tp / (b2 * nt + k))
        e += pr * f
    return e


class DecoderTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(100):
            p = np.sort(rng.random(rng.integers(1, 7)))[::-1]
            expected = [brute(p, k) for k in range(len(p) + 1)]
            k, e, e0 = _best_k(p, 20, 0.25)
            self.assertEqual(k, int(np.argmax(expected)))
            self.assertAlmostEqual(e, max(expected), places=9)
            self.assertAlmostEqual(e0, expected[0], places=12)

    def test_keep_mask_and_singleton(self):
        keep, k = expected_f_decode(np.array([0, 0, 1]), np.array([0.99, 0.98, 0.01]), 2)
        self.assertEqual(list(k), [2, 0])
        self.assertEqual(list(keep), [True, True, False])


if __name__ == "__main__":
    unittest.main()
