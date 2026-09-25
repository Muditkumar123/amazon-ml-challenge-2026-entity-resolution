import unittest

from validation.metrics import score_entity, score_predictions


class CompetitionMetricTests(unittest.TestCase):
    def test_exact_nonempty_match_scores_one(self):
        score = score_entity(["S2-1", "S3-2"], ["S3-2", "S2-1"])
        self.assertEqual(score.precision, 1.0)
        self.assertEqual(score.recall, 1.0)
        self.assertEqual(score.f_beta, 1.0)

    def test_correct_singleton_scores_one(self):
        self.assertEqual(score_entity([], []).f_beta, 1.0)

    def test_singleton_false_merge_scores_zero(self):
        self.assertEqual(score_entity([], ["S2-1"]).f_beta, 0.0)

    def test_missing_all_true_matches_scores_zero(self):
        self.assertEqual(score_entity(["S2-1"], []).f_beta, 0.0)

    def test_readme_example(self):
        score = score_entity(
            ["S2-00047", "S3-00812"],
            ["S2-00047", "S2-00193", "S3-00812"],
        )
        self.assertAlmostEqual(score.precision, 2 / 3)
        self.assertEqual(score.recall, 1.0)
        self.assertAlmostEqual(score.f_beta, 5 / 7)

    def test_macro_includes_singletons_and_defaults_missing_prediction_to_empty(self):
        metrics = score_predictions(
            {"S1-a": [], "S1-b": ["S2-1"]},
            {"S1-a": []},
        )
        self.assertEqual(metrics["entities"], 2)
        self.assertEqual(metrics["singleton_accuracy"], 1.0)
        self.assertEqual(metrics["macro_f_beta"], 0.5)


if __name__ == "__main__":
    unittest.main()
