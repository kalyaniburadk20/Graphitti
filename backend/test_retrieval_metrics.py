import unittest

from app.evaluation.retrieval_metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class RetrievalMetricsTests(unittest.TestCase):
    def setUp(self):
        self.gold = {"A", "B", "C"}

    def test_precision_uses_k_when_fewer_results_are_returned(self):
        self.assertAlmostEqual(
            precision_at_k(["A", "B"], self.gold, 5),
            0.4,
        )

    def test_precision_does_not_count_duplicate_chunks_twice(self):
        self.assertAlmostEqual(
            precision_at_k(["A", "A", "B"], self.gold, 5),
            0.4,
        )

    def test_recall_does_not_count_duplicate_chunks_twice(self):
        self.assertAlmostEqual(
            recall_at_k(["A", "A", "B"], self.gold, 5),
            2 / 3,
        )

    def test_recall_counts_only_unique_relevant_chunks_in_top_k(self):
        self.assertAlmostEqual(
            recall_at_k(["X", "A", "A", "B"], self.gold, 2),
            1 / 3,
        )

    def test_hit_at_k_is_binary(self):
        self.assertEqual(hit_at_k(["X", "A"], self.gold, 2), 1.0)
        self.assertEqual(hit_at_k(["X", "Y"], self.gold, 2), 0.0)

    def test_mrr_uses_unique_result_ranks(self):
        self.assertAlmostEqual(
            reciprocal_rank(["X", "A", "A", "B"], self.gold),
            0.5,
        )

    def test_ndcg_does_not_reward_duplicate_chunks(self):
        score_with_duplicate = ndcg_at_k(
            ["A", "A", "B"],
            self.gold,
            3,
        )
        score_without_duplicate = ndcg_at_k(
            ["A", "B"],
            self.gold,
            3,
        )
        self.assertAlmostEqual(score_with_duplicate, score_without_duplicate)

    def test_ndcg_returns_one_for_ideal_ranking(self):
        self.assertAlmostEqual(
            ndcg_at_k(["A", "B", "C"], self.gold, 3),
            1.0,
        )

    def test_non_positive_k_returns_zero(self):
        self.assertEqual(precision_at_k(["A"], self.gold, 0), 0.0)
        self.assertEqual(recall_at_k(["A"], self.gold, 0), 0.0)
        self.assertEqual(hit_at_k(["A"], self.gold, 0), 0.0)
        self.assertEqual(ndcg_at_k(["A"], self.gold, 0), 0.0)

    def test_empty_ground_truth_returns_zero(self):
        self.assertEqual(precision_at_k(["A"], set(), 5), 0.0)
        self.assertEqual(recall_at_k(["A"], set(), 5), 0.0)
        self.assertEqual(hit_at_k(["A"], set(), 5), 0.0)
        self.assertEqual(reciprocal_rank(["A"], set()), 0.0)
        self.assertEqual(ndcg_at_k(["A"], set(), 5), 0.0)


if __name__ == "__main__":
    unittest.main()
