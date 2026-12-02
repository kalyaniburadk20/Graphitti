import unittest
from types import SimpleNamespace

from app.agents.evidence_checker import EvidenceChecker


class EvidenceCheckerMultiHopTests(unittest.TestCase):
    def setUp(self):
        self.checker = EvidenceChecker()

    @staticmethod
    def result(score, confidence, chunk_id):
        return SimpleNamespace(
            chunk_id=chunk_id,
            text=f"Evidence for {chunk_id}",
            score=score,
            confidence=confidence,
            strategy="graph_multi_hop",
        )

    def test_uses_weakest_hop_path_confidence(self):
        # Both hops belong to a path with confidence 0.42, but the first
        # hop's individual confidence is 0.95. The path must not pass.
        results = [
            self.result(score=0.42, confidence=0.95, chunk_id="hop-1"),
            self.result(score=0.42, confidence=0.42, chunk_id="hop-2"),
        ]

        outcome = self.checker.evaluate(results)

        self.assertAlmostEqual(outcome.score, 0.42)
        self.assertFalse(outcome.sufficient)

    def test_accepts_path_only_when_weakest_hop_meets_threshold(self):
        results = [
            self.result(score=0.78, confidence=0.94, chunk_id="hop-1"),
            self.result(score=0.78, confidence=0.78, chunk_id="hop-2"),
        ]

        outcome = self.checker.evaluate(results)

        self.assertAlmostEqual(outcome.score, 0.78)
        self.assertTrue(outcome.sufficient)

    def test_hybrid_rrf_requires_normalized_cross_retriever_support(self):
        single_source = SimpleNamespace(
            chunk_id="single-source",
            text="Only one retriever found this chunk.",
            score=1 / 61,
            strategy="hybrid_rrf",
            source_strategies=("bm25",),
            rrf_support_score=0.5,
        )

        outcome = self.checker.evaluate([single_source])

        self.assertAlmostEqual(outcome.score, 0.5)
        self.assertFalse(outcome.sufficient)
        self.assertIn("too weak", outcome.reason)

    def test_hybrid_rrf_accepts_strong_cross_retriever_support(self):
        corroborated = SimpleNamespace(
            chunk_id="shared",
            text="Multiple retrievers ranked this chunk highly.",
            score=(1 / 61) + (1 / 62),
            strategy="hybrid_rrf",
            source_strategies=("bm25", "dense"),
            rrf_support_score=0.9919354838709677,
        )

        outcome = self.checker.evaluate([corroborated])

        self.assertAlmostEqual(outcome.score, 0.9919354838709677)
        self.assertTrue(outcome.sufficient)

    def test_hybrid_rrf_without_support_metadata_fails_closed(self):
        legacy_result = SimpleNamespace(
            chunk_id="legacy",
            text="Legacy fused result without support metadata.",
            score=0.05,
            strategy="hybrid_rrf",
        )

        outcome = self.checker.evaluate([legacy_result])

        self.assertEqual(outcome.score, 0.0)
        self.assertFalse(outcome.sufficient)

    def test_regular_graph_results_still_use_claim_confidence(self):
        result = SimpleNamespace(
            chunk_id="claim-chunk",
            text="Graph evidence",
            score=0.98,
            confidence=0.63,
            strategy="graph",
        )

        outcome = self.checker.evaluate([result])

        self.assertAlmostEqual(outcome.score, 0.63)
        self.assertFalse(outcome.sufficient)


if __name__ == "__main__":
    unittest.main()
