import unittest

from app.retrieval.graph_retriever import GraphRetriever


class GraphRetrieverChunkDeduplicationTests(unittest.TestCase):
    @staticmethod
    def make_retriever(claims):
        # Bypass Neo4j initialization. These tests exercise only in-memory
        # ranking and result construction.
        retriever = GraphRetriever.__new__(GraphRetriever)
        retriever.find_entity = lambda name: [
            {"entity_id": "fastapi-id", "name": name}
        ]
        retriever.get_claims_for_entity = lambda entity_id: claims
        retriever._score_claim = (
            lambda **kwargs: kwargs["claim"]["test_score"]
        )
        return retriever

    @staticmethod
    def make_claim(
        claim_id,
        chunk_id,
        score,
        confidence=0.8,
    ):
        return {
            "claim_id": claim_id,
            "chunk_id": chunk_id,
            "test_score": score,
            "confidence": confidence,
            "subject": "FastAPI",
            "predicate": "USES",
            "object": "Pydantic",
            "evidence": f"Evidence for {claim_id or chunk_id}",
            "source_url": "https://example.com/docs",
            "section_heading": "Dependencies",
        }

    def test_returns_only_highest_scoring_claim_per_chunk(self):
        claims = [
            self.make_claim("claim-a-low", "chunk-a", 0.70),
            self.make_claim("claim-a-high", "chunk-a", 0.95),
            self.make_claim("claim-b", "chunk-b", 0.80),
        ]
        retriever = self.make_retriever(claims)

        results = retriever.search(
            entity_name="FastAPI",
            query="What does FastAPI use for validation?",
            top_k=5,
        )

        self.assertEqual(
            [result.chunk_id for result in results],
            ["chunk-a", "chunk-b"],
        )
        self.assertEqual(
            [result.claim_id for result in results],
            ["claim-a-high", "claim-b"],
        )

    def test_deduplicates_same_chunk_even_without_claim_ids(self):
        claims = [
            self.make_claim(None, "chunk-a", 0.90),
            self.make_claim(None, "chunk-a", 0.60),
        ]
        retriever = self.make_retriever(claims)

        results = retriever.search(
            entity_name="FastAPI",
            query="What does FastAPI use?",
            top_k=5,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "chunk-a")
        self.assertEqual(results[0].score, 0.90)


if __name__ == "__main__":
    unittest.main()
