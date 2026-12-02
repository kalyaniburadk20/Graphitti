import unittest

from app.agents.multihop_evidence import build_multi_hop_retrieval_results
from app.retrieval.graph_retriever import GraphRetriever


class FakeRecord:
    def __init__(self, values):
        self.values = values

    def data(self):
        return self.values


class FakeSession:
    def __init__(self, driver):
        self.driver = driver

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def run(self, query, **parameters):
        self.driver.query = query
        self.driver.parameters = parameters
        return [
            FakeRecord(
                {
                    "first_chunk_id": "chunk-fastapi-starlette",
                    "second_chunk_id": "chunk-starlette-pydantic",
                }
            )
        ]


class FakeDriver:
    def session(self):
        return FakeSession(self)


class MultiHopSourceProvenanceTests(unittest.TestCase):
    def test_graph_query_returns_chunk_ids_for_each_claim(self):
        retriever = GraphRetriever.__new__(GraphRetriever)
        retriever.driver = FakeDriver()

        rows = retriever.multi_hop_search(
            source_entity="FastAPI",
            first_predicate="DEPENDS_ON",
            second_predicate="USES",
            target_entity="Pydantic",
        )

        self.assertEqual(
            rows[0]["first_chunk_id"],
            "chunk-fastapi-starlette",
        )
        self.assertEqual(
            rows[0]["second_chunk_id"],
            "chunk-starlette-pydantic",
        )
        self.assertIn(
            "(claim1)-[:EXTRACTED_FROM]->(chunk1:Chunk)",
            retriever.driver.query,
        )
        self.assertIn(
            "chunk1.chunk_id AS first_chunk_id",
            retriever.driver.query,
        )
        self.assertIn(
            "chunk2.chunk_id AS second_chunk_id",
            retriever.driver.query,
        )

    def test_evidence_results_keep_real_chunk_ids(self):
        results = build_multi_hop_retrieval_results(
            [
                {
                    "source": "FastAPI",
                    "middle": "Starlette",
                    "target": "Pydantic",
                    "first_predicate": "DEPENDS_ON",
                    "second_predicate": "USES",
                    "first_claim_id": "claim-1",
                    "second_claim_id": "claim-2",
                    "first_chunk_id": "real-chunk-1",
                    "second_chunk_id": "real-chunk-2",
                    "first_evidence": "FastAPI depends on Starlette.",
                    "second_evidence": "Starlette uses Pydantic.",
                    "first_confidence": 0.94,
                    "second_confidence": 0.81,
                    "first_source": "https://example.com/one",
                    "second_source": "https://example.com/two",
                }
            ],
            attempt=1,
            source_entity="FastAPI",
            first_predicate="*",
            second_predicate="*",
        )

        self.assertEqual(
            [result.chunk_id for result in results],
            ["real-chunk-1", "real-chunk-2"],
        )
        self.assertEqual(
            [result.predicate for result in results],
            ["DEPENDS_ON", "USES"],
        )
        self.assertEqual(results[0].score, 0.81)
        self.assertEqual(results[1].score, 0.81)
        self.assertEqual(results[0].path_id, results[1].path_id)
        self.assertEqual(results[0].path_order, 0)
        self.assertEqual(results[1].path_order, 0)
        self.assertEqual(results[0].hop_index, 1)
        self.assertEqual(results[1].hop_index, 2)

    def test_legacy_paths_without_chunk_links_get_stable_fallback_ids(self):
        results = build_multi_hop_retrieval_results(
            [
                {
                    "source": "FastAPI",
                    "middle": "Starlette",
                    "target": "Pydantic",
                    "first_predicate": "DEPENDS_ON",
                    "second_predicate": "USES",
                    "first_confidence": 0.9,
                    "second_confidence": 0.8,
                }
            ],
            attempt=2,
            source_entity="FastAPI",
            first_predicate="DEPENDS_ON",
            second_predicate="USES",
        )

        self.assertEqual(
            [result.chunk_id for result in results],
            ["multi-hop-2-0-hop-1", "multi-hop-2-0-hop-2"],
        )


if __name__ == "__main__":
    unittest.main()
