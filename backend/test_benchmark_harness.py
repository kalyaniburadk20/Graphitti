import unittest
from unittest.mock import patch

from app.retrieval.retrieval_models import RetrievalResult
from app.retrieval.rrf_fusion import RRFFusion
from run_benchmark import (
    evaluate_bm25_dense_query,
    evaluate_hybrid_query,
    extract_entity,
    reciprocal_rank_fusion,
)


def retrieval_result(chunk_id, strategy):
    return RetrievalResult(
        chunk_id=chunk_id,
        text=f"Evidence {chunk_id}",
        score=1.0,
        source_url="https://example.com",
        section_heading="Section",
        strategy=strategy,
    )


class FakeRoutingService:
    def __init__(self, candidates):
        self.candidates = candidates

    def _extract_entity_candidates(self, query):
        return self.candidates


class BenchmarkHarnessTests(unittest.TestCase):
    def test_benchmark_uses_same_mention_order_as_live_routing(self):
        service = FakeRoutingService(["Pydantic", "FastAPI"])
        self.assertEqual(
            extract_entity("How are Pydantic and FastAPI connected?", service),
            "Pydantic",
        )

    @patch("run_benchmark.retrieve", return_value=([], 0.0))
    def test_bm25_dense_ablation_uses_only_lexical_and_dense_retrievers(self, mock_retrieve):
        service = FakeRoutingService(["FastAPI", "Starlette"])
        item = {
            "id": "q-test",
            "query": "What does FastAPI depend on?",
            "intent": "RELATIONAL",
            "relevant_chunk_ids": [],
        }

        result = evaluate_bm25_dense_query(service, item)

        self.assertEqual(result["strategy"], "bm25_dense_rrf")
        self.assertEqual(result["retrievers"], ["bm25", "dense"])
        self.assertEqual(mock_retrieve.call_count, 2)
        self.assertEqual(
            [call.kwargs["strategy"] for call in mock_retrieve.call_args_list],
            ["bm25", "dense"],
        )
        self.assertEqual(
            [call.kwargs["entity_name"] for call in mock_retrieve.call_args_list],
            ["FastAPI", "FastAPI"],
        )

    @patch("run_benchmark.retrieve", return_value=([], 0.0))
    def test_hybrid_benchmark_passes_service_to_entity_extraction(self, mock_retrieve):
        service = FakeRoutingService(["FastAPI", "Starlette"])
        item = {
            "id": "q-test",
            "query": "What does FastAPI depend on?",
            "intent": "RELATIONAL",
            "relevant_chunk_ids": [],
        }

        result = evaluate_hybrid_query(service, item)

        self.assertEqual(result["strategy"], "hybrid_rrf")
        self.assertEqual(mock_retrieve.call_count, 3)
        self.assertEqual(
            [call.kwargs["entity_name"] for call in mock_retrieve.call_args_list],
            ["FastAPI", "FastAPI", "FastAPI"],
        )

    def test_benchmark_fusion_delegates_to_shared_rrf_implementation(self):
        ranked_lists = [
            [
                retrieval_result("bm25-only", "bm25"),
                retrieval_result("shared", "bm25"),
            ],
            [
                retrieval_result("shared", "dense"),
                retrieval_result("dense-only", "dense"),
            ],
        ]
        actual = reciprocal_rank_fusion(ranked_lists, top_k=3, rrf_k=60)
        expected = RRFFusion(k=60).fuse(ranked_lists, top_k=3)

        self.assertEqual(
            [item.chunk_id for item in actual],
            [item.chunk_id for item in expected],
        )
        self.assertEqual(
            [item.score for item in actual],
            [item.score for item in expected],
        )
        self.assertEqual(actual[0].chunk_id, "shared")
        self.assertEqual(actual[0].strategy, "hybrid_rrf")


if __name__ == "__main__":
    unittest.main()
