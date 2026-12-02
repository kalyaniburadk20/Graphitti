import unittest
from unittest.mock import patch

from app.agents.answer_synthesizer import AnswerSynthesizer
from app.agents.evidence_checker import EvidenceChecker
from app.agents.faithfulness_checker import FaithfulnessChecker
from app.agents.orchestrator import GraphittiOrchestrator
from app.retrieval.retrieval_models import RetrievalResult
from app.retrieval.routing_service import RoutingService
from app.routing.query_planner import QueryPlanner
from app.routing.query_router import QueryRouter


class FakeGraph:
    def __init__(self):
        self.multi_hop_calls = []
        self.multi_hop_results = []

    def multi_hop_search(self, **kwargs):
        self.multi_hop_calls.append(kwargs)
        return self.multi_hop_results

    def close(self):
        pass


class FakeRetrievalService:
    def __init__(self, results=None, multi_hop_results=None):
        self.router = QueryRouter()
        self.graph = FakeGraph()
        self.graph.multi_hop_results = multi_hop_results or []
        self.results = results or []
        self.search_calls = []
        self._extract_entity_candidates = RoutingService._extract_entity_candidates

    def search_with_strategies(self, query, strategies, entity_name=None, top_k=5):
        self.search_calls.append({
            "query": query,
            "strategies": strategies,
            "entity_name": entity_name,
            "top_k": top_k,
        })
        return self.results[:top_k]


def make_orchestrator(retrieval):
    orchestrator = GraphittiOrchestrator.__new__(GraphittiOrchestrator)
    orchestrator.retrieval = retrieval
    orchestrator.planner = QueryPlanner()
    orchestrator.checker = EvidenceChecker()
    orchestrator.synthesizer = AnswerSynthesizer()
    orchestrator.faithfulness = FaithfulnessChecker()
    return orchestrator


def graph_result():
    return RetrievalResult(
        chunk_id="fastapi-dependencies",
        text="FastAPI depends on Pydantic.",
        score=0.91,
        source_url="https://example.com/fastapi",
        section_heading="Dependencies",
        strategy="graph",
        claim_id="claim-fastapi-pydantic",
        subject="FastAPI",
        predicate="DEPENDS_ON",
        object="Pydantic",
        confidence=0.93,
    )


class OrchestratorEndToEndIntegrationTests(unittest.TestCase):
    @patch("app.agents.orchestrator.log_trace")
    def test_lexical_query_completes_with_bm25_evidence(self, _log_trace):
        retrieval = FakeRetrievalService(results=[
            RetrievalResult(
                chunk_id="orjson-page",
                text="The documentation mentions ORJSONResponse.",
                score=3.4,
                source_url="https://example.com/responses",
                section_heading="Custom Response",
                strategy="bm25",
            )
        ])
        state = make_orchestrator(retrieval).run(
            "Which page mentions ORJSONResponse?"
        )
        self.assertEqual(state.status, "COMPLETED")
        self.assertEqual(state.intent, "LEXICAL")
        self.assertIn("ORJSONResponse", state.answer)
        self.assertEqual(len(state.evidence), 1)
        self.assertEqual(state.evidence[0].chunk_id, "orjson-page")
        self.assertEqual(retrieval.search_calls[0]["strategies"], ["bm25"])

    @patch("app.agents.orchestrator.log_trace")
    def test_relational_query_completes_after_claim_verification(self, _log_trace):
        retrieval = FakeRetrievalService(results=[graph_result()])
        state = make_orchestrator(retrieval).run(
            "What does FastAPI depend on?"
        )
        self.assertEqual(state.status, "COMPLETED")
        self.assertEqual(state.intent, "RELATIONAL")
        self.assertEqual(state.answer, "FastAPI depends on Pydantic.")
        self.assertEqual(len(state.evidence), 1)
        self.assertEqual(state.evidence[0].claim_id, "claim-fastapi-pydantic")
        self.assertTrue(any(event.status == "COMPLETED" for event in state.trace))

    @patch("app.agents.orchestrator.log_trace")
    def test_multi_hop_query_retrieves_synthesizes_and_verifies_complete_path(self, _log_trace):
        retrieval = FakeRetrievalService(multi_hop_results=[
            {
                "source": "FastAPI",
                "middle": "Starlette",
                "target": "HTTPX",
                "first_predicate": "DEPENDS_ON",
                "second_predicate": "USES",
                "first_claim_id": "claim-fastapi-starlette",
                "second_claim_id": "claim-starlette-httpx",
                "first_chunk_id": "chunk-fastapi-starlette",
                "second_chunk_id": "chunk-starlette-httpx",
                "first_evidence": "FastAPI depends on Starlette.",
                "second_evidence": "Starlette uses HTTPX.",
                "first_confidence": 0.96,
                "second_confidence": 0.89,
                "first_source": "https://example.com/fastapi",
                "second_source": "https://example.com/starlette",
            }
        ])
        state = make_orchestrator(retrieval).run(
            "What does FastAPI depend on that also uses HTTPX?"
        )
        self.assertEqual(state.status, "COMPLETED")
        self.assertEqual(state.intent, "MULTI_HOP")
        self.assertEqual(
            state.answer,
            "FastAPI depends on Starlette. Starlette uses HTTPX.",
        )
        self.assertEqual(
            [citation.chunk_id for citation in state.evidence],
            ["chunk-fastapi-starlette", "chunk-starlette-httpx"],
        )
        self.assertEqual(
            [citation.claim_id for citation in state.evidence],
            ["claim-fastapi-starlette", "claim-starlette-httpx"],
        )
        self.assertEqual(len(retrieval.graph.multi_hop_calls), 1)
        self.assertTrue(any(
            "Faithfulness result: True" in event.message
            for event in state.trace
        ))


if __name__ == "__main__":
    unittest.main()
