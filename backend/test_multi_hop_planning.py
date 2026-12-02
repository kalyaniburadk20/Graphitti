import unittest

from app.agents.answer_synthesizer import AnswerSynthesizer
from app.retrieval.graph_retriever import GraphRetriever
from app.retrieval.retrieval_models import RetrievalResult
from app.routing.query_planner import QueryPlanner
from app.routing.query_router import QueryRouter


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
        return [FakeRecord({"source": "FastAPI", "middle": "Starlette", "target": "Pydantic"})]


class FakeDriver:
    def session(self):
        return FakeSession(self)


class MultiHopPlanningTests(unittest.TestCase):
    def setUp(self):
        self.router = QueryRouter()
        self.planner = QueryPlanner()

    def test_generic_connected_entities_create_two_hop_wildcard_plan(self):
        query = "How are FastAPI and Pydantic connected?"
        decision = self.router.classify(query)

        self.assertEqual(decision.intent, "MULTI_HOP")

        plan = self.planner.plan(
            query=query,
            intent=decision.intent,
            entities=["FastAPI", "Pydantic"],
        )

        self.assertEqual(plan.intent, "MULTI_HOP")
        self.assertEqual(len(plan.steps), 2)
        self.assertEqual(plan.steps[0].operation, "TRAVERSE")
        self.assertEqual(plan.steps[0].entity, "FastAPI")
        self.assertEqual(plan.steps[0].predicate, "*")
        self.assertEqual(plan.steps[1].operation, "FILTER_PATH")
        self.assertEqual(plan.steps[1].predicate, "*")
        self.assertEqual(plan.steps[1].target, "Pydantic")

    def test_explicit_dependency_uses_path_keeps_typed_predicates(self):
        plan = self.planner.plan(
            query="What does FastAPI depend on that also uses Pydantic?",
            intent="MULTI_HOP",
            entities=["FastAPI", "Pydantic"],
        )

        self.assertEqual(plan.steps[0].predicate, "DEPENDS_ON")
        self.assertEqual(plan.steps[1].predicate, "USES")
        self.assertEqual(plan.steps[1].target, "Pydantic")

    def test_graph_retriever_accepts_wildcard_predicates(self):
        retriever = GraphRetriever.__new__(GraphRetriever)
        retriever.driver = FakeDriver()

        results = retriever.multi_hop_search(
            source_entity="FastAPI",
            first_predicate="*",
            second_predicate="*",
            target_entity="Pydantic",
        )

        self.assertEqual(len(results), 1)
        self.assertIn("$first_predicate = '*'", retriever.driver.query)
        self.assertIn("$second_predicate = '*'", retriever.driver.query)
        self.assertEqual(retriever.driver.parameters["first_predicate"], "*")
        self.assertEqual(retriever.driver.parameters["second_predicate"], "*")

    def test_synthesizer_limits_answer_to_paths_with_matching_citations(self):
        def hop(
            chunk_id,
            path_id,
            path_order,
            hop_index,
            subject,
            predicate,
            object_text,
            score,
        ):
            return RetrievalResult(
                chunk_id=chunk_id,
                text=f"{subject} {predicate} {object_text}",
                score=score,
                source_url=f"https://example.com/{chunk_id}",
                section_heading="Graph evidence",
                strategy="graph_multi_hop",
                claim_id=f"claim-{chunk_id}",
                subject=subject,
                predicate=predicate,
                object=object_text,
                confidence=score,
                path_id=path_id,
                path_order=path_order,
                hop_index=hop_index,
            )

        # Input order is deliberately mixed. The low-confidence path is
        # first, but only the two strongest paths should appear in answer
        # text and returned citations.
        results = [
            hop("low-hop-1", "path-low", 0, 1, "FastAPI", "DEPENDS_ON", "LowLib", 0.70),
            hop("mid-hop-2", "path-mid", 1, 2, "SQLAlchemy", "USES", "Pydantic", 0.82),
            hop("high-hop-2", "path-high", 2, 2, "Starlette", "USES", "Pydantic", 0.95),
            hop("low-hop-2", "path-low", 0, 2, "LowLib", "USES", "Pydantic", 0.70),
            hop("mid-hop-1", "path-mid", 1, 1, "FastAPI", "DEPENDS_ON", "SQLAlchemy", 0.82),
            hop("high-hop-1", "path-high", 2, 1, "FastAPI", "DEPENDS_ON", "Starlette", 0.95),
        ]

        answer = AnswerSynthesizer().synthesize(
            query="How are FastAPI and Pydantic connected?",
            results=results,
        )

        self.assertEqual(
            answer.answer,
            (
                "FastAPI depends on Starlette. Starlette uses Pydantic. "
                "FastAPI depends on SQLAlchemy. SQLAlchemy uses Pydantic."
            ),
        )
        self.assertEqual(
            [citation.chunk_id for citation in answer.citations],
            ["high-hop-1", "high-hop-2", "mid-hop-1", "mid-hop-2"],
        )
        self.assertEqual(len(answer.supporting_claims), 4)
        self.assertNotIn("LowLib", answer.answer)
        self.assertNotIn("low-hop-1", [citation.chunk_id for citation in answer.citations])

    def test_synthesizer_formats_generic_graph_path_from_actual_predicates(self):
        results = [
            RetrievalResult(
                # Deliberately sorts after the second hop by chunk ID.
                chunk_id="z-real-source-chunk",
                text="FastAPI depends on Starlette.",
                score=0.82,
                source_url="https://example.com/a",
                section_heading="Dependencies",
                strategy="graph_multi_hop",
                claim_id="claim-1",
                subject="FastAPI",
                predicate="DEPENDS_ON",
                object="Starlette",
                confidence=0.95,
                path_id="multi-hop-1-0",
                path_order=0,
                hop_index=1,
            ),
            RetrievalResult(
                # Deliberately sorts before the first hop by chunk ID.
                chunk_id="a-real-target-chunk",
                text="Starlette uses Pydantic.",
                score=0.82,
                source_url="https://example.com/b",
                section_heading="Libraries",
                strategy="graph_multi_hop",
                claim_id="claim-2",
                subject="Starlette",
                predicate="USES",
                object="Pydantic",
                confidence=0.82,
                path_id="multi-hop-1-0",
                path_order=0,
                hop_index=2,
            ),
        ]

        result = AnswerSynthesizer().synthesize(
            query="How are FastAPI and Pydantic connected?",
            results=results,
        )

        self.assertEqual(
            result.answer,
            "FastAPI depends on Starlette. Starlette uses Pydantic.",
        )
        self.assertEqual(len(result.citations), 2)
        self.assertEqual(len(result.supporting_claims), 2)


if __name__ == "__main__":
    unittest.main()
