import unittest

from app.routing.entity_candidates import extract_known_entity_candidates
from app.routing.query_planner import QueryPlanner


class EntityCandidateOrderTests(unittest.TestCase):
    def test_candidates_follow_order_of_first_mention(self):
        query = "How are Pydantic and FastAPI connected?"

        self.assertEqual(
            extract_known_entity_candidates(query),
            ["Pydantic", "FastAPI"],
        )

    def test_order_is_case_insensitive(self):
        query = "How are pYdAntic and fastapi connected?"

        self.assertEqual(
            extract_known_entity_candidates(query),
            ["Pydantic", "FastAPI"],
        )

    def test_candidate_is_returned_once(self):
        query = "FastAPI uses Pydantic; FastAPI also depends on Starlette."

        self.assertEqual(
            extract_known_entity_candidates(query),
            ["FastAPI", "Pydantic", "Starlette"],
        )

    def test_multiword_entity_respects_mention_order(self):
        query = "How are JSON Schema and OAuth2 connected?"

        self.assertEqual(
            extract_known_entity_candidates(query),
            ["JSON Schema", "OAuth2"],
        )

    def test_benchmark_entities_orjsonresponse_and_uvicorn_are_detected(self):
        self.assertEqual(
            extract_known_entity_candidates(
                "Which library provides ORJSONResponse?"
            ),
            ["ORJSONResponse"],
        )
        self.assertEqual(
            extract_known_entity_candidates(
                "What server is used to serve FastAPI applications with Uvicorn?"
            ),
            ["FastAPI", "Uvicorn"],
        )

    def test_does_not_match_inside_a_longer_identifier(self):
        self.assertEqual(
            extract_known_entity_candidates("NotFastAPIish is a sample token."),
            [],
        )

    def test_multi_hop_planner_uses_first_mentioned_source(self):
        query = "How are Pydantic and FastAPI connected?"
        entities = extract_known_entity_candidates(query)
        plan = QueryPlanner().plan(
            query=query,
            intent="MULTI_HOP",
            entities=entities,
        )

        self.assertEqual(plan.steps[0].entity, "Pydantic")
        self.assertEqual(plan.steps[1].target, "FastAPI")


if __name__ == "__main__":
    unittest.main()
