import unittest
from app.agents.answer_synthesizer import AnswerSynthesizer
from app.retrieval.retrieval_models import RetrievalResult
from app.retrieval.rrf_fusion import RRFFusion
from app.retrieval.routing_service import RoutingService


def result(
    chunk_id,
    *,
    strategy,
    score,
    text=None,
    claim_id=None,
    subject=None,
    predicate=None,
    object_text=None,
    confidence=0.0,
    rrf_support_score=None,
):
    return RetrievalResult(
        chunk_id=chunk_id,
        text=text or f"Evidence from {strategy} for {chunk_id}",
        score=score,
        source_url=f"https://example.com/{strategy}",
        section_heading="Evidence",
        strategy=strategy,
        claim_id=claim_id,
        subject=subject,
        predicate=predicate,
        object=object_text,
        confidence=confidence,
        rrf_support_score=rrf_support_score,
    )


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, top_k=5, **kwargs):
        self.calls.append((query, top_k, kwargs))
        return self.results[:top_k]


class RankFusionTests(unittest.TestCase):
    def test_rrf_combines_ranks_instead_of_comparing_raw_scores(self):
        bm25 = [
            result("bm25-only", strategy="bm25", score=100.0),
            result("shared", strategy="bm25", score=70.0),
        ]
        dense = [
            result("shared", strategy="dense", score=0.72),
            result("dense-only", strategy="dense", score=0.99),
        ]

        fused = RRFFusion(k=60).fuse(
            [bm25, dense],
            top_k=3,
        )

        self.assertEqual(fused[0].chunk_id, "shared")
        self.assertEqual(fused[0].strategy, "hybrid_rrf")
        self.assertAlmostEqual(
            fused[0].score,
            (1 / 62) + (1 / 61),
        )
        self.assertAlmostEqual(
            fused[0].rrf_support_score,
            ((1 / 62) + (1 / 61)) / (2 / 61),
        )

    def test_duplicate_chunk_counts_once_per_retriever_list(self):
        duplicate_list = [
            result("same", strategy="bm25", score=8.0),
            result("same", strategy="bm25", score=7.0),
            result("other", strategy="bm25", score=6.0),
        ]

        fused = RRFFusion(k=60).fuse(
            [duplicate_list],
            top_k=5,
        )

        self.assertEqual(
            [item.chunk_id for item in fused],
            ["same", "other"],
        )
        self.assertAlmostEqual(
            fused[0].score,
            1 / 61,
        )
        self.assertAlmostEqual(
            fused[0].rrf_support_score,
            1.0,
        )

    def test_graph_claim_metadata_survives_fusion(self):
        bm25 = [
            result(
                "chunk-1",
                strategy="bm25",
                score=9.0,
                text="Full BM25 chunk text",
            )
        ]
        graph = [
            result(
                "chunk-1",
                strategy="graph",
                score=0.91,
                text="FastAPI depends on Pydantic.",
                claim_id="claim-1",
                subject="FastAPI",
                predicate="DEPENDS_ON",
                object_text="Pydantic",
                confidence=0.91,
            )
        ]

        fused = RRFFusion().fuse(
            [bm25, graph],
            top_k=3,
        )

        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0].strategy, "hybrid_rrf")
        self.assertEqual(fused[0].source_strategies, ("bm25", "graph"))
        self.assertEqual(fused[0].claim_id, "claim-1")
        self.assertEqual(fused[0].subject, "FastAPI")
        self.assertEqual(fused[0].predicate, "DEPENDS_ON")
        self.assertEqual(fused[0].object, "Pydantic")
        self.assertEqual(fused[0].confidence, 0.91)
        self.assertAlmostEqual(fused[0].rrf_support_score, 1.0)
        self.assertEqual(
            fused[0].text,
            "FastAPI depends on Pydantic.",
        )

    def test_routing_service_fuses_active_retrievers(self):
        service = RoutingService.__new__(RoutingService)
        service.bm25 = FakeRetriever(
            [
                result("bm25-top", strategy="bm25", score=90.0),
                result("shared", strategy="bm25", score=60.0),
            ]
        )
        service.dense = FakeRetriever(
            [
                result("shared", strategy="dense", score=0.78),
                result("dense-top", strategy="dense", score=0.97),
            ]
        )
        service.graph = FakeRetriever(
            [
                result(
                    "shared",
                    strategy="graph",
                    score=0.88,
                    claim_id="claim-shared",
                    subject="FastAPI",
                    predicate="DEPENDS_ON",
                    object_text="Pydantic",
                    confidence=0.88,
                )
            ]
        )
        service.fusion = RRFFusion()

        fused = service.search_with_strategies(
            query="What does FastAPI depend on?",
            strategies=["bm25", "dense", "graph"],
            entity_name="FastAPI",
            top_k=5,
        )

        self.assertEqual(fused[0].chunk_id, "shared")
        self.assertEqual(fused[0].strategy, "hybrid_rrf")
        self.assertIn("graph", fused[0].source_strategies)
        self.assertEqual(fused[0].claim_id, "claim-shared")
        self.assertEqual(
            service.graph.calls[0][0],
            "What does FastAPI depend on?",
        )
        self.assertEqual(
            service.graph.calls[0][2]["entity_name"],
            "FastAPI",
        )

    def test_single_nonempty_retriever_keeps_native_strategy(self):
        service = RoutingService.__new__(RoutingService)
        native = result("only", strategy="bm25", score=4.5)
        service.bm25 = FakeRetriever([native])
        service.dense = FakeRetriever([])
        service.graph = FakeRetriever([])
        service.fusion = RRFFusion()

        output = service.search_with_strategies(
            query="some query",
            strategies=["bm25", "dense"],
            top_k=5,
        )

        self.assertEqual(len(output), 1)
        self.assertEqual(output[0].strategy, "bm25")
        self.assertEqual(output[0].score, 4.5)

    def test_synthesizer_uses_fused_graph_claim_for_relational_answer(self):
        fused = result(
            "claim-chunk",
            strategy="hybrid_rrf",
            score=0.03,
            text="FastAPI depends on Pydantic.",
            claim_id="claim-1",
            subject="FastAPI",
            predicate="DEPENDS_ON",
            object_text="Pydantic",
            confidence=0.92,
            rrf_support_score=0.75,
        )
        fused.source_strategies = ("bm25", "graph")

        answer = AnswerSynthesizer().synthesize(
            query="What does FastAPI depend on?",
            results=[fused],
        )

        self.assertEqual(
            answer.answer,
            "FastAPI depends on Pydantic.",
        )
        self.assertEqual(len(answer.citations), 1)
        self.assertEqual(
            answer.citations[0].claim_id,
            "claim-1",
        )
        self.assertEqual(len(answer.supporting_claims), 1)
        self.assertEqual(answer.confidence, 0.75)


if __name__ == "__main__":
    unittest.main()
