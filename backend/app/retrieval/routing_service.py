from app.routing.entity_candidates import extract_known_entity_candidates
from app.routing.query_router import QueryRouter

from .rrf_fusion import RRFFusion


class RoutingService:

    def __init__(self):
        # Import concrete backends lazily so rank-fusion logic can be
        # tested without loading the embedding model / FAISS index.
        from .bm25_retriever import BM25Retriever
        from .dense_retriever import DenseRetriever
        from .graph_retriever import GraphRetriever

        self.router = QueryRouter()

        self.bm25 = BM25Retriever()
        self.dense = DenseRetriever()
        self.graph = GraphRetriever()

        # Build only one instance of each retriever. An unused
        # HybridRetriever here would load a second dense model/index and
        # open another Neo4j driver.
        self.fusion = RRFFusion()

    @staticmethod
    def _extract_entity_candidates(
        query: str,
    ) -> list[str]:
        """Temporary known-entity baseline, ordered by query mention."""
        return extract_known_entity_candidates(query)

    def _retrieve_ranked_lists(
        self,
        query: str,
        strategies: list[str],
        entity_name: str | None,
        top_k: int,
    ) -> list[list]:
        """Run each requested retriever separately for rank fusion."""
        result_lists = []

        if "bm25" in strategies:
            result_lists.append(
                self.bm25.search(
                    query,
                    top_k=top_k,
                )
            )

        if "dense" in strategies:
            result_lists.append(
                self.dense.search(
                    query,
                    top_k=top_k,
                )
            )

        if "graph" in strategies and entity_name:
            result_lists.append(
                self.graph.search(
                    entity_name=entity_name,
                    query=query,
                    top_k=top_k,
                )
            )

        return [
            results
            for results in result_lists
            if results
        ]

    def _combine_ranked_lists(
        self,
        result_lists: list[list],
        top_k: int,
    ) -> list:
        # Preserve a single retriever's native score and strategy. RRF is
        # needed only when evidence comes from multiple ranking systems.
        if not result_lists:
            return []

        if len(result_lists) == 1:
            return result_lists[0][:top_k]

        return self.fusion.fuse(
            result_lists,
            top_k=top_k,
        )

    def search_with_strategies(
        self,
        query: str,
        strategies: list[str],
        entity_name: str | None = None,
        top_k: int = 5,
    ):
        result_lists = self._retrieve_ranked_lists(
            query=query,
            strategies=strategies,
            entity_name=entity_name,
            top_k=top_k,
        )

        return self._combine_ranked_lists(
            result_lists,
            top_k=top_k,
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ):
        decision = self.router.classify(query)

        entity_candidates = self._extract_entity_candidates(
            query
        )

        graph_entity = (
            entity_candidates[0]
            if entity_candidates
            else None
        )

        result_lists = self._retrieve_ranked_lists(
            query=query,
            strategies=decision.retrievers,
            entity_name=graph_entity,
            top_k=top_k,
        )

        results = self._combine_ranked_lists(
            result_lists,
            top_k=top_k,
        )

        return {
            "query": query,
            "routing": decision,
            "entity_candidates": entity_candidates,
            "results": results,
        }
