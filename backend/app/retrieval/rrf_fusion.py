from collections import defaultdict

from .retrieval_models import RetrievalResult


class RRFFusion:

    def __init__(
        self,
        k: int = 60,
    ):
        self.k = k

    @staticmethod
    def _representation_priority(
        result: RetrievalResult,
        original_rank: int,
    ) -> tuple[int, int, int, int]:
        """Prefer a graph-backed representation when it carries a claim."""
        source_strategies = set(
            getattr(result, "source_strategies", ()) or ()
        )
        source_strategies.add(result.strategy)

        has_graph_claim = (
            "graph" in source_strategies
            and bool(result.claim_id)
            and bool(result.subject)
            and bool(result.predicate)
            and bool(result.object)
        )

        metadata_count = sum(
            value is not None
            for value in (
                result.claim_id,
                result.subject,
                result.predicate,
                result.object,
            )
        )

        return (
            int(has_graph_claim),
            int("graph" in source_strategies),
            metadata_count,
            -original_rank,
        )

    def fuse(
        self,
        result_lists: list[list[RetrievalResult]],
        top_k: int = 10,
    ) -> list[RetrievalResult]:

        if top_k <= 0:
            return []

        active_result_lists = [
            results
            for results in result_lists
            if results
        ]
        if not active_result_lists:
            return []

        # Maximum possible score is attained when a chunk is ranked
        # first by every non-empty retriever list.
        ideal_rrf_score = len(active_result_lists) / (self.k + 1)

        scores = defaultdict(float)
        candidates_by_chunk = defaultdict(list)
        first_seen_order = {}

        for results in active_result_lists:
            # A retriever should contribute at most once per chunk. Compact
            # the ranks after removing duplicates within that result list.
            seen_chunks = set()
            rank = 0

            for result in results:
                chunk_id = result.chunk_id

                if chunk_id in seen_chunks:
                    continue

                seen_chunks.add(chunk_id)
                rank += 1

                scores[chunk_id] += 1.0 / (self.k + rank)

                if chunk_id not in first_seen_order:
                    first_seen_order[chunk_id] = len(first_seen_order)

                candidates_by_chunk[chunk_id].append(result)

        ranked_chunk_ids = sorted(
            scores,
            key=lambda chunk_id: (
                -scores[chunk_id],
                first_seen_order[chunk_id],
            ),
        )

        fused_results = []

        for chunk_id in ranked_chunk_ids[:top_k]:
            candidates = candidates_by_chunk[chunk_id]

            # Keep structured graph claim fields when the same chunk was
            # also found by BM25/dense. Otherwise use the first-ranked
            # representation to retain its text and source provenance.
            original = max(
                enumerate(candidates),
                key=lambda item: self._representation_priority(
                    item[1],
                    item[0],
                ),
            )[1]

            source_strategies = []
            for candidate in candidates:
                candidate_strategies = (
                    getattr(candidate, "source_strategies", ()) or ()
                )
                if not candidate_strategies:
                    candidate_strategies = (candidate.strategy,)

                for strategy in candidate_strategies:
                    if strategy not in source_strategies:
                        source_strategies.append(strategy)

            fused_results.append(
                RetrievalResult(
                    chunk_id=original.chunk_id,
                    text=original.text,
                    score=scores[chunk_id],
                    source_url=original.source_url,
                    section_heading=original.section_heading,
                    strategy="hybrid_rrf",
                    claim_id=original.claim_id,
                    subject=original.subject,
                    predicate=original.predicate,
                    object=original.object,
                    confidence=original.confidence,
                    source_strategies=tuple(source_strategies),
                    # A normalized rank-agreement heuristic in [0, 1].
                    # This is intentionally distinct from probability.
                    rrf_support_score=min(
                        scores[chunk_id] / ideal_rrf_score,
                        1.0,
                    ),
                )
            )

        return fused_results
