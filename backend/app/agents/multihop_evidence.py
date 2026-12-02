from app.retrieval.retrieval_models import RetrievalResult


def build_multi_hop_retrieval_results(
    raw_results: list[dict],
    *,
    attempt: int,
    source_entity: str,
    first_predicate: str,
    second_predicate: str,
) -> list[RetrievalResult]:
    """Convert graph paths into per-hop evidence with source provenance.

    Real chunk IDs returned by Neo4j are preserved for citations. Synthetic
    IDs are used only as a compatibility fallback when a legacy graph path
    has no linked Claim/Chunk node.
    """
    results = []

    for index, item in enumerate(raw_results):
        first_confidence = float(
            item.get("first_confidence", 0.0) or 0.0
        )
        second_confidence = float(
            item.get("second_confidence", 0.0) or 0.0
        )

        # Conservative path confidence: the weakest hop determines the
        # confidence shared by both evidence records from the path.
        path_confidence = min(
            first_confidence,
            second_confidence,
        )

        source = item.get("source") or source_entity
        middle = item.get("middle")
        target = item.get("target")

        resolved_first_predicate = (
            item.get("first_predicate") or first_predicate
        )
        resolved_second_predicate = (
            item.get("second_predicate") or second_predicate
        )

        first_chunk_id = item.get("first_chunk_id") or (
            f"multi-hop-{attempt}-{index}-hop-1"
        )
        second_chunk_id = item.get("second_chunk_id") or (
            f"multi-hop-{attempt}-{index}-hop-2"
        )

        results.append(
            RetrievalResult(
                chunk_id=str(first_chunk_id),
                text=(
                    item.get("first_evidence")
                    or f"{source} {resolved_first_predicate} {middle}"
                ).strip(),
                score=path_confidence,
                source_url=item.get("first_source") or "",
                section_heading="multi_hop",
                strategy="graph_multi_hop",
                claim_id=item.get("first_claim_id"),
                subject=source,
                predicate=resolved_first_predicate,
                object=middle,
                confidence=first_confidence,
                path_id=f"multi-hop-{attempt}-{index}",
                path_order=index,
                hop_index=1,
            )
        )

        results.append(
            RetrievalResult(
                chunk_id=str(second_chunk_id),
                text=(
                    item.get("second_evidence")
                    or f"{middle} {resolved_second_predicate} {target}"
                ).strip(),
                score=path_confidence,
                source_url=item.get("second_source") or "",
                section_heading="multi_hop",
                strategy="graph_multi_hop",
                claim_id=item.get("second_claim_id"),
                subject=middle,
                predicate=resolved_second_predicate,
                object=target,
                confidence=second_confidence,
                path_id=f"multi-hop-{attempt}-{index}",
                path_order=index,
                hop_index=2,
            )
        )

    return results
