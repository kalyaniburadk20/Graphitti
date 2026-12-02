from .answer_models import (
    AnswerCitation,
    SynthesizedAnswer,
)


MAX_CITATIONS = 5
MAX_MULTI_HOP_PATHS = MAX_CITATIONS // 2


class AnswerSynthesizer:

    def synthesize(
        self,
        query: str,
        results: list,
    ) -> SynthesizedAnswer:

        if not results:

            return SynthesizedAnswer(
                query=query,
                answer=(
                    "I could not find enough "
                    "evidence to answer this query."
                ),
                confidence=0.0,
            )

                # -------------------------------------------------
        # Remove duplicate retrieval records while
        # preserving distinct graph claims from one chunk.
        # -------------------------------------------------

        unique_results = []
        seen_result_keys = set()

        for result in results:

            claim_id = getattr(
                result,
                "claim_id",
                None,
            )

            if claim_id:
                result_key = (
                    "claim",
                    claim_id,
                )
            else:
                result_key = (
                    "chunk",
                    result.chunk_id,
                )

            if result_key in seen_result_keys:
                continue

            seen_result_keys.add(
                result_key
            )

            unique_results.append(
                result
            )

        # -------------------------------------------------
        # Strongest evidence first
        # -------------------------------------------------

        query_lower = query.lower()

        is_dependency_query = any(
            phrase in query_lower
            for phrase in (
                "dependency",
                "dependencies",
                "depend on",
                "depends on",
                "require",
                "requires",
            )
        )

        is_usage_query = any(
            phrase in query_lower
            for phrase in (
                " use",
                " uses",
                " using",
                " utilize",
                " utilizes",
            )
        )

        # Structured graph paths are authoritative evidence that this
        # is a multi-hop answer, even when the user phrases the question
        # as "how are these entities connected?" or "related to".
        has_multi_hop_results = any(
            getattr(result, "strategy", "") == "graph_multi_hop"
            for result in unique_results
        )

        is_multi_hop_query = (
            has_multi_hop_results
            or "that also" in query_lower
            or (
                is_dependency_query
                and is_usage_query
            )
            or "connected" in query_lower
            or "related to" in query_lower
            or "through" in query_lower
        )

        requested_predicate = None

        if not is_multi_hop_query:
            if is_dependency_query:
                requested_predicate = "DEPENDS_ON"
            elif is_usage_query:
                requested_predicate = "USES"

        def is_graph_claim(result):
            strategy = getattr(result, "strategy", "")
            source_strategies = set(
                getattr(result, "source_strategies", ()) or ()
            )
            has_structured_claim = all(
                getattr(result, field, None)
                for field in ("subject", "predicate", "object")
            )

            return (
                strategy == "graph"
                or strategy == "graph_multi_hop"
                or ("graph" in source_strategies and has_structured_claim)
            )

        def evidence_priority(result):
            strategy = getattr(
                result,
                "strategy",
                "",
            )

            predicate = str(
                getattr(result, "predicate", "") or ""
            ).strip().upper()

            subject = str(
                getattr(result, "subject", "") or ""
            ).lower().strip()

            matching_relationship = (
                requested_predicate is not None
                and is_graph_claim(result)
                and predicate == requested_predicate
                and bool(subject)
                and subject in query_lower
            )

            return (
                1 if matching_relationship else 0,
                float(result.score),
            )

        unique_results.sort(
            key=evidence_priority,
            reverse=True,
        )

        citation_results = unique_results


        if requested_predicate:
            matching_relationships = [
                result
                for result in unique_results
                if (
                    is_graph_claim(result)
                    and str(
                        getattr(result, "predicate", "") or ""
                    ).strip().upper() == requested_predicate
                    and str(
                        getattr(result, "subject", "") or ""
                    ).strip().lower() in query_lower
                )
            ]

            if matching_relationships:
                citation_results = matching_relationships

        best = unique_results[0]

        answer = best.text.strip()

        predicate_phrases = {
            "DEPENDS_ON": "depends on",
            "USES": "uses",
            "BUILT_ON": "is built on",
            "SUPPORTS": "supports",
            "PROVIDES": "provides",
            "VALIDATES": "validates",
            "COMPATIBLE_WITH": "is compatible with",
            "TESTED_WITH": "is tested with",
            "REQUIRES": "requires",
            "INCLUDES": "includes",
            "IMPLEMENTS": "implements",
            "REPLACES": "replaces",
            "INTEGRATES_WITH": "integrates with",
        }

        # Generate multi-hop answers from the actual
        # structured graph path, not from source text.
        if is_multi_hop_query:

            candidate_path_results = [
                result
                for result in citation_results
                if (
                    getattr(result, "strategy", "") == "graph_multi_hop"
                    and getattr(result, "subject", None)
                    and getattr(result, "predicate", None)
                    and getattr(result, "object", None)
                )
            ]

            # Chunk IDs are citation identifiers, not path identifiers.
            # Group by explicit path metadata; support older generated IDs
            # and path_order-only records as compatibility fallbacks.
            path_groups = {}
            first_seen_path = {}

            for result in candidate_path_results:
                path_id = getattr(result, "path_id", None)
                path_order = getattr(result, "path_order", None)

                if path_id is not None:
                    group_key = ("path", str(path_id))
                elif path_order is not None:
                    group_key = ("order", int(path_order))
                else:
                    chunk_id = str(result.chunk_id)
                    base, separator, suffix = chunk_id.rpartition("-hop-")
                    if separator and suffix in {"1", "2"}:
                        group_key = ("legacy", base)
                    else:
                        group_key = ("chunk", chunk_id)

                if group_key not in path_groups:
                    path_groups[group_key] = []
                    first_seen_path[group_key] = len(first_seen_path)

                path_groups[group_key].append(result)

            def group_rank(item):
                group_key, group_results = item
                # Path confidence is copied onto both hop records. Using
                # the minimum is conservative if malformed data differs.
                path_score = min(float(result.score) for result in group_results)
                explicit_orders = [
                    int(result.path_order)
                    for result in group_results
                    if getattr(result, "path_order", None) is not None
                ]
                path_order = min(explicit_orders) if explicit_orders else first_seen_path[group_key]
                return (-path_score, path_order, str(group_key))

            ranked_path_groups = sorted(
                path_groups.items(),
                key=group_rank,
            )

            # Each two-hop path needs two citations. Keep only the
            # strongest two paths so every generated statement can be
            # backed by the citations returned with the answer (max 5).
            selected_path_results = []

            def hop_order(result):
                explicit_hop = getattr(result, "hop_index", None)
                if explicit_hop is not None:
                    return int(explicit_hop)

                chunk_id = str(result.chunk_id)
                _, separator, suffix = chunk_id.rpartition("-hop-")
                if separator and suffix in {"1", "2"}:
                    return int(suffix)

                return 99

            for _, group_results in ranked_path_groups[:MAX_MULTI_HOP_PATHS]:
                selected_path_results.extend(
                    sorted(
                        group_results,
                        key=lambda result: (hop_order(result), str(result.chunk_id)),
                    )
                )

            statements = []
            seen_triples = set()
            cited_path_results = []

            for result in selected_path_results:
                subject = str(result.subject).strip()
                predicate = str(result.predicate).strip().upper()
                object_text = str(result.object).strip()

                phrase = predicate_phrases.get(predicate)

                if not subject or not object_text or not phrase:
                    continue

                triple = (
                    subject.lower(),
                    predicate,
                    object_text.lower(),
                )

                if triple in seen_triples:
                    continue

                seen_triples.add(triple)
                cited_path_results.append(result)

                statements.append(
                    f"{subject} {phrase} {object_text}."
                )

            if statements:
                answer = " ".join(statements)
                # Citations now correspond exactly to the paths used in
                # the answer, rather than the first five arbitrary results.
                citation_results = cited_path_results

        # Generate direct relational answers from
        # matching graph claims.
        elif requested_predicate and citation_results:

            structured_sentences = []
            seen_triples = set()

            for result in citation_results:
                subject = str(
                    getattr(result, "subject", "") or ""
                ).strip()

                predicate = str(
                    getattr(result, "predicate", "") or ""
                ).strip().upper()

                object_text = str(
                    getattr(result, "object", "") or ""
                ).strip()

                if (
                    not subject
                    or not object_text
                    or predicate != requested_predicate
                ):
                    continue

                phrase = predicate_phrases.get(predicate)

                if not phrase:
                    continue

                triple = (
                    subject.lower(),
                    predicate,
                    object_text.lower(),
                )

                if triple in seen_triples:
                    continue

                seen_triples.add(triple)

                structured_sentences.append(
                    f"{subject} {phrase} {object_text}."
                )

            if structured_sentences:
                answer = " ".join(structured_sentences)

        citations = []
        supporting_claims = []


        # -------------------------------------------------
        # Preserve provenance and claim metadata
        # -------------------------------------------------

        for result in citation_results[:MAX_CITATIONS]:

            claim_id = getattr(
                result,
                "claim_id",
                None,
            )

            subject = getattr(
                result,
                "subject",
                None,
            )

            predicate = getattr(
                result,
                "predicate",
                None,
            )

            object_text = getattr(
                result,
                "object",
                None,
            )

            confidence = getattr(
                result,
                "confidence",
                result.score,
            )

            citations.append(
                AnswerCitation(
                    source_url=result.source_url,
                    source_sentence=result.text,
                    chunk_id=result.chunk_id,

                    claim_id=claim_id,

                    subject=subject,
                    predicate=predicate,
                    object=object_text,

                    confidence=float(
                        confidence
                    ),
                )
            )

            # Only Graph/claim-aware results
            # become structured supporting claims.
            if (
                subject
                and predicate
                and object_text
            ):

                supporting_claims.append(
                    {
                        "claim_id": claim_id,
                        "subject": subject,
                        "predicate": predicate,
                        "object": object_text,
                        "confidence": float(
                            confidence
                        ),
                    }
                )

        return SynthesizedAnswer(
            query=query,
            answer=answer,

            # For fused results expose normalized rank support, not
            # an artificial 1.0 or the raw RRF ranking score.
            confidence=(
                min(
                    max(float(best.rrf_support_score), 0.0),
                    1.0,
                )
                if (
                    getattr(best, "strategy", "") == "hybrid_rrf"
                    and getattr(best, "rrf_support_score", None) is not None
                )
                else (
                    0.0
                    if getattr(best, "strategy", "") == "hybrid_rrf"
                    else min(float(best.score), 1.0)
                )
            ),

            citations=citations,

            supporting_claims=(
                supporting_claims
            ),
        )