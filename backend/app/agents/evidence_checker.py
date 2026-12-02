from dataclasses import dataclass


@dataclass
class ConfidenceResult:
    score: float
    sufficient: bool
    reason: str


class EvidenceChecker:

    def evaluate(
        self,
        results: list,
    ) -> ConfidenceResult:

        if not results:

            return ConfidenceResult(
                score=0.0,
                sufficient=False,
                reason="No retrieval results.",
            )

        # -------------------------------------------------
        # Remove invalid / empty results
        # -------------------------------------------------

        valid_results = [
            result
            for result in results
            if getattr(
                result,
                "text",
                "",
            ).strip()
        ]

        if not valid_results:

            return ConfidenceResult(
                score=0.0,
                sufficient=False,
                reason="Retrieved results contain no usable text.",
            )

        # -------------------------------------------------
        # Retrieval scores are NOT comparable across
        # BM25, Dense and Graph.
        #
        # Therefore we do not use a fixed numerical
        # threshold on result.score.
        # -------------------------------------------------

        top_result = max(
            valid_results,
            key=lambda result: result.score,
        )

        strategy = getattr(
            top_result,
            "strategy",
            "",
        )

        top_text = getattr(
            top_result,
            "text",
            "",
        ).strip()

        # -------------------------------------------------
        # Graph retrieval
        # -------------------------------------------------

        if strategy in {
            "graph",
            "graph_multi_hop",
        }:

            # A multi-hop result represents an entire path. Its score is
            # the conservative path confidence (the minimum confidence
            # across all hops), whereas confidence stores only the
            # individual hop's confidence for citation metadata.
            raw_confidence = (
                top_result.score
                if strategy == "graph_multi_hop"
                else getattr(
                    top_result,
                    "confidence",
                    top_result.score,
                )
            )

            score = min(
                max(
                    float(raw_confidence),
                    0.0,
                ),
                1.0,
            )

            sufficient = (
                bool(top_text)
                and score >= 0.70
            )

            return ConfidenceResult(
                score=score,
                sufficient=sufficient,
                reason=(
                    "Strong graph-backed evidence found."
                    if sufficient
                    else
                    "Graph evidence confidence is too low."
                ),
            )

        # -------------------------------------------------
        # Dense retrieval
        # -------------------------------------------------

        if strategy == "dense":

            # Cosine similarity for normalized
            # MiniLM embeddings is approximately
            # in the range [-1, 1].
            raw_score = float(
                top_result.score
            )

            normalized_score = max(
                0.0,
                min(
                    raw_score,
                    1.0,
                ),
            )

            sufficient = (
                bool(top_text)
                and normalized_score >= 0.55
            )

            return ConfidenceResult(
                score=normalized_score,
                sufficient=sufficient,
                reason=(
                    "Strong dense semantic evidence found."
                    if sufficient
                    else
                    "Dense evidence is too weak."
                ),
            )

        # -------------------------------------------------
        # BM25
        # -------------------------------------------------

        if strategy == "bm25":

            # BM25 scores are corpus-dependent and can
            # be greater than 1, so normalize only
            # relative to the best score in this result set.
            scores = [
                max(
                    float(
                        result.score
                    ),
                    0.0,
                )
                for result in valid_results
            ]

            best_score = max(
                scores
            )

            if best_score <= 0:

                normalized_score = 0.0

            else:

                normalized_score = 1.0

            sufficient = (
                bool(top_text)
                and best_score > 0
            )

            return ConfidenceResult(
                score=normalized_score,
                sufficient=sufficient,
                reason=(
                    "BM25 returned a non-zero "
                    "top-ranked result."
                    if sufficient
                    else
                    "BM25 returned no meaningful match."
                ),
            )

        # -------------------------------------------------
        # Hybrid / unknown strategy
        # -------------------------------------------------

        if strategy == "hybrid_rrf":
            # RRF's raw score is a rank aggregate, not a confidence
            # probability. Use the normalized rank-support heuristic
            # attached by RRFFusion. Older/hand-built results without
            # this metadata fail closed rather than receiving 1.0.
            raw_support_score = getattr(
                top_result,
                "rrf_support_score",
                None,
            )

            score = (
                min(max(float(raw_support_score), 0.0), 1.0)
                if raw_support_score is not None
                else 0.0
            )

            sufficient = (
                bool(top_text)
                and score >= 0.60
            )

            return ConfidenceResult(
                score=score,
                sufficient=sufficient,
                reason=(
                    "Hybrid retrieval has sufficient normalized "
                    "cross-retriever rank support."
                    if sufficient
                    else
                    "Hybrid retrieval support is too weak or "
                    "has no normalized rank-support metadata."
                ),
            )

        # -------------------------------------------------
        # Generic fallback
        # -------------------------------------------------

        sufficient = bool(
            top_text
        )

        return ConfidenceResult(
            score=1.0 if sufficient else 0.0,
            sufficient=sufficient,
            reason=(
                "Usable retrieval evidence found."
                if sufficient
                else
                "No usable retrieval evidence found."
            ),
        )