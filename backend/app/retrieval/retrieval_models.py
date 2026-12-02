from dataclasses import dataclass


@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    score: float

    source_url: str
    section_heading: str
    strategy: str

    claim_id: str | None = None

    subject: str | None = None
    predicate: str | None = None
    object: str | None = None

    confidence: float = 0.0

    # Strategies that contributed to an RRF-fused result. The primary
    # strategy field remains "hybrid_rrf" for fused rankings; this tuple
    # preserves provenance such as graph-claim metadata for answer synthesis.
    source_strategies: tuple[str, ...] = ()

    # Explicit multi-hop path identity and ordering. Chunk IDs are opaque
    # citation identifiers and must never be used to infer hop order.
    path_id: str | None = None
    path_order: int | None = None
    hop_index: int | None = None

    # Normalized reciprocal-rank support relative to rank-1 agreement
    # across every non-empty retriever list. This is a retrieval heuristic,
    # not a calibrated probability.
    rrf_support_score: float | None = None
