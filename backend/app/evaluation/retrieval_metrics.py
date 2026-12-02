from collections.abc import Iterable


def _unique_preserving_order(predicted: Iterable[str]) -> list[str]:
    """Return ranked chunk IDs without duplicates, preserving first occurrence."""
    return list(dict.fromkeys(predicted))


def precision_at_k(
    predicted: list[str],
    gold: set[str],
    k: int,
) -> float:
    """Precision@K: relevant unique results in top K divided by K."""

    if k <= 0 or not gold:
        return 0.0

    predicted_k = _unique_preserving_order(predicted)[:k]
    hits = len(set(predicted_k).intersection(gold))

    # Precision@K uses K as the denominator, even if fewer than K
    # unique results were returned.
    return hits / k


def recall_at_k(
    predicted: list[str],
    gold: set[str],
    k: int,
) -> float:
    """Recall@K: fraction of all relevant chunks retrieved in top K."""

    if k <= 0 or not gold:
        return 0.0

    predicted_k = _unique_preserving_order(predicted)[:k]
    hits = len(set(predicted_k).intersection(gold))

    return hits / len(gold)


def hit_at_k(
    predicted: list[str],
    gold: set[str],
    k: int,
) -> float:
    """Hit@K: 1.0 when at least one relevant chunk appears in top K."""

    if k <= 0 or not gold:
        return 0.0

    predicted_k = _unique_preserving_order(predicted)[:k]
    return float(bool(set(predicted_k).intersection(gold)))


def reciprocal_rank(
    predicted: list[str],
    gold: set[str],
) -> float:
    """Reciprocal rank of the first relevant unique result."""

    if not gold:
        return 0.0

    for rank, chunk_id in enumerate(
        _unique_preserving_order(predicted),
        start=1,
    ):
        if chunk_id in gold:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    predicted: list[str],
    gold: set[str],
    k: int,
) -> float:
    """nDCG@K with binary relevance and duplicate-safe rankings."""

    if k <= 0 or not gold:
        return 0.0

    predicted_k = _unique_preserving_order(predicted)[:k]

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(predicted_k, start=1)
        if chunk_id in gold
    )

    ideal_hits = min(len(gold), k)
    if ideal_hits == 0:
        return 0.0

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg


import math
