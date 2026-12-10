import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from app.evaluation.retrieval_metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.retrieval.routing_service import RoutingService
from app.retrieval.rrf_fusion import RRFFusion


# =========================================================
# PATHS
# =========================================================

BACKEND_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_ROOT.parent

GROUND_TRUTH_PATH = (
    PROJECT_ROOT
    / "data"
    / "benchmark"
    / "benchmark_ground_truth.json"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "benchmark"
    / "benchmark_results.json"
)


# =========================================================
# CONFIG
# =========================================================

TOP_K = 5

# Standard Reciprocal Rank Fusion constant.
RRF_K = 60

GENERAL_INTENTS = {
    "LEXICAL",
    "SEMANTIC",
    "RELATIONAL",
}


# =========================================================
# LOAD GROUND TRUTH
# =========================================================

def load_ground_truth(path=GROUND_TRUTH_PATH):

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


# =========================================================
# ENTITY EXTRACTION
# =========================================================

def extract_entity(query: str, service):
    """Use the same mention-ordered entity detector as live query routing."""
    candidates = service._extract_entity_candidates(query)
    return candidates[0] if candidates else None


# =========================================================
# SINGLE STRATEGY RETRIEVAL
# =========================================================

def retrieve(
    service,
    query,
    strategy,
    entity_name=None,
    top_k=TOP_K,
):

    start = time.perf_counter()

    results = service.search_with_strategies(
        query=query,
        strategies=[strategy],
        entity_name=entity_name,
        top_k=top_k,
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    return results, latency_ms


# =========================================================
# RRF FUSION
# =========================================================

def reciprocal_rank_fusion(
    ranked_lists,
    top_k=TOP_K,
    rrf_k=RRF_K,
):
    """Use the same RRF implementation as the live retrieval service."""
    return RRFFusion(k=rrf_k).fuse(
        ranked_lists,
        top_k=top_k,
    )


# =========================================================
# METRICS
# =========================================================

def calculate_retrieval_metrics(
    results,
    relevant_ids,
):
    """Calculate ranking metrics from a ranked RetrievalResult list."""

    predicted_ids = [
        result.chunk_id
        for result in results
    ]
    gold = set(relevant_ids)

    metrics = {}

    for k in (1, 3, 5):
        metrics[f"precision_at_{k}"] = precision_at_k(
            predicted_ids,
            gold,
            k,
        )
        metrics[f"recall_at_{k}"] = recall_at_k(
            predicted_ids,
            gold,
            k,
        )
        metrics[f"hit_at_{k}"] = hit_at_k(
            predicted_ids,
            gold,
            k,
        )
        metrics[f"ndcg_at_{k}"] = ndcg_at_k(
            predicted_ids,
            gold,
            k,
        )

    metrics["mrr"] = reciprocal_rank(
        predicted_ids,
        gold,
    )

    return metrics


# =========================================================


# MULTI-HOP PATH EVALUATION
# =========================================================

def evaluate_multi_hop(
    service,
    item,
):

    expected = item.get(
        "expected_path"
    )

    if not expected:

        return {
            "path_found": False,
            "path_correct": False,
            "latency_ms": 0.0,
        }

    source = expected["source"]

    edges = expected["edges"]

    middle = expected["middle"]

    target = expected["target"]

    if len(edges) != 2:

        return {
            "path_found": False,
            "path_correct": False,
            "latency_ms": 0.0,
        }

    start = time.perf_counter()

    results = (
        service.graph.multi_hop_search(
            source_entity=source,
            first_predicate=edges[0],
            second_predicate=edges[1],
            target_entity=target,
            max_hops=2,
        )
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    correct = False

    for result in results:

        result_source = result.get(
            "source"
        )

        result_middle = result.get(
            "middle"
        )

        result_target = result.get(
            "target"
        )

        result_first_predicate = (
            result.get(
                "first_predicate"
            )
        )

        result_second_predicate = (
            result.get(
                "second_predicate"
            )
        )

        if (
            str(result_source).lower()
            == source.lower()
            and str(result_middle).lower()
            == middle.lower()
            and str(result_target).lower()
            == target.lower()
            and str(
                result_first_predicate
            ).upper()
            == edges[0].upper()
            and str(
                result_second_predicate
            ).upper()
            == edges[1].upper()
        ):

            correct = True
            break

    return {
        "path_found": len(results) > 0,
        "path_correct": correct,
        "latency_ms": round(
            latency_ms,
            2,
        ),
    }


# =========================================================
# GENERAL QUERY EVALUATION
# =========================================================

def evaluate_general_query(
    service,
    item,
    strategy,
):
    """
    Evaluate one non-multi-hop query
    with one retrieval strategy.
    """

    query = item["query"]

    entity_name = extract_entity(
        query,
        service,
    )

    results, latency_ms = retrieve(
        service=service,
        query=query,
        strategy=strategy,
        entity_name=entity_name,
        top_k=TOP_K,
    )

    relevant_ids = item.get(
        "relevant_chunk_ids",
        [],
    )

    return {
        "id": item["id"],
        "query": query,
        "intent": item["intent"],
        "strategy": strategy,
        "entity_name": entity_name,
        "retrieved": [
            {
                "chunk_id": result.chunk_id,
                "score": result.score,
            }
            for result in results
        ],
        **calculate_retrieval_metrics(
            results,
            relevant_ids,
        ),
        "latency_ms": round(
            latency_ms,
            2,
        ),
    }


# =========================================================
# FUSED QUERY EVALUATION
# =========================================================

def evaluate_fused_query(
    service,
    item,
    strategies,
    strategy_name,
):
    """
    Evaluate a named RRF variant using the requested ranked retrievers.

    Each retriever is queried independently so the benchmark measures the
    same top-k ranked lists before applying the shared RRF implementation.
    """

    query = item["query"]

    entity_name = extract_entity(
        query,
        service,
    )

    ranked_lists = []

    total_start = time.perf_counter()

    for retrieval_strategy in strategies:
        results, _ = retrieve(
            service=service,
            query=query,
            strategy=retrieval_strategy,
            entity_name=entity_name,
            top_k=TOP_K,
        )
        ranked_lists.append(results)

    fused_results = reciprocal_rank_fusion(
        ranked_lists,
        top_k=TOP_K,
        rrf_k=RRF_K,
    )

    total_latency_ms = (
        time.perf_counter() - total_start
    ) * 1000

    relevant_ids = item.get(
        "relevant_chunk_ids",
        [],
    )

    return {
        "id": item["id"],
        "query": query,
        "intent": item["intent"],
        "strategy": strategy_name,
        "retrievers": list(strategies),
        "entity_name": entity_name,
        "retrieved": [
            {
                "chunk_id": result.chunk_id,
                "score": result.score,
            }
            for result in fused_results
        ],
        **calculate_retrieval_metrics(
            fused_results,
            relevant_ids,
        ),
        "latency_ms": round(
            total_latency_ms,
            2,
        ),
    }


def evaluate_hybrid_query(
    service,
    item,
):
    """Evaluate the existing three-way BM25 + Dense + Graph RRF strategy."""
    return evaluate_fused_query(
        service=service,
        item=item,
        strategies=["bm25", "dense", "graph"],
        strategy_name="hybrid_rrf",
    )


def evaluate_bm25_dense_query(
    service,
    item,
):
    """Evaluate the BM25 + Dense RRF ablation without Graph retrieval."""
    return evaluate_fused_query(
        service=service,
        item=item,
        strategies=["bm25", "dense"],
        strategy_name="bm25_dense_rrf",
    )


# =========================================================
# SUMMARY
# =========================================================

def summarize(
    query_results,
):
    """Aggregate per-query ranking metrics and latency."""

    if not query_results:
        summary = {"num_queries": 0}
        for metric in ("precision", "recall", "hit", "ndcg"):
            for k in (1, 3, 5):
                summary[f"avg_{metric}_at_{k}"] = None
        summary.update({
            "mrr": None,
            "avg_latency_ms": None,
        })
        return summary

    summary = {
        "num_queries": len(query_results),
    }

    for metric in ("precision", "recall", "hit", "ndcg"):
        for k in (1, 3, 5):
            key = f"{metric}_at_{k}"
            values = [item[key] for item in query_results]
            summary[f"avg_{key}"] = round(
                sum(values) / len(values),
                4,
            )

    summary["mrr"] = round(
        sum(item["mrr"] for item in query_results)
        / len(query_results),
        4,
    )
    summary["avg_latency_ms"] = round(
        sum(item["latency_ms"] for item in query_results)
        / len(query_results),
        2,
    )

    return summary


# =========================================================


# MAIN
# =========================================================

def current_git_commit() -> str | None:
    """Return the evaluated checkout SHA when run inside a Git worktree."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    commit = completed.stdout.strip()
    return commit or None


def main(
    results_path=RESULTS_PATH,
    ground_truth_path=GROUND_TRUTH_PATH,
):
    run_started = time.perf_counter()
    started_at = datetime.now(timezone.utc)

    print("=" * 80)
    print("GRAPHITTI RETRIEVAL ABLATION BENCHMARK")
    print("=" * 80)

    benchmark = load_ground_truth(ground_truth_path)

    print(
        f"Loaded {len(benchmark)} benchmark queries."
    )

    general_queries = [
        item
        for item in benchmark
        if item["intent"] in GENERAL_INTENTS
    ]

    multi_hop_queries = [
        item
        for item in benchmark
        if item["intent"] == "MULTI_HOP"
    ]

    print(
        f"General retrieval queries: "
        f"{len(general_queries)}"
    )

    print(
        f"Multi-hop queries: "
        f"{len(multi_hop_queries)}"
    )

    service = RoutingService()

    all_results = {}

    try:

        # =================================================
        # BASE RETRIEVERS
        # =================================================

        for strategy in [
            "bm25",
            "dense",
            "graph",
        ]:

            print()
            print("=" * 80)
            print(
                f"EVALUATING: {strategy.upper()}"
            )
            print("=" * 80)

            query_results = []

            for item in general_queries:

                result = evaluate_general_query(
                    service=service,
                    item=item,
                    strategy=strategy,
                )

                query_results.append(
                    result
                )

            summary = summarize(
                query_results
            )

            all_results[strategy] = {
                "summary": summary,
                "queries": query_results,
            }

            print(
                json.dumps(
                    summary,
                    indent=2,
                )
            )

        # =================================================
        # HYBRID / RRF
        # =================================================

        print()
        print("=" * 80)
        print("EVALUATING: HYBRID / RRF")
        print("=" * 80)

        hybrid_results = []

        for item in general_queries:

            result = evaluate_hybrid_query(
                service=service,
                item=item,
            )

            hybrid_results.append(
                result
            )

        hybrid_summary = summarize(
            hybrid_results
        )

        all_results["hybrid_rrf"] = {
            "summary": hybrid_summary,
            "queries": hybrid_results,
        }

        print(
            json.dumps(
                hybrid_summary,
                indent=2,
            )
        )

        # =================================================
        # BM25 + DENSE-ONLY RRF ABLATION
        # =================================================

        print()
        print("=" * 80)
        print("EVALUATING: BM25 + DENSE RRF (NO GRAPH)")
        print("=" * 80)

        bm25_dense_results = []

        for item in general_queries:
            result = evaluate_bm25_dense_query(
                service=service,
                item=item,
            )
            bm25_dense_results.append(result)

        bm25_dense_summary = summarize(
            bm25_dense_results
        )

        all_results["bm25_dense_rrf"] = {
            "summary": bm25_dense_summary,
            "queries": bm25_dense_results,
        }

        print(
            json.dumps(
                bm25_dense_summary,
                indent=2,
            )
        )

        # =================================================
        # MULTI-HOP
        # =================================================

        print()
        print("=" * 80)
        print("EVALUATING: MULTI-HOP GRAPH PATHS")
        print("=" * 80)

        multi_hop_results = []

        for item in multi_hop_queries:

            result = evaluate_multi_hop(
                service=service,
                item=item,
            )

            multi_hop_results.append(
                {
                    "id": item["id"],
                    "query": item["query"],
                    "intent": item["intent"],
                    "strategy": "graph_multi_hop",
                    **result,
                }
            )

            print()
            print(
                f"{item['id']}: "
                f"{item['query']}"
            )

            print(
                f"  Path found: "
                f"{result['path_found']}"
            )

            print(
                f"  Path correct: "
                f"{result['path_correct']}"
            )

            print(
                f"  Latency: "
                f"{result['latency_ms']} ms"
            )

        path_accuracy = None

        if multi_hop_results:

            path_accuracy = round(
                sum(
                    1
                    for item in multi_hop_results
                    if item["path_correct"]
                )
                / len(multi_hop_results),
                4,
            )

        multi_hop_summary = {
            "num_queries": len(
                multi_hop_results
            ),
            "path_accuracy": (
                path_accuracy
            ),
            "avg_latency_ms": (
                round(
                    sum(
                        item["latency_ms"]
                        for item in multi_hop_results
                    )
                    / len(
                        multi_hop_results
                    ),
                    2,
                )
                if multi_hop_results
                else None
            ),
        }

        all_results["multi_hop"] = {
            "summary": multi_hop_summary,
            "queries": multi_hop_results,
        }

        print()
        print(
            json.dumps(
                multi_hop_summary,
                indent=2,
            )
        )

    finally:

        service.graph.close()

    # =====================================================
    # SAVE RESULTS
    # =====================================================

    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    all_results["_metadata"] = {
        "run_type": "live_retrieval",
        "started_at": started_at.isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.perf_counter() - run_started, 2),
        "git_commit": current_git_commit(),
        "ground_truth_path": str(ground_truth_path),
        "total_queries": len(benchmark),
        "general_queries": len(general_queries),
        "multi_hop_queries": len(multi_hop_queries),
        "top_k": TOP_K,
        "rrf_k": RRF_K,
        "rrf_variants": {
            "bm25_dense_rrf": ["bm25", "dense"],
            "hybrid_rrf": ["bm25", "dense", "graph"],
        },
        "rrf_implementation": "app.retrieval.rrf_fusion.RRFFusion",
    }

    with results_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_results,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # =====================================================
    # FINAL COMPARISON
    # =====================================================

    print()
    print("=" * 80)
    print("FINAL GENERAL RETRIEVAL COMPARISON")
    print("=" * 80)

    header = (
        f"{'Strategy':<15}"
        f"{'P@5':>10}"
        f"{'R@5':>10}"
        f"{'Hit@5':>10}"
        f"{'nDCG@5':>10}"
        f"{'MRR':>10}"
        f"{'Latency':>14}"
    )

    print(header)
    print("-" * 79)

    for strategy in [
        "bm25",
        "dense",
        "graph",
        "bm25_dense_rrf",
        "hybrid_rrf",
    ]:

        summary = all_results[
            strategy
        ]["summary"]

        print(
            f"{strategy:<15}"
            f"{summary['avg_precision_at_5']:>10.4f}"
            f"{summary['avg_recall_at_5']:>10.4f}"
            f"{summary['avg_hit_at_5']:>10.4f}"
            f"{summary['avg_ndcg_at_5']:>10.4f}"
            f"{summary['mrr']:>10.4f}"
            f"{summary['avg_latency_ms']:>14.2f}"
        )

    print()
    print("=" * 80)
    print("MULTI-HOP GRAPH RESULT")
    print("=" * 80)

    print(
        f"Path Accuracy: "
        f"{multi_hop_summary['path_accuracy']}"
    )

    print(
        f"Average Latency: "
        f"{multi_hop_summary['avg_latency_ms']} ms"
    )

    print()
    print("=" * 80)
    print("BENCHMARK COMPLETE")
    print("=" * 80)

    print(
        f"Results saved to:\n"
        f"{results_path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Graphitti's live retrieval ablation benchmark."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_PATH,
        help="Where to save live retrieval results (default: data/benchmark/benchmark_results.json).",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=GROUND_TRUTH_PATH,
        help="Labeled benchmark query file.",
    )
    args = parser.parse_args()
    main(
        results_path=args.output,
        ground_truth_path=args.ground_truth,
    )
