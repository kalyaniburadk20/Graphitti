import argparse
import json
from collections import defaultdict
from pathlib import Path

from app.evaluation.retrieval_metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


# =========================================================
# PATHS
# =========================================================

BACKEND_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_ROOT.parent

RESULTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "benchmark"
    / "benchmark_results.json"
)

GROUND_TRUTH_PATH = (
    PROJECT_ROOT
    / "data"
    / "benchmark"
    / "benchmark_ground_truth.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "benchmark"
    / "benchmark_analysis.json"
)

STRATEGIES = [
    "bm25",
    "dense",
    "graph",
    "hybrid_rrf",
]

K_VALUES = (1, 3, 5)


# =========================================================
# LOAD INPUTS
# =========================================================

def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_ground_truth(path=GROUND_TRUTH_PATH):
    data = load_json(Path(path))

    if isinstance(data, dict):
        data = data.get(
            "queries",
            data.get("benchmark", []),
        )

    return {
        item["id"]: set(item.get("relevant_chunk_ids", []))
        for item in data
    }


def load_results(path=RESULTS_PATH):
    return load_json(Path(path))


# =========================================================
# METRIC RECOMPUTATION
# =========================================================

def evaluate_saved_ranking(item, gold):
    """Recompute ranking metrics from saved chunk IDs and ground truth."""

    predicted = [
        result["chunk_id"]
        for result in item.get("retrieved", [])
    ]

    metrics = {
        "relevant_chunk_count": len(gold),
    }

    for k in K_VALUES:
        metrics[f"precision_at_{k}"] = precision_at_k(
            predicted,
            gold,
            k,
        )
        metrics[f"recall_at_{k}"] = recall_at_k(
            predicted,
            gold,
            k,
        )
        metrics[f"hit_at_{k}"] = hit_at_k(
            predicted,
            gold,
            k,
        )
        metrics[f"ndcg_at_{k}"] = ndcg_at_k(
            predicted,
            gold,
            k,
        )

    metrics["mrr"] = reciprocal_rank(
        predicted,
        gold,
    )
    metrics["latency_ms"] = item.get("latency_ms", 0.0)
    metrics["retrieved_chunk_ids"] = predicted

    return metrics


def summarize_rows(rows):
    """Aggregate per-query metrics without rerunning retrieval."""

    if not rows:
        return {"num_queries": 0}

    summary = {
        "num_queries": len(rows),
    }

    for metric in ("precision", "recall", "hit", "ndcg"):
        for k in K_VALUES:
            key = f"{metric}_at_{k}"
            summary[f"avg_{key}"] = round(
                sum(row[key] for row in rows) / len(rows),
                4,
            )

    summary["mrr"] = round(
        sum(row["mrr"] for row in rows) / len(rows),
        4,
    )
    summary["avg_latency_ms"] = round(
        sum(row["latency_ms"] for row in rows) / len(rows),
        2,
    )

    return summary


# =========================================================
# GENERAL QUERY ANALYSIS
# =========================================================

def analyze_general_results(data, ground_truth):
    """Analyze saved result rankings against the current labeled ground truth."""

    by_query = defaultdict(dict)

    for strategy in STRATEGIES:
        strategy_data = data.get(strategy, {})

        for item in strategy_data.get("queries", []):
            query_id = item["id"]

            if query_id not in ground_truth:
                raise ValueError(
                    f"Ground truth is missing query ID: {query_id}"
                )

            if query_id in by_query and strategy in by_query[query_id]:
                raise ValueError(
                    f"Duplicate result for {strategy}, query {query_id}"
                )

            metrics = evaluate_saved_ranking(
                item,
                ground_truth[query_id],
            )

            by_query[query_id][strategy] = {
                **metrics,
                "query": item["query"],
                "intent": item["intent"],
            }

    query_analysis = []

    for query_id in sorted(by_query):
        strategy_results = by_query[query_id]
        first_result = next(iter(strategy_results.values()))

        row = {
            "id": query_id,
            "query": first_result["query"],
            "intent": first_result["intent"],
            "strategies": {},
        }

        for strategy in STRATEGIES:
            result = strategy_results.get(strategy)
            row["strategies"][strategy] = (
                {
                    key: value
                    for key, value in result.items()
                    if key not in {"query", "intent"}
                }
                if result is not None
                else None
            )

        valid = {
            strategy: result
            for strategy, result in row["strategies"].items()
            if result is not None
        }

        if valid:
            row["best_strategy_by_mrr"] = max(
                valid,
                key=lambda strategy: valid[strategy]["mrr"],
            )

        query_analysis.append(row)

    return query_analysis


# =========================================================
# STRATEGY AND INTENT SUMMARIES
# =========================================================

def analyze_by_intent(query_analysis):
    grouped = defaultdict(lambda: defaultdict(list))

    for query in query_analysis:
        intent = query["intent"]

        for strategy in STRATEGIES:
            result = query["strategies"].get(strategy)
            if result is not None:
                grouped[intent][strategy].append(result)

    summary = {}

    for intent, strategy_data in grouped.items():
        summary[intent] = {
            strategy: summarize_rows(rows)
            for strategy, rows in strategy_data.items()
            if rows
        }

    return summary


def analyze_overall(query_analysis):
    overall = {}

    for strategy in STRATEGIES:
        rows = [
            query["strategies"][strategy]
            for query in query_analysis
            if query["strategies"].get(strategy) is not None
        ]

        if rows:
            overall[strategy] = summarize_rows(rows)

    return overall


# =========================================================
# FAILURE ANALYSIS
# =========================================================

def analyze_failures(query_analysis):
    failures = []

    for query in query_analysis:
        failed = []
        succeeded = []

        for strategy in STRATEGIES:
            result = query["strategies"].get(strategy)

            if result is None:
                continue

            if result["hit_at_5"]:
                succeeded.append(strategy)
            else:
                failed.append(strategy)

        if failed:
            failures.append({
                "id": query["id"],
                "query": query["query"],
                "intent": query["intent"],
                "failed_at_hit_5": failed,
                "succeeded_at_hit_5": succeeded,
            })

    return failures


def count_strategy_wins(query_analysis):
    wins = defaultdict(int)

    for query in query_analysis:
        best = query.get("best_strategy_by_mrr")
        if best:
            wins[best] += 1

    return dict(wins)


# =========================================================
# PRINT REPORT
# =========================================================

def print_query_matrix(query_analysis):
    print()
    print("=" * 110)
    print("PER-QUERY RESULTS (HIT@5)")
    print("=" * 110)

    header = (
        f"{'ID':<6}"
        f"{'Intent':<14}"
        f"{'BM25':>12}"
        f"{'Dense':>12}"
        f"{'Graph':>12}"
        f"{'Hybrid':>12}"
        f"{'Winner':>14}"
    )

    print(header)
    print("-" * 110)

    for query in query_analysis:
        values = []

        for strategy in STRATEGIES:
            result = query["strategies"].get(strategy)

            if result is None:
                values.append("-")
            else:
                values.append(
                    "✅" if result["hit_at_5"] else "❌"
                )

        winner = query.get("best_strategy_by_mrr", "-")

        print(
            f"{query['id']:<6}"
            f"{query['intent']:<14}"
            f"{values[0]:>12}"
            f"{values[1]:>12}"
            f"{values[2]:>12}"
            f"{values[3]:>12}"
            f"{winner:>14}"
        )


def print_summary(title, summary):
    print()
    print("=" * 110)
    print(title)
    print("=" * 110)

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
    print("-" * 85)

    for strategy, metrics in summary.items():
        print(
            f"{strategy:<15}"
            f"{metrics['avg_precision_at_5']:>10.4f}"
            f"{metrics['avg_recall_at_5']:>10.4f}"
            f"{metrics['avg_hit_at_5']:>10.4f}"
            f"{metrics['avg_ndcg_at_5']:>10.4f}"
            f"{metrics['mrr']:>10.4f}"
            f"{metrics['avg_latency_ms']:>14.2f}"
        )


# =========================================================
# MAIN
# =========================================================

def main(
    results_path=RESULTS_PATH,
    ground_truth_path=GROUND_TRUTH_PATH,
    output_path=OUTPUT_PATH,
):
    print("=" * 110)
    print("GRAPHITTI BENCHMARK ANALYSIS")
    print("=" * 110)

    data = load_results(results_path)
    ground_truth = load_ground_truth(ground_truth_path)

    query_analysis = analyze_general_results(
        data,
        ground_truth,
    )
    intent_summary = analyze_by_intent(query_analysis)
    overall_summary = analyze_overall(query_analysis)
    failures = analyze_failures(query_analysis)
    wins = count_strategy_wins(query_analysis)

    multi_hop = data.get("multi_hop", {})

    analysis = {
        "evaluation_method": (
            "Metrics recomputed from saved ranked chunk IDs "
            "and benchmark ground truth; retrieval was not rerun by this analysis step."
        ),
        "retrieval_run_metadata": data.get("_metadata", {}),
        "query_matrix": query_analysis,
        "overall_summary": overall_summary,
        "intent_summary": intent_summary,
        "failures": failures,
        "strategy_wins_by_mrr": wins,
        "multi_hop": multi_hop.get("summary", {}),
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            analysis,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print_query_matrix(query_analysis)
    print_summary("OVERALL RETRIEVAL PERFORMANCE", overall_summary)

    print()
    print("=" * 110)
    print("STRATEGY WINS BY MRR")
    print("=" * 110)

    for strategy, count in sorted(
        wins.items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"{strategy:<20} {count}")

    print()
    print("=" * 110)
    print("HIT@5 FAILURES")
    print("=" * 110)

    if not failures:
        print("No Hit@5 failures found.")
    else:
        for item in failures:
            print()
            print(f"{item['id']}: {item['query']}")
            print(f"  Intent: {item['intent']}")
            print(f"  Failed: {', '.join(item['failed_at_hit_5'])}")
            print(f"  Succeeded: {', '.join(item['succeeded_at_hit_5'])}")

    print()
    print("=" * 110)
    print("MULTI-HOP")
    print("=" * 110)
    print(json.dumps(multi_hop.get("summary", {}), indent=2))

    print()
    print("=" * 110)
    print("ANALYSIS COMPLETE")
    print("=" * 110)
    print(f"Saved to:\n{OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Recompute Graphitti retrieval metrics from a saved live run."
    )
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    main(
        results_path=args.results,
        ground_truth_path=args.ground_truth,
        output_path=args.output,
    )
