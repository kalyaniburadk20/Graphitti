# Retrieval Baseline Audit

**Repository:** `kalyaniburadk20/Graphitti`  
**Audit branch:** `feature/retrieval-baseline-audit`  
**Audit type:** source and committed-artifact inspection, followed by a user-run local benchmark  
**Baseline branch:** `master` (read-only during this work)

## 1. Scope and safety

This audit inspected the retrieval implementation, benchmark runner, benchmark query/ground-truth files, committed benchmark results, and README claims. A fresh local benchmark was subsequently executed by the repository owner using the existing local corpus and Neo4j database. Existing benchmark files were not intentionally overwritten.

The feature branch was created from `master`. Audit documentation belongs on this feature branch. The local benchmark was run from the separate local branch `feat/spec-compliance`; no local branch switching, staging, committing, reset, or cleanup was performed.

## 2. Existing retrieval architecture

- BM25: `backend/app/retrieval/bm25_retriever.py`
- Dense retrieval: `backend/app/retrieval/dense_retriever.py`
- Graph retrieval: `backend/app/retrieval/graph_retriever.py`
- Hybrid orchestration: `backend/app/retrieval/routing_service.py`
- RRF: `backend/app/retrieval/rrf_fusion.py`
- Benchmark harness: `backend/run_benchmark.py`
- Metric implementation: `backend/app/evaluation/retrieval_metrics.py`

The current dense model is `all-MiniLM-L6-v2`; dense vectors are normalized and indexed with FAISS inner product. RRF uses k=60. The benchmark evaluates top-5 results for 18 general queries and 2 multi-hop path queries.

## 3. README vs committed results discrepancy

The README reports the following general-query Recall@5 values:

| Retriever | README Recall@5 |
|---|---:|
| BM25 | 0.8704 |
| Dense | 0.6204 |
| Graph | 0.2963 |
| Hybrid RRF | 0.7685 |

The committed `data/benchmark/benchmark_results.json` reports:

| Retriever | Stored Recall@5 | Stored MRR | Stored average latency |
|---|---:|---:|---:|
| BM25 | 0.9444 | 0.7213 | 0.26 ms |
| Dense | 0.7222 | 0.5296 | 14.56 ms |
| Graph | 0.3333 | 0.3333 | 22.36 ms |
| Hybrid RRF | 0.8889 | 0.6528 | 29.51 ms |

Both artifacts describe 18 general queries, but their results differ. The stored results also contain different latency values from the README. The committed JSON has no run metadata or Git commit identifier, and its per-query records do not include Precision@k, Hit@k, or nDCG@k, despite those metrics being implemented and displayed in the README.

**Decision:** preserve these as historical artifacts. The fresh run recorded in Section 8 is a new measured baseline for the local environment; it does not retroactively validate the older committed JSON.

## 4. Benchmark dataset inconsistency

`data/benchmark/benchmark_queries.json` and `data/benchmark/benchmark_ground_truth.json` disagree on q19 and q20.

- The query list describes multi-hop questions involving Pydantic.
- The ground-truth file describes multi-hop paths from FastAPI through Starlette to HTTPX.

The benchmark runner loads `benchmark_ground_truth.json` directly. The completed local run printed q19 and q20 as FastAPI/HTTPX questions and evaluated the corresponding expected paths.

**Decision:** resolve this mismatch before expanding or publishing the evaluation set. Do not silently rewrite either existing file. Treat the two successful multi-hop results as results for the currently loaded ground-truth paths, not as validation of the Pydantic wording in the separate query file.

## 5. Implementation observations

### 5.1 BM25 returns zero-score results

The BM25 retriever sorts every corpus chunk by score and returns the first top-k entries without filtering non-positive scores. If fewer than k chunks have positive scores, zero-score ties can fill the remaining positions in corpus order.

This can affect ranking metrics and should be tested with a query whose token set has no corpus matches. Do not change behavior until the intended empty-match semantics are agreed and covered by tests.

### 5.2 Hybrid benchmark always fuses all three retrievers

`evaluate_hybrid_query` evaluates BM25, dense, and graph results together using the shared RRF implementation. A BM25 + dense-only ablation is not currently included, so the benchmark does not isolate the effect of adding graph retrieval to lexical + dense retrieval.

The RRF implementation filters empty result lists before computing its ideal support score, so an empty list is not itself counted as an active ranker. A non-empty but weak graph ranking can still change the fused ordering.

### 5.3 Baseline reproducibility is constrained by local artifacts

The README states that raw crawl and processed ingestion artifacts are excluded from the repository. Dense and BM25 retrievers expect `data/processed/semantic_chunks.jsonl`; graph retrieval requires a configured Neo4j database populated with the corresponding graph. A fresh GitHub checkout alone is therefore insufficient to reproduce the live benchmark.

## 6. Existing metric implementation

`backend/app/evaluation/retrieval_metrics.py` implements duplicate-safe Precision@k, Recall@k, Hit@k, MRR, and binary nDCG@k. Precision@k uses k as the denominator even if fewer than k unique results are returned. This convention should remain consistent across all future comparisons.

## 7. Baseline audit decisions

1. Preserve the existing committed results and README values as historical records.
2. Resolve the q19/q20 dataset mismatch with an explicit dataset decision.
3. A full local baseline run has now been completed and is recorded in Section 8.
4. Keep the new run in a separate output file; do not overwrite `data/benchmark/benchmark_results.json`.
5. For stronger reproducibility, record the corpus/chunk artifact hash, Neo4j database snapshot identity, dependency lockfile state, query-set version, top-k, and RRF k. These identities were not all captured in the completed run.
6. Add BM25 + dense-only RRF as a separate ablation before deciding whether graph retrieval helps the hybrid ranking.
7. Add a test for BM25 zero-score behavior and inspect per-query failures before changing retrieval logic.

## 8. Fresh local baseline run (2026-12-10)

The repository owner ran the benchmark locally from PowerShell on Windows, inside the project's Python virtual environment, using the existing local corpus and existing Docker-managed Neo4j database. The first attempt failed because the benchmark defaulted to port 7687 while the active Neo4j container was published on host port 7688. The container listing showed `graphitti-neo4j-1` running with `127.0.0.1:7688->7687/tcp`; a second Neo4j container named `graphitti-neo4j` was stopped and published port 7687.

The benchmark was then run with a temporary PowerShell-session override:

```powershell
$env:NEO4J_URI = "bolt://127.0.0.1:7688"
python backend/run_benchmark.py --output data/benchmark/retrieval_baseline_before_changes.json
```

No source-code change or `.env` edit was needed for this port correction. The run completed all four general retrieval strategies and both multi-hop queries.

**Run provenance reported by the repository owner:**

| Field | Value |
|---|---|
| Local branch | `feat/spec-compliance` |
| Local code HEAD | `f35e6eb8298e6eb4ed52f1dd68501a28b065d926` |
| Benchmark output | `data/benchmark/retrieval_baseline_before_changes.json` |
| Output file size | 86,775 bytes |
| Output file timestamp | 2026-12-10 21:54:41 (local time) |
| General queries | 18 |
| Multi-hop queries | 2 |
| Dense embedding model | `all-MiniLM-L6-v2` |
| RRF constant | 60 (from inspected implementation) |
| Neo4j endpoint used | `bolt://127.0.0.1:7688` |
| Neo4j database | `neo4j` |

The code SHA is the local checkout's HEAD supplied by the repository owner. This audit branch's code was not checked out for that run. The full JSON remains a local untracked artifact at the path above; its complete contents and a cryptographic corpus/database snapshot identity have not been independently transferred or verified on this branch. The metrics below are transcribed from the completed terminal output.

### 8.1 General retrieval metrics

| Strategy | P@5 | Recall@5 | Hit@5 | nDCG@5 | MRR | Average latency |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.2333 | 0.8704 | 0.9444 | 0.7319 | 0.7213 | 0.45 ms |
| Dense | 0.1667 | 0.6204 | 0.7222 | 0.5234 | 0.5296 | 13.56 ms |
| Graph | 0.0667 | 0.2407 | 0.3333 | 0.2609 | 0.3333 | 145.52 ms |
| Hybrid RRF (BM25 + dense + graph) | 0.2000 | 0.7593 | 0.8333 | 0.6384 | 0.6343 | 40.81 ms |

Each strategy evaluated 18 general queries. BM25 achieved the highest Recall@5 and MRR in this run. Three-way Hybrid RRF did not outperform BM25 on Recall@5 or MRR. Graph retrieval's measured Recall@5 was 0.2407, lower than the README's 0.2963.

### 8.2 Multi-hop results

Both loaded ground-truth path queries were found and marked correct:

| Query | Path found | Path correct | Latency |
|---|---|---|---:|
| q19 | Yes | Yes | 942.22 ms |
| q20 | Yes | Yes | 9.75 ms |

Reported path accuracy was 1.0 (2/2); average latency was 475.99 ms. The large difference between the two query latencies means the average should not be treated as a stable latency estimate without repeated runs.

### 8.3 Comparison with README

The fresh run exactly reproduced the README Recall@5 for BM25 (0.8704) and Dense (0.6204), but not for Graph (0.2407 vs 0.2963) or Hybrid RRF (0.7593 vs 0.7685). The new measured latencies were 0.45, 13.56, 145.52, and 40.81 ms respectively. These timing values are environment- and run-dependent.

**Interpretation:** this is a completed, useful local pre-change measurement, not yet a fully portable/reproducible benchmark package. The exact local code SHA is known, but corpus and Neo4j snapshot identities, dependency versions, and a copy of the full result JSON still need to be captured before another environment can reproduce it precisely.

## 9. Audit conclusion and next experiment

The current code provides a useful retrieval foundation, but the historical README and committed result artifacts are inconsistent, and the benchmark is not self-contained in a fresh clone. The new local run establishes a concrete pre-change reference for the current local environment: BM25 is strongest on general Recall@5 and MRR, while the three-way hybrid currently underperforms it on both.

Do not tune retrieval against the README table alone. The next controlled experiment should add BM25 + dense-only RRF as a separate ablation, compare it with BM25 and the existing three-way RRF on the same query set and corpus, and retain per-query results. Before publishing the run as fully reproducible, capture the corpus file hash, Neo4j snapshot identity, Python/dependency versions, and the full JSON artifact. Do not change retrieval behavior merely to make the results match the README.

## 10. BM25 + Dense-only RRF ablation implementation

A separate benchmark strategy, `bm25_dense_rrf`, has been added to `backend/run_benchmark.py` on `feature/retrieval-baseline-audit`.

- The new strategy independently retrieves top-5 BM25 and Dense lists and fuses them with the existing `RRFFusion` implementation.
- It uses the same `TOP_K = 5` and `RRF_K = 60` as the existing three-way hybrid.
- The existing `hybrid_rrf` remains BM25 + Dense + Graph; it has not been replaced.
- The final comparison now includes BM25, Dense, Graph, BM25 + Dense RRF, and three-way Hybrid RRF.
- Result metadata records the retriever composition of each RRF variant, and each new per-query result records its contributing retrievers.

A focused unit test was added to `backend/test_benchmark_harness.py`. It verifies that `evaluate_bm25_dense_query` invokes exactly BM25 and Dense (two retrieval calls), records the new strategy name, and does not request Graph.

**Validation status:** source and test changes are committed, but the Python test suite and live benchmark have not yet been executed against this feature-branch checkout. The local baseline run documented above was executed from local branch `feat/spec-compliance`, before this ablation implementation. Do not infer the new ablation's metrics until the feature branch is tested and the updated benchmark is run on the same local corpus and Neo4j database.
