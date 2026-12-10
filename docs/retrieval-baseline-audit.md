# Retrieval Baseline Audit

**Repository:** `kalyaniburadk20/Graphitti`  
**Audit branch:** `feature/retrieval-baseline-audit`  
**Audit type:** source and committed-artifact inspection; no benchmark was executed during this audit.  
**Baseline branch:** `master` (read-only during this work)

## 1. Scope and safety

This audit inspected the retrieval implementation, benchmark runner, benchmark query/ground-truth files, committed benchmark results, and README claims. It does not modify or replace existing benchmark data.

The feature branch was created from `master`. All subsequent audit artifacts belong on this feature branch.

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

**Decision:** neither set of figures should be treated as a freshly reproduced, authoritative baseline until a new run is captured with its code revision and environment recorded.

## 4. Benchmark dataset inconsistency

`data/benchmark/benchmark_queries.json` and `data/benchmark/benchmark_ground_truth.json` disagree on q19 and q20.

- The query list describes multi-hop questions involving Pydantic.
- The ground-truth file describes multi-hop paths from FastAPI through Starlette to HTTPX.

The benchmark runner loads `benchmark_ground_truth.json` directly. Therefore the committed benchmark execution uses the ground-truth wording/path, not the alternate q19/q20 wording in `benchmark_queries.json`.

**Decision:** resolve this mismatch before expanding or publishing the evaluation set. Do not silently rewrite either existing file.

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

Before modifying retrieval algorithms:

1. Preserve the existing committed results and README values as historical records.
2. Resolve the q19/q20 dataset mismatch with an explicit dataset decision.
3. Re-run the current BM25, dense, graph, and three-way RRF baselines in the same environment.
4. Save the new run to a separate output path; do not overwrite `data/benchmark/benchmark_results.json`.
5. Record Git SHA, corpus/chunk artifact identity, embedding model, Neo4j snapshot, dependencies, query-set version, top-k, and RRF k.
6. Add BM25 + dense-only RRF as a separate ablation.
7. Add a test for BM25 zero-score behavior and inspect per-query failures before changing retrieval logic.

Suggested safe output path for a reproducible run:

```powershell
python backend\\run_benchmark.py --output data\\benchmark\\runs\\retrieval-baseline.json
```

The command should only be run after confirming the local processed corpus and Neo4j snapshot correspond to the intended baseline. Use a unique output filename for subsequent runs.

## 8. Audit conclusion

The current code provides a useful retrieval foundation, but the published and committed baseline artifacts are inconsistent and the benchmark is not self-contained in a fresh clone. No retrieval algorithm should be tuned against the README table alone. First establish a reproducible baseline and add the missing BM25 + dense ablation; then compare reranking, embedding, and fusion changes against that controlled baseline.
