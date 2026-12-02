# Graphitti — Graph-Native Web Intelligence

Graphitti is a graph-native web intelligence platform that combines knowledge graphs, lexical retrieval, dense semantic search, and multi-hop reasoning to answer questions with traceable evidence.

It connects entities and relationships extracted from web documentation, retrieves relevant supporting evidence, and verifies answers before returning them through a FastAPI backend and a React dashboard.

## Key Features

- **Knowledge Graph:** Stores entities, claims, and semantic relationships in Neo4j.
- **Hybrid Retrieval:** Supports BM25 keyword search, dense semantic retrieval, graph retrieval, and Reciprocal Rank Fusion (RRF).
- **Multi-Hop Reasoning:** Traverses multiple relationships to answer connected questions.
- **Evidence-Based Answers:** Returns source citations and structured relationship metadata.
- **Faithfulness Verification:** Checks relational answers against retrieved graph claims.
- **Interactive Dashboard:** Displays graph data, query results, source evidence, and retrieval benchmarks.
- **Evaluation Toolkit:** Includes retrieval benchmarks, relation-evaluation scripts, and graph-coverage audits.

## Architecture

```mermaid
flowchart TD
    A["React + TypeScript Dashboard"] --> B["FastAPI Backend"]
    B --> C["Query Router and Planner"]
    C --> D["BM25 Retrieval"]
    C --> E["Dense Semantic Retrieval"]
    C --> F["Graph and Multi-Hop Retrieval"]
    F --> G[("Neo4j Knowledge Graph")]
    G --> F
    D --> H["Evidence Aggregation"]
    E --> H
    F --> H
    H --> I["Answer Synthesis"]
    I --> J["Faithfulness Verification"]
    J --> K["Answer and Citations"]
    K --> A
```

## Technology Stack

| Layer              | Technologies                                                            |
| ------------------ | ----------------------------------------------------------------------- |
| Frontend           | React, TypeScript, Vite, CSS                                            |
| Backend            | Python, FastAPI                                                         |
| Knowledge Graph    | Neo4j, Cypher                                                           |
| Retrieval          | BM25, dense embeddings, graph retrieval, RRF                            |
| NLP and Extraction | Entity detection, entity linking, claim extraction, relation extraction |
| Evaluation         | Retrieval metrics, relation metrics, multi-hop tests                    |
| Infrastructure     | Docker, Git, GitHub                                                     |

## Example Queries

**Direct relationship**

> What dependencies does FastAPI have?

Expected answer: FastAPI depends on Pydantic and Starlette.

**Relationship lookup**

> What does FastAPI use?

Expected answer: FastAPI uses Uvicorn.

**Multi-hop reasoning**

> What does FastAPI depend on that also uses HTTPX?

Expected answer: FastAPI depends on Starlette. Starlette uses HTTPX.

The application returns source evidence to support its answers.

## Local Development Setup

### Prerequisites

- Python 3.13 (the version used in the current local development environment)
- Node.js and npm
- Docker Desktop
- Git

### 1. Clone the repository

```
git clone https://github.com/kalyaniburadk20/Graphitti.git
cd Graphitti
```

### 2. Configure Python

Run these commands from the project root:

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Start Neo4j

For a fresh local setup, run:

```
docker run -d --name graphitti-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/change_me_please -v graphitti_neo4j_data:/data neo4j:latest
```

If you already have a container named `graphitti-neo4j`, start that container instead of creating another one:

```
docker start graphitti-neo4j
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=change_me_please
NEO4J_DATABASE=neo4j
```

Use a private password of your own. The password above is only an example for a fresh local container.

**Never commit `.env` or real credentials to GitHub.**

### 5. Prepare graph data

Graph ingestion uses local processed data artifacts. These artifacts are intentionally excluded from the repository.

Populate the required local processed data before running:

```
python backend\sync_graph.py
```

A fresh clone does not include the full local crawl and processed corpus, so graph ingestion may require preparing that data first.

### 6. Start the backend

From the project root, with the Python environment activated:

```
python -m uvicorn app.main:app --app-dir .\backend --reload --host 127.0.0.1 --port 8000
```

Backend URLs:

- API: `http://127.0.0.1:8000`
- Interactive API documentation: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 7. Start the frontend

Open a second terminal at the project root:

```
npm --prefix .\frontend install
npm --prefix .\frontend run dev
```

Open `http://localhost:5173/` in your browser.

Keep the backend, Neo4j, and frontend running while testing the dashboard.

## API Endpoints

| Method | Endpoint     | Purpose                           |
| ------ | ------------ | --------------------------------- |
| GET    | `/`          | Backend welcome endpoint          |
| GET    | `/health`    | Health check                      |
| GET    | `/graph`     | Graph snapshot and counts         |
| GET    | `/benchmark` | Saved retrieval benchmark metrics |
| POST   | `/query`     | Query the intelligence pipeline   |
| POST   | `/crawl`     | Trigger the crawler workflow      |

Example request body for `POST /query`:

```json
{
  "query": "What does FastAPI depend on that also uses HTTPX?"
}
```

## Benchmark Results

Results below come from `backend/run_benchmark.py` on a small local evaluation set of **20 queries** (18 general retrieval queries and 2 multi-hop queries), all over the FastAPI documentation corpus. Metrics are computed at the **chunk level** against labeled relevant chunks, with top-k = 5. Hybrid RRF fuses the BM25, dense, and graph rankings using Reciprocal Rank Fusion with k = 60.

**Metric definitions**

- **Hit@k:** fraction of queries where at least one relevant document appears in the top k.
- **Recall@k:** average fraction of a query's relevant documents found in the top k.
- **Precision@k:** average fraction of the top k results that are relevant.
- **MRR:** mean reciprocal rank of the first relevant result.
- **nDCG@5:** rank-aware relevance score over the top 5 results.

### General retrieval (18 queries)

| Strategy   | Recall@1 | Recall@3 | Recall@5 | Hit@1  | Hit@3  | Hit@5  | P@5    | nDCG@5 | MRR    | Avg. latency |
| ---------- | -------- | -------- | -------- | ------ | ------ | ------ | ------ | ------ | ------ | ------------ |
| BM25       | 0.5463   | 0.6481   | **0.8704** | 0.6111 | 0.7778 | **0.9444** | 0.2333 | **0.7319** | **0.7213** | 0.38 ms      |
| Dense      | 0.3889   | 0.4630   | 0.6204   | 0.4444 | 0.5556 | 0.7222 | 0.1667 | 0.5234 | 0.5296 | 9.44 ms      |
| Graph      | 0.2500   | 0.2778   | 0.2963   | 0.3333 | 0.3333 | 0.3889 | 0.0889 | 0.3016 | 0.3472 | 16.37 ms     |
| Hybrid RRF | 0.4907   | **0.7130** | 0.7685   | 0.6111 | 0.7778 | 0.8889 | 0.2000 | 0.6683 | 0.6944 | 20.17 ms     |

Key observations:

- BM25 has the best Recall@5 (0.870 vs. 0.768 for hybrid RRF) and the lowest latency on this set.
- Hybrid RRF has the best Recall@3 (0.713 vs. 0.648 for BM25), so BM25's advantage appears at depth 5 rather than at every cutoff.
- The evaluation queries are largely keyword-heavy (exact library and package names), which favors lexical matching.
- Graph retrieval alone performs poorly as a chunk retriever (Recall@5 of 0.296). It returned no results for 2 of 18 queries (WebSockets and OAuth2, entities with no graph coverage), and many of its other rankings are near-ties. In Graphitti, the graph is primarily used for relationship and multi-hop queries rather than chunk ranking.
- Because hybrid RRF includes the graph ranking, a weak or empty graph result can dilute the fused ranking. A BM25 + dense-only fusion has not been evaluated yet.

### Multi-hop evaluation (2 queries)

| Metric            | Result  |
| ----------------- | ------- |
| Evaluated queries | 2       |
| Path accuracy     | 100%    |
| Average latency   | 6.51 ms |

### Caveats

- With 18 general queries, one query changes Hit@k by about 5.6 percentage points, so differences between strategies are not statistically established.
- The multi-hop set contains only 2 queries, both about the same entities, so it shows the path logic works rather than measuring general multi-hop performance.
- Latency depends on the machine, model loading, and execution environment, and varies between runs. Treat it as a relative comparison.
- To reproduce, run `python backend\run_benchmark.py`. Results are saved to `data/benchmark/benchmark_results.json`.

## Testing

From the project root, with the backend dependencies installed and Neo4j available, useful validation commands include:

```
python .\backend\test_graph_retrieval.py
python .\backend\test_multi_hop.py
python .\backend\test_orchestrator.py
```

Build the frontend for production:

```
npm --prefix .\frontend run build
```

The direct dependency query, general relationship query, multi-hop API flow, orchestrator scenarios, and frontend production build have been validated in the current development environment.

## Project Structure

```
Graphitti/
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   ├── crawler/
│   │   ├── evaluation/
│   │   ├── extraction/
│   │   ├── graph/
│   │   ├── nlp/
│   │   ├── retrieval/
│   │   └── routing/
│   ├── sync_graph.py
│   ├── run_benchmark.py
│   └── test_*.py
├── data/
│   ├── benchmark/
│   └── evaluation/
├── frontend/
│   └── src/
├── .gitignore
└── requirements.txt
```

## Current Scope and Limitations

- The graph and benchmark data in the current development environment are local snapshots.
- Raw crawled data and processed graph-ingestion artifacts are not committed.
- The benchmark sets are too small to establish general retrieval performance.
- Production deployment, authentication, and large-scale evaluation require additional work.

## Repository

GitHub: [https://github.com/kalyaniburadk20/Graphitti](https://github.com/kalyaniburadk20/Graphitti)
