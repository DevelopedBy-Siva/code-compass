# Code Compass

**Explore a codebase by asking questions about it.**

Understanding an unfamiliar repository often means searching through many files to trace how a feature works. Code Compass turns a public GitHub repository into an interactive code explorer. Ask questions in natural language, receive streamed answers with source citations, and follow the relevant code without losing the context of your conversation.

Code Compass uses retrieval-augmented generation (RAG) to find relevant source code before generating an answer. Its pipeline combines source parsing, hybrid retrieval, graph-assisted search, remote model inference, and cloud deployment.

[Walkthrough](#application-walkthrough) · [Architecture](#architecture) · [Results](#evaluation-and-performance) · [Getting started](#getting-started) · [Documentation](#documentation)

## Application Walkthrough

Code Compass provides an interactive interface for exploring GitHub repositories, understanding implementation details, and tracing application workflows through natural-language questions.

[Watch the demonstration on my portfolio](https://sivasanker.vercel.app/projects/code-compass)

![Code Compass application interface](docs/assets/application.webp)

Users can ask questions such as:

- How is this repository organized, and where does execution begin?
- How does a request move through the application?
- Where is a particular function implemented, and how does it work?

Answers stream in real time and include source citations, file paths, line ranges, and relevant code snippets. Follow-up questions retain conversation context, allowing users to explore related implementation details.

<p align="center">
  <img src="./docs/assets/app1.webp" width="45%" />
  <img src="./docs/assets/app2.webp" width="45%" />
</p>

The recorded demonstration shows the application running on AWS.

## Architecture

![System architecture: React and Vercel connect through CloudFront and an internal ALB to ECS; Redis, Qdrant, S3, SageMaker and Bedrock serve distinct roles.](docs/assets/architecture.webp)

The backend separates application processing from model inference. This allows the API and GPU services to scale independently, rather than loading model weights into every application task.

| Component | Role |
|---|---|
| React, Vercel | Web interface and server-side streaming API proxy |
| CloudFront, internal ALB | HTTPS entry point and traffic routing |
| FastAPI, ECS Fargate | Indexing, retrieval, conversation handling and response streaming |
| Redis on EC2 | Temporary sessions, conversations, retrieval caches and indexing job coordination |
| Qdrant Cloud | Persistent vectors and repository snapshots tied to exact Git commits |
| Amazon S3 | Optional, checksummed index bundles containing chunks and retrieval indexes for faster task hydration |
| Amazon SageMaker | Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B |
| Amazon Bedrock | Qwen3-Coder-30B-A3B answer generation |

Terraform defines the AWS infrastructure. GitHub Actions validates the code and builds Docker images, with explicit publishing to Amazon ECR. CloudWatch collects logs and metrics. Vercel and Qdrant Cloud are managed separately from the AWS stack.

Terraform provisions one ECS Fargate task (2 vCPU, 8 GiB) with SageMaker GPU autoscaling from one to two replicas (scaling benchmarks exercised up to three ECS tasks and two GPU replicas).

## How it works

### Indexing a repository

A repository URL is resolved to an exact Git commit before the code is downloaded. The indexer uses Tree-sitter and fallback chunking to split source code into searchable units. Qwen3 generates embeddings, which are stored in Qdrant with source paths and revision metadata.

If a compatible snapshot already exists, the application reuses it. When the repository changes, incremental indexing detects changed files and reuses embeddings for unchanged chunks. New or modified chunks are embedded, and deleted code is excluded from the new snapshot.

Concurrent requests for the same revision share an indexing job through an atomic Redis operation. Each job has an owner token and an expiration time. A new Qdrant generation becomes ready only after its contents and source revision are verified. Optional, checksummed S3 bundles contain the chunks, BM25 index, path index, and code graph so new tasks can hydrate a local snapshot without rebuilding those structures from Qdrant.

![View the indexing pipeline](docs/assets/indexing.webp)

[Indexing lifecycle design](docs/phase6d_indexing_lifecycle_refactor.md)

### Answering a question

![Retrieval pipeline from conversation-aware query planning through cached evidence or hybrid search, optional graph expansion, reranking, and answer generation.](docs/assets/retrieval.webp)

On a retrieval-cache miss, Code Compass runs dense vector search and BM25 search, combines those results with reciprocal rank fusion (RRF), and then adds path matches as a smaller ranking bonus. For structural questions, bounded expansion through the revision-scoped code graph adds related candidates before the Qwen3 cross-encoder reranks them. The application selects source chunks within a token budget and sends the context to Bedrock for synchronous or streamed generation. Graph links guide retrieval; source chunks remain the evidence for answers and citations.

Conversation-aware planning can rewrite follow-up questions or route clarification and casual requests without repository retrieval. Redis caches selected evidence for repeated questions, skipping search and reranking while still generating a new answer. Each API task maintains a bounded local snapshot cache; on a miss, it hydrates from S3 when available or reconstructs the snapshot from Qdrant. Final citations are checked against retrieved source evidence, and cancelled or incomplete streams are not saved as completed turns. A protected, opt-in evaluation capture can provide authorized callers with the selected chunks, exact generation context, Bedrock request, and completed response.

## Evaluation and performance

Evaluations measure retrieval relevance, end-to-end answer quality, inference optimization, latency, and scaling across pinned repository workloads.

### Retrieval quality

Retrieval relevance was evaluated across **120 pinned questions** (40 each for **HTTPX**, **FastAPI**, and **Django**) using SageMaker `Qwen3-Embedding-0.6B` and `Qwen3-Reranker-0.6B` ([retrieval results](server/evals/results/retrieval_quality_20261212.json)):

| Scope / retrieval mode | Hit@1 | Hit@5 | Hit@8 | MRR@8 |
|---|---:|---:|---:|---:|
| Vector only (all 120) | 56.67% | 80.83% | 87.50% | 0.6728 |
| **Hybrid + reranking (all 120)** | **70.83%** | **98.33%** | **98.33%** | **0.8096** |
| **Hybrid + reranking (FastAPI + Django, 80)** | **61.25%** | **97.50%** | **97.50%** | **0.7467** |

Per repository with Hybrid + Rerank (Hit@1 / Hit@5 / MRR@8): **Django** `67.5% / 97.5% / 0.7904` and **FastAPI** `55.0% / 97.5% / 0.7029` (both queried from `code_compass_v1_baseline`), and **HTTPX** `90.0% / 100.0% / 0.9354` (smaller ~23-file package with symbol-specific queries, queried from the `v2` Qdrant collection). Across all 120 queries, only two missed the top-8 results.

### Answer quality

End-to-end answers were evaluated on **40 pinned cases** across **HTTPX 0.28.1**, **itsdangerous 2.2.0**, **FastAPI**, and **Django** ([answer quality set](server/evals/natural_language_answer_quality.json): 39 answerable + 1 ambiguous clarification case). Answers were generated with Bedrock `Qwen3-Coder-30B-A3B` using exact generation context and scored via automated Bedrock structured judging (`openai.gpt-oss-120b-1:0`):

| Metric | Score (39 answerable) |
|---|---:|
| Correctness | **87.08%** |
| Faithfulness | **90.03%** |
| Completeness | **85.81%** |
| Relevance | **93.79%** |
| Citation accuracy | **84.13%** |
| Coherence & naturalness | **95.31%** |

Conversation chaining scored **100%**, and the ambiguous query triggered the expected clarification (**1/1**, with **0** unnecessary clarifications across the 39 answerable cases). By repository, correctness / faithfulness averaged **96.1% / 97.6%** on HTTPX, **87.5% / 88.0%** on FastAPI, **86.7% / 86.7%** on itsdangerous, and **78.0% / 87.5%** on Django. These automated judge scores are not human-verified; the 8-case `held_out` subset inside this 40-case dataset was exposed during earlier development, while [`natural_language_answer_quality_independent_holdout_v3.json`](server/evals/natural_language_answer_quality_independent_holdout_v3.json) remains reserved as an unexposed holdout. Remaining failure cases concentrate on rank-1 handler selection on Django (`django-purpose`, `django-followup-request-path`) and incomplete citation grounding (`84.13%`).

### Inference and retrieval optimization

![A100 benchmark: retrieval latency and reserved GPU memory decreased after retrieval and reranking optimizations.](docs/assets/retrieval-optimization.webp)

On a pinned A100 retrieval workload (earlier Documenso, FastAPI, and Django corpus), length-sorted batching, last-token reranker logits, and a token budget reduced median retrieval latency by **67.6%** (`2,097 → 680 ms`) and peak reserved GPU memory by **79.1%** (`38.06 → 7.94 GB`) while maintaining ranking parity. A NumPy inverted-index BM25 implementation reduced mean lexical scoring time from `473.2 ms` to `1.8 ms`.

[Evaluation methodology](docs/evaluation.md) · [Performance report](docs/performance.md)

### Scaling the application and GPU services

![ECS benchmark: additional tasks improved throughput and reduced tail latency at high concurrency.](docs/assets/ecs-scaling.webp)

With warm cached streaming queries at concurrency 16 against a single GPU replica, scaling ECS capacity from one to three tasks raised throughput from `3.258` to `6.417 req/s` (**97% higher**) and reduced end-to-end P95 latency from `4.777` to `2.562 s` (**46.4% lower**), with all **1,128/1,128** streams succeeding.

Direct SageMaker tests at concurrency 8 showed that two A10G replicas increased embedding throughput by **40.5%** and reranking throughput by **68.1%** compared with one replica on 16-item batches. Autoscaling verified SageMaker `1↔2` GPU replicas (3,633/3,633 requests) and ECS `1→2→3→2` task scaling (426/426 streams) on mixed workloads, while earlier high-rate runs showed Bedrock quotas govern sustained generation throughput independently of ECS task count.

[GPU scaling](server/evals/results/phase3_dual_gpu_report.md) · [ECS scaling](docs/phase6d_final_ecs_benchmark.md) · [ECS autoscaling](docs/phase6e_ecs_autoscaling_retest.md)

### Caching, hydration, and incremental indexing

| Live AWS / measured benchmark | Result |
|---|---|
| Warm cached retrieval, median | `3.95–5.46 ms` (`45/45` Redis hits at concurrency 4–8) |
| Uncached single-turn retrieval, median | `730–743 ms` on single-task MarkupSafe runs (`P95: 1,430–1,439 ms`) |
| Cold index hydration | `818 ms` from S3 vs `1,295 ms` from Qdrant (`36.8%` faster in live HTTPX test; `41.5×` faster `29.85 s → 0.719 s` at Django scale locally) |
| Incremental indexing reuse | Reused `4/8` chunk embeddings (`50%`) after modifying, adding, and deleting files in a GitHub fixture |

Incremental indexing preserves independent queryability for both commits, reuses embeddings for unchanged code, and excludes deleted files from the new snapshot. Concurrent submissions for the same revision synchronize through atomic Redis locks so duplicate indexing work is shared across requests ([final engineering report](docs/final_engineering_report.md)).

[Full benchmark summary](docs/final_benchmark_summary.md) · [Incremental indexing validation](docs/phase7_live_incremental_indexing_report.md)

## Getting started

The local application requires Python 3.11, Node.js 20, a reachable Qdrant instance and AWS credentials with access to the configured Bedrock model. Local embedding and reranking use Qwen3 models; CUDA or Apple Silicon MPS is recommended. Redis is optional for a basic local run.

### Backend

```bash
git clone https://github.com/DevelopedBy-Siva/code-compass.git
cd code-compass
git switch v4
conda create -n cc python=3.11 -y
conda activate cc
cd server
python -m pip install -r requirements.txt
cp .env.example .env
```

Configure `QDRANT_URL`, `QDRANT_API_KEY` (if required), `AWS_REGION` and `BEDROCK_MODEL_ID` in `server/.env`. Use `INFERENCE_MODE=local` for local model inference. The first run may download model weights. Do not commit credentials or `.env` files.

To use local Redis with the example configuration, start a container:

```bash
docker run -d --name code-compass-redis -p 127.0.0.1:6379:6379 redis:7.4.8-alpine
```

Start the backend from `server/`:

```bash
PORT=8000 python server_app.py
```

### Frontend

From the repository root in another terminal:

```bash
cd ui
npm ci
cp .env.example .env
npm start
```

Open [http://localhost:3000](http://localhost:3000). The local frontend configuration points to `http://localhost:8000`.

See the [deployment guide](docs/deployment.md) for environment settings, remote inference and AWS provisioning. Cloud resources incur charges while running.

## Tests and repository structure

Run the backend test suite from `server/` in the configured environment:

```bash
python -m unittest discover -s tests -v
```

The suite covers retrieval, code-graph traversal, indexing, revision isolation, Redis coordination, concurrency, streaming, frontend rendering, and deployment contracts. CI also validates Terraform, the React frontend, and container builds via [GitHub Actions](https://github.com/DevelopedBy-Siva/code-compass/actions).

```text
server/            FastAPI backend, retrieval and inference services
  src/             Core implementation
  tests/           Unit and integration tests
  evals/           Evaluation datasets and benchmark runners
ui/                React frontend and API proxy
infra/terraform/   AWS infrastructure
scripts/           Container and validation tools
docs/              Architecture, benchmarks and deployment guides
.github/workflows/ CI/CD
```

## Future work

- **Deeper code understanding:** Extend graph relationship resolution beyond the current Python call/reference/inheritance relationships and indexed import links.
- **Cloud efficiency:** Tune scaling policies, account for model request limits, and reduce idle infrastructure costs.
- **Repository updates:** Automatically index new commits and improve recovery from interrupted jobs.
- **Secure access:** Support authenticated users and private repositories.

## Documentation

| Guide | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Components, data flows and design decisions |
| [Graph-enhanced retrieval](docs/graph_enhanced_retrieval.md) | Graph provider, storage, bounded expansion and current limits |
| [Deployment](docs/deployment.md) | Local and cloud configuration, operations and teardown |
| [Evaluation](docs/evaluation.md) · [Performance](docs/performance.md) | Retrieval, answer quality, and optimization methods |
| [Final engineering report](docs/final_engineering_report.md) | Correctness evidence and system limitations |
| [Benchmark summary](docs/final_benchmark_summary.md) | Measurements, experimental conditions and raw result references |
| [Resource and cost review](docs/final_resource_and_cost_review.md) | Infrastructure sizing and estimated costs |

## Author and license

[DevelopedBy-Siva](https://github.com/DevelopedBy-Siva)
