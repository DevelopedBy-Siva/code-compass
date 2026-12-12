# Code Compass

**Explore a codebase by asking questions about it.**

Understanding an unfamiliar repository often means searching through many files to trace how a feature works. Code Compass turns a public GitHub repository into an interactive code explorer. Ask questions in natural language, receive streamed answers with source citations, and follow the relevant code without losing the context of your conversation.

Code Compass uses retrieval-augmented generation (RAG) to find relevant source code before generating an answer. Its pipeline combines source parsing, hybrid retrieval, graph-assisted search, remote model inference, and cloud deployment.

[Walkthrough](#application-walkthrough) · [Architecture](#architecture) · [Results](#performance-and-retrieval-evaluation) · [Getting started](#getting-started) · [Documentation](#documentation)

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

The current Terraform configuration runs one ECS task (2 vCPU, 8 GiB) and enables SageMaker autoscaling from one to two GPU replicas. ECS autoscaling is disabled. Separate load tests exercised up to three ECS tasks and two GPU replicas; those test capacities are not the current ECS configuration.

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

## Performance and retrieval evaluation

The experiments measure retrieval quality, model inference, application latency and scaling separately. Results below describe their tested workloads rather than production capacity guarantees.

### Retrieval quality and optimization

![A100 benchmark: retrieval latency and reserved GPU memory decreased after retrieval and reranking optimizations.](docs/assets/retrieval-optimization.webp)

On a pinned A100 retrieval workload, length-sorted batching, last-token reranker logits and a token budget reduced median retrieval latency by **67.6%** (2,097 to 680 ms) and peak reserved GPU memory by **79.1%** (38.06 to 7.94 GB). A NumPy inverted-index implementation also reduced mean BM25 scoring and sorting time from 473.2 to 1.8 ms.

Retrieval relevance was evaluated on 120 questions across fixed commits of Documenso, FastAPI and Django. The optimized batch-8 configuration achieved:

| Metric | Result |
|---|---:|
| Hit@1 | 60.83% |
| Hit@5 | 82.50% |
| Hit@8 | 89.17% |
| MRR@8 | 0.7022 |

Hit@K measures whether a relevant source path appears among the first K results. MRR@8 rewards relevant results appearing earlier. Hit@K was unchanged by the optimization; MRR@8 changed from 0.7024 to 0.7022.

[Retrieval evaluation methodology](docs/evaluation.md) · [Performance report](docs/performance.md)

### Scaling the application and GPU services

![ECS benchmark: additional tasks improved throughput and reduced tail latency at high concurrency.](docs/assets/ecs-scaling.webp)

With warm cached streaming queries at concurrency 16, increasing ECS capacity from one to three tasks raised throughput from 3.258 to 6.417 requests/s (**97% higher**) and reduced end-to-end P95 latency from 4.777 to 2.562 seconds (**46.4% lower**). All 1,128 streams in the fixed-capacity benchmark succeeded. These were short tests using the same pinned MarkupSafe snapshot and one shared GPU replica.

Direct SageMaker tests at concurrency 8 showed that two A10G replicas increased embedding throughput by **40.5%** and reranking throughput by **68.1%** compared with one. The model tests used batches of 16 chunks or candidate pairs, not complete application queries. [View the GPU comparison](docs/assets/gpu-scaling.svg).

Automatic scaling was tested separately. SageMaker scaled from one to two replicas and back to one. ECS scaled from one to two to three tasks and then back to two, with 426/426 successful streams in a mixed API workload. The final ECS return to one task was performed through Terraform, not observed automatic scale-in. An earlier experiment hit Bedrock's request quota, showing why increasing API capacity alone does not guarantee sustained generation throughput.

[GPU scaling](docs/phase3_dual_gpu_report.md) · [ECS scaling](docs/phase6d_final_ecs_benchmark.md) · [ECS autoscaling](docs/phase6e_ecs_autoscaling_retest.md)

### Avoiding repeated work

| Live AWS measurement | Result |
|---|---|
| Warm cached retrieval, median | Approximately 3–8 ms |
| Uncached retrieval, median | Approximately 0.7–0.75 s on comparable single-task MarkupSafe runs |
| Cold index hydration | 1,295 ms from Qdrant versus 818 ms from S3 (36.8% lower, one paired HTTPX test) |
| Incremental indexing | Reused 4 of 8 target embeddings after adding, modifying and deleting files in a small GitHub fixture |

The incremental test verified that both commits remained independently queryable, unchanged vectors were reused and deleted code was absent from the new snapshot. It demonstrates reduced embedding work, not a measured speedup over a full rebuild of the updated commit.

A deterministic two-process regression test using real Redis verified that concurrent indexing submissions shared one embedding execution and one completed snapshot. A focused live race also produced one shared generation, although the joining task's identity was inferred from routing. Coordination outages can still allow duplicate computation. The [final engineering report](docs/final_engineering_report.md) documents these tests and their boundaries.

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

The suite covers retrieval, indexing, revision isolation, Redis integration, concurrency, streaming and deployment contracts. CI also checks Terraform, the frontend and container builds. See [GitHub Actions](https://github.com/DevelopedBy-Siva/code-compass/actions) for the latest status. The [indexing lifecycle report](docs/phase6d_indexing_lifecycle_refactor.md) records the historical 156-test validation; it is not a claim about the latest CI run.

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
| [Evaluation](docs/evaluation.md) · [Performance](docs/performance.md) | Retrieval quality and optimization methods |
| [Final engineering report](docs/final_engineering_report.md) | Correctness evidence and system limitations |
| [Benchmark summary](docs/final_benchmark_summary.md) | Measurements, experimental conditions and raw result references |
| [Resource and cost review](docs/final_resource_and_cost_review.md) | Infrastructure sizing and estimated costs |

## Author and license

[DevelopedBy-Siva](https://github.com/DevelopedBy-Siva)
