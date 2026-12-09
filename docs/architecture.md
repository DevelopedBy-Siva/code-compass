# Architecture

Code Compass supports a monolithic runtime (`INFERENCE_MODE=local`) and a split CPU/GPU runtime (`INFERENCE_MODE=sagemaker` for AWS or `INFERENCE_MODE=http` for local two-process development). The split path keeps repository orchestration, Qdrant, Redis caching, BM25/path retrieval, and Bedrock calls in a torch-free CPU FastAPI service (`server_app:app`), while `inference_app:app` serves Qwen3 embedding and reranking on one GPU.

```text
Browser
  -> React on Vercel
  -> Vercel API proxy (ui/api/proxy.js, server-side X-Proxy-Secret)
  -> AWS Application Load Balancer (HTTPS / ACM on port 443)
  -> ECS Fargate / FastAPI CPU orchestration (single task, port 8000, --workers 1)
       -> Redis Cloud (rediss:// TLS cache & job state)
       -> Qdrant Cloud (repository chunks, vectors, and cache generations)
       -> SageMaker ml.g5.xlarge endpoint or local HTTP GPU service (inference_app:app)
            └── Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B
       -> Amazon Bedrock (rewrite and answer generation)
```

`INFERENCE_MODE` selects the inference backend:
- `local`: in-process `EmbeddingGenerator` and `HybridSearchEngine` reranker (default for local single-process runs and evaluations).
- `http`: CPU `SageMakerInferenceClient` sends `/invocations` JSON requests over pooled `httpx` to `INFERENCE_SERVICE_URL` (for separate native CPU and GPU Python processes).
- `sagemaker`: CPU `SageMakerInferenceClient` invokes `SAGEMAKER_INFERENCE_ENDPOINT_NAME` via `sagemaker-runtime`.

Container builds select `SERVICE=cpu` (torch-free `requirements-cpu.txt` + `server_app:app`), `SERVICE=inference` (`requirements-inference.txt` + `inference_app:app`, without orchestration modules), or `SERVICE=legacy` (monolithic SageMaker rollback image).

## Security & Single-Task Boundaries

- **Server-to-server proxy authentication**: Vercel's `ui/api/proxy.js` attaches `X-Proxy-Secret` from a server-side environment variable (`PROXY_SHARED_SECRET`), stripping any client-supplied auth headers. ECS FastAPI rejects protected `/api/*` and `/invocations` requests without a matching secret (failing closed in `APP_ENV=production` with `INFERENCE_MODE=sagemaker`), while leaving `/api/health` and `/ping` open for ALB and container health checks.
- **Network isolation without a NAT Gateway**: The ALB sits in public subnets across two Availability Zones (HTTPS port 443 only). The ECS Fargate task runs in a public subnet with `assignPublicIp: ENABLED` for outbound GitHub, Qdrant Cloud, Redis Cloud, and AWS API egress, while its security group restricts inbound traffic strictly to port 8000 from the ALB security group.
- **Single-task deployment safety**: Repository metadata, active sessions, in-memory chunk stores, `FastBM25Index`, `_RepoPathIndex`, and background indexing threads are process-local (`--workers 1`). ECS uses `DesiredCount: 1` with `minimumHealthyPercent: 0` and `maximumPercent: 100` so old tasks drain (`SIGTERM`, `stopTimeout: 45`) before a replacement starts, preventing concurrent indexing across two tasks during rollouts.

## Indexing

`POST /api/repos/index` resolves the remote branch and commit SHA (`RepoFetcher.resolve_remote_revision`), checks Qdrant's authoritative committed generation (assisted by Redis `repo_metadata`), and either reuses the unchanged compatible index, prevents duplicate in-flight jobs, or schedules an incremental or full build on a bounded `ThreadPoolExecutor` (`MAX_CONCURRENT_INDEX_JOBS`). During incremental updates, `RepoFetcher.get_changed_files` computes added, modified, deleted, and renamed paths (falling back to SHA-256 file manifests when Git diff is unavailable), parses only changed files, and reuses existing Qdrant vectors for unchanged `chunk_hash` values while staging all points under a new `cache_generation` (`cache_ready=False`). `QdrantVectorStore.activate_repository_generation` validates point count completeness before publishing the new generation and removing older generations. A failed update cleans up the staged generation and preserves the prior committed generation.

## Query & Caching

`answer_question` resolves conversational follow-ups and captures a consistent generation snapshot (`repo_chunks`, `cache_generation`, `FastBM25Index`, `_RepoPathIndex`) so concurrent queries never mix generations during updates. When `REDIS_URL` is configured, `RedisCache` provides bounded, versioned, fail-open caching over `redis://` (local Docker) or `rediss://` (managed Redis Cloud with TLS certificate verification, hostname checks, username/password auth, and connection pooling):
- **Retrieval results**: keyed by repository, branch, commit SHA, active `cache_generation`, repo invalidation epoch, query/history, retrieval parameters, and model versions. Hits bypass embedding, Qdrant, BM25, path scoring, and reranking while preserving source paths, line ranges, scores, and citation metadata.
- **Query embeddings**: keyed by prepared query text, instruction, embedding dimension, and model identity/revision.
- **Repository metadata & temporary job state**: tracks committed metadata (never marking failed/incomplete indexes as ready) and per-job progress, recovering from stale job state left by a restarted worker.

On retrieval cache misses, `answer_question` embeds the retrieval query (using the query embedding cache when available) and executes generation-scoped Qdrant dense vector search concurrently with `FastBM25Index` and `_RepoPathIndex` scoring, followed by RRF merge, reranking, and `GenerationContextBuilder` prompt generation. If Redis is unavailable or times out, operations fall back transparently to uncached execution.

## GPU Concurrency & Boundaries

- `inference_app:app` protects GPU execution with a `BoundedSemaphore(GPU_MAX_CONCURRENT_REQUESTS)` (default `1`, max `4`) fronted by a bounded priority queue (`_InferenceGate`, capped at `GPU_MAX_QUEUED_REQUESTS`, timeout `GPU_QUEUE_WAIT_SECONDS`). Interactive requests (`metadata`, `embed_text`, `score_relevance_batch`) preempt queued batch indexing (`embed_batch`) so background indexing does not starve interactive queries.
- Overflow or queue timeouts return HTTP `503` with `Retry-After: 1`; `SageMakerInferenceClient` performs bounded exponential-backoff retries on transient 503/connection errors and clamps inputs to `200,000` characters (well beyond the 8,192-token model limit) to prevent HTTP `413` errors on dense files.

See [deployment and operations](deployment.md) for configuration, cost estimates, and deployment workflows, and [performance](performance.md) for measured A100 benchmarks.
