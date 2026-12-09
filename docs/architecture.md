# Architecture

Code Compass supports a monolithic runtime (`INFERENCE_MODE=local`) and a split CPU/GPU runtime (`INFERENCE_MODE=sagemaker` for AWS or `INFERENCE_MODE=http` for local two-process development). The split path keeps repository orchestration, Qdrant, Redis caching, BM25/path retrieval, and Bedrock calls in a torch-free CPU FastAPI service (`server_app:app`), while `inference_app:app` serves Qwen3 embedding and reranking on one GPU.

```text
Browser
  -> React on Vercel Hobby (cle1)
  -> Vercel API proxy (ui/api/proxy.js, DEMO_ACCESS_PASSCODE cookie + X-Proxy-Secret)
  -> Amazon CloudFront (HTTPS *.cloudfront.net, CachingDisabled, VPC Origin)
  -> Internal Application Load Balancer (HTTP :80 in private subnets)
  -> ECS Fargate Task (2 vCPU, 8 GB RAM, Linux x86-64, single task in public subnets)
       ├── FastAPI CPU orchestration (server_app:app, port 8000, --workers 1)
       ├── Redis sidecar container (127.0.0.1:6379, 256 MB allkeys-lru, no persistence)
       ├── Qdrant Cloud (repository chunks, vectors, and cache generations)
       ├── SageMaker ml.g5.xlarge endpoint or local HTTP GPU service (inference_app:app)
       │    └── Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B
       └── Amazon Bedrock (rewrite and answer generation)
```

`INFERENCE_MODE` selects the inference backend:
- `local`: in-process `EmbeddingGenerator` and `HybridSearchEngine` reranker (default for local single-process runs and evaluations).
- `http`: CPU `SageMakerInferenceClient` sends `/invocations` JSON requests over pooled `httpx` to `INFERENCE_SERVICE_URL` (for separate native CPU and GPU Python processes).
- `sagemaker`: CPU `SageMakerInferenceClient` invokes `SAGEMAKER_INFERENCE_ENDPOINT_NAME` via `sagemaker-runtime`.

Container builds select `SERVICE=cpu` (torch-free `requirements-cpu.txt` + `server_app:app`), `SERVICE=inference` (`requirements-inference.txt` + `inference_app:app`, without orchestration modules), or `SERVICE=legacy` (monolithic SageMaker rollback image).

## Security & Single-Task Boundaries

- **Demo access gate & server-to-server proxy auth**: Vercel Hobby (`ui/api/proxy.js`) protects both the UI and API proxy using `DEMO_ACCESS_PASSCODE` (verified via SHA-256 constant-time comparison to issue a signed `HttpOnly` cookie) before attaching `X-Proxy-Secret` (`PROXY_SHARED_SECRET`) and stripping any client-supplied auth headers. ECS FastAPI rejects protected `/api/*` and `/invocations` requests without a matching `X-Proxy-Secret` (failing closed in `APP_ENV=production` with `INFERENCE_MODE=sagemaker`), while leaving `/api/health` and `/ping` open for ALB and container health checks.
- **Network isolation without a NAT Gateway or custom domain**: CloudFront serves HTTPS (`*.cloudfront.net`) with caching disabled and forwards requests over a private CloudFront VPC Origin to an internal HTTP ALB (`port 80`) inside two private subnets (`172.31.48.0/24`, `172.31.49.0/24`). The ALB security group permits port `80` only from those private VPC-origin subnets (no public ALB IP). The ECS Fargate task runs in the default VPC's existing public subnets with `assignPublicIp: ENABLED` for outbound GitHub, Qdrant Cloud, and AWS API egress, while `EcsSecurityGroup` restricts inbound traffic strictly to port `8000` from `AlbSecurityGroup`. The Redis sidecar binds strictly to `127.0.0.1:6379` inside the shared `awsvpc` task network with no ALB target or security group ingress.
- **Single-task deployment safety & sidecar cache loss**: Repository metadata, active sessions, in-memory chunk stores, `FastBM25Index`, `_RepoPathIndex`, and background indexing threads are process-local (`--workers 1`). ECS uses `DesiredCount: 1` with `minimumHealthyPercent: 0` and `maximumPercent: 100` so old tasks drain before a replacement starts. On task replacement, the ephemeral Redis sidecar cache is cleared; this is safe because Qdrant Cloud (`cache_ready=True`, `cache_generation`, `source_revision`) remains authoritative and in-process locks coordinate active jobs.

## Indexing

`POST /api/repos/index` resolves the remote branch and commit SHA (`RepoFetcher.resolve_remote_revision`), checks Qdrant's authoritative committed generation (assisted by Redis `repo_metadata`), and either reuses the unchanged compatible index, prevents duplicate in-flight jobs, or schedules an incremental or full build on a bounded `ThreadPoolExecutor` (`MAX_CONCURRENT_INDEX_JOBS`). During incremental updates, `RepoFetcher.get_changed_files` computes added, modified, deleted, and renamed paths (falling back to SHA-256 file manifests when Git diff is unavailable), parses only changed files, and reuses existing Qdrant vectors for unchanged `chunk_hash` values while staging all points under a new `cache_generation` (`cache_ready=False`). `QdrantVectorStore.activate_repository_generation` validates point count completeness before publishing the new generation and removing older generations. A failed update cleans up the staged generation and preserves the prior committed generation.

## Query & Caching

`answer_question` resolves conversational follow-ups and captures a consistent generation snapshot (`repo_chunks`, `cache_generation`, `FastBM25Index`, `_RepoPathIndex`) so concurrent queries never mix generations during updates. When `REDIS_URL` is configured, `RedisCache` provides bounded, versioned, fail-open caching over `redis://127.0.0.1:6379/0` (local Docker or ECS sidecar) as well as optional `rediss://` (TLS certificate + hostname verification preserved for external deployments):
- **Retrieval results**: keyed by repository, branch, commit SHA, active `cache_generation`, repo invalidation epoch, query/history, retrieval parameters, and model versions. Hits bypass embedding, Qdrant, BM25, path scoring, and reranking while preserving source paths, line ranges, scores, and citation metadata.
- **Query embeddings**: keyed by prepared query text, instruction, embedding dimension, and model identity/revision.
- **Repository metadata & temporary job state**: tracks committed metadata (never marking failed/incomplete indexes as ready) and per-job progress, recovering from stale job state left by a restarted worker. Cache eviction (`allkeys-lru`) or sidecar loss never compromises index correctness because Qdrant is always checked for committed state and active jobs are tracked in-process.

On retrieval cache misses, `answer_question` embeds the retrieval query (using the query embedding cache when available) and executes generation-scoped Qdrant dense vector search concurrently with `FastBM25Index` and `_RepoPathIndex` scoring, followed by RRF merge, reranking, and `GenerationContextBuilder` prompt generation. If Redis is unavailable or times out, operations fall back transparently to uncached execution (`Essential: false` on the Redis sidecar guarantees a Redis crash never terminates the FastAPI container).

## GPU Concurrency & Boundaries

- `inference_app:app` protects GPU execution with a `BoundedSemaphore(GPU_MAX_CONCURRENT_REQUESTS)` (default `1`, max `4`) fronted by a bounded priority queue (`_InferenceGate`, capped at `GPU_MAX_QUEUED_REQUESTS`, timeout `GPU_QUEUE_WAIT_SECONDS`). Interactive requests (`metadata`, `embed_text`, `score_relevance_batch`) preempt queued batch indexing (`embed_batch`) so background indexing does not starve interactive queries.
- Overflow or queue timeouts return HTTP `503` with `Retry-After: 1`; `SageMakerInferenceClient` performs bounded exponential-backoff retries on transient 503/connection errors and clamps inputs to `200,000` characters (well beyond the 8,192-token model limit) to prevent HTTP `413` errors on dense files.

See [deployment and operations](deployment.md) for configuration, temporary cost estimates, and deployment/teardown workflows, and [performance](performance.md) for measured A100 benchmarks.
