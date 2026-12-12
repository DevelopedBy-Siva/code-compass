# Architecture

Code Compass supports a monolithic runtime (`INFERENCE_MODE=local`) and a split CPU/GPU runtime (`INFERENCE_MODE=sagemaker` for AWS or `INFERENCE_MODE=http` for local two-process development). The split path keeps repository orchestration, Qdrant, Redis caching, BM25/path retrieval, and Bedrock calls in a torch-free CPU FastAPI service (`server_app:app`), while `inference_app:app` serves Qwen3 embedding and reranking on one GPU.

```text
Browser
  -> React on Vercel Hobby (cle1)
  -> Vercel API proxy (ui/api/proxy.js, server-side X-Proxy-Secret, unbuffered SSE piping)
  -> Amazon CloudFront (HTTPS *.cloudfront.net, CachingDisabled, VPC Origin)
  -> Internal Application Load Balancer (HTTP :80 in private subnets)
  -> ECS Fargate Task (2 vCPU, 8 GB RAM, Linux x86-64, single task in public subnets)
       ├── FastAPI CPU orchestration (server_app:app, port 8000, --workers 1)
       ├── Dedicated EC2 Redis host (t4g.micro ARM64, authenticated TCP :6379, 256 MB LRU, no persistence)
       │     (sidecar 127.0.0.1:6379 retained via use_external_redis=false for Stage 1 / rollback)
       ├── Qdrant Cloud (repository chunks, vectors, and cache generations)
       ├── SageMaker ml.g5.xlarge endpoint or local HTTP GPU service (inference_app:app)
       │    └── Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B
       └── Amazon Bedrock (rewrite, Converse, and ConverseStream generation)
```

`INFERENCE_MODE` selects the inference backend:
- `local`: in-process `EmbeddingGenerator` and `HybridSearchEngine` reranker (default for local single-process runs and evaluations).
- `http`: CPU `SageMakerInferenceClient` sends `/invocations` JSON requests over pooled `httpx` to `INFERENCE_SERVICE_URL` (for separate native CPU and GPU Python processes).
- `sagemaker`: CPU `SageMakerInferenceClient` invokes `SAGEMAKER_INFERENCE_ENDPOINT_NAME` via `sagemaker-runtime`.

Container builds select `SERVICE=cpu` (torch-free `requirements-cpu.txt` + `server_app:app`), `SERVICE=inference` (`requirements-inference.txt` + `inference_app:app`, without orchestration modules), or `SERVICE=legacy` (monolithic SageMaker rollback image).

## Security & Single-Task Boundaries

- **Server-to-server proxy authentication**: Vercel Hobby (`ui/api/proxy.js`) attaches `X-Proxy-Secret` (`PROXY_SHARED_SECRET`) from server-side environment variables and strips any client-supplied auth headers before forwarding to `BACKEND_API_URL`. ECS FastAPI rejects protected `/api/*` and `/invocations` requests without a matching `X-Proxy-Secret` (failing closed in `APP_ENV=production` with `INFERENCE_MODE=sagemaker`), while leaving `/api/health` and `/ping` open for ALB and container health checks.
- **Network isolation without a NAT Gateway or custom domain**: CloudFront serves HTTPS (`*.cloudfront.net`) with caching disabled and forwards requests over a private CloudFront VPC Origin to an internal HTTP ALB (`port 80`) inside two private subnets (`172.31.48.0/24`, `172.31.49.0/24`). The ALB security group permits port `80` only from those private VPC-origin subnets (no public ALB IP). The ECS Fargate task runs in the default VPC's existing public subnets with `assignPublicIp: ENABLED` for outbound GitHub, Qdrant Cloud, and AWS API egress, while `EcsSecurityGroup` restricts inbound traffic strictly to port `8000` from `AlbSecurityGroup`.
- **Dedicated Redis EC2 isolation, security, and transport risk**: In Stage 2 (`use_external_redis = true`), Redis runs as an isolated Docker container (`public.ecr.aws/docker/library/redis:7.4.8-alpine` ARM64 digest) on a `t4g.micro` (1 GB RAM, 8 GB encrypted gp3, IMDSv2 required, SSM Session Manager only, no SSH). Inbound TCP `6379` is restricted strictly to `EcsSecurityGroup`, ECS outbound TCP `6379` is restricted strictly to the Redis security group, and `requirepass` is injected dynamically from Secrets Manager (`code-compass/prod/redis-url`). Traffic inside the AWS VPC between ECS and EC2 uses authenticated plaintext TCP (`redis://`) rather than mutually-authenticated TLS; residual risk is sniffing within the single-account private VPC (acceptable for ephemeral cache entries and non-authoritative job telemetry), while `RedisCache` preserves full TLS certificate and hostname verification for any external `rediss://` URL.
- **Single-task boundaries & horizontal scaling limits**: Moving Redis onto EC2 isolates cache memory and lifecycle from the CPU container (`--workers 1`), and lets CPU, GPU (`ml.g5.xlarge`), and cache tier be modified independently. However, horizontal scaling of ECS remains blocked because repository metadata, active sessions, in-memory chunk stores, `FastBM25Index`, `_RepoPathIndex`, and background indexing leases still live in process-local memory. ECS keeps `DesiredCount: 1` with `minimumHealthyPercent: 0` and `maximumPercent: 100`. Cache loss or eviction is safe because Qdrant Cloud (`cache_ready=True`, `cache_generation`, `source_revision`) remains authoritative.

## End-to-End Streaming & Citation Validation

- `POST /api/query/stream` emits UTF-8 Server-Sent Events (`status`, `sources`, `delta`, `done`, `error`) bridged asynchronously from Bedrock `ConverseStream` via a bounded `asyncio.Queue(maxsize=64)`, periodic `: heartbeat\n\n` keepalives, and immediate `threading.Event` upstream cancellation when `request.is_disconnected()` triggers or the client invokes `AbortController` (`Stop`).
- Any `reasoningContent` deltas or `<think>` / `<reasoning>` tag spans are stripped before emission.
- **Provisional stream vs validated completion**: `ui/api/proxy.js` pipes `response.body` chunks without calling `.text()`/`.json()`. `ui/src/App.js` renders streamed tokens as a provisional Markdown answer while withholding final clickable citations/snippets until the `done` event delivers the post-stream `_finalize_answer` + `_attach_citations` reconciled response (`repaired` flag + measured TTFT, actual token throughput, and validation duration). Cancelled or failed streams stay marked incomplete and are omitted from follow-up `history`. `POST /api/query` remains intact for synchronous regression and benchmark runs.

## Indexing

`POST /api/repos/index` resolves the remote branch and commit SHA (`RepoFetcher.resolve_remote_revision`), checks Qdrant's authoritative committed generation (assisted by Redis `repo_metadata`), and either reuses the unchanged compatible index, prevents duplicate in-flight jobs, or schedules an incremental or full build on a bounded `ThreadPoolExecutor` (`MAX_CONCURRENT_INDEX_JOBS`). During incremental updates, `RepoFetcher.get_changed_files` computes added, modified, deleted, and renamed paths (falling back to SHA-256 file manifests when Git diff is unavailable), parses only changed files, and reuses existing Qdrant vectors for unchanged `chunk_hash` values while staging all points under a new `cache_generation` (`cache_ready=False`). `QdrantVectorStore.activate_repository_generation` validates point count completeness before publishing the new generation and removing older generations. A failed update cleans up the staged generation and preserves the prior committed generation.

## Query & Caching

`answer_question` resolves conversational follow-ups and captures a consistent generation snapshot (`repo_chunks`, `cache_generation`, `FastBM25Index`, `_RepoPathIndex`) so concurrent queries never mix generations during updates. When `REDIS_URL` is configured, `RedisCache` provides bounded, versioned, fail-open caching over `redis://127.0.0.1:6379/0` (local Docker or ECS sidecar) as well as optional `rediss://` (TLS certificate + hostname verification preserved for external deployments):
- **Retrieval results**: keyed by repository, branch, commit SHA, active `cache_generation`, repo invalidation epoch, query/history, retrieval parameters, and model versions. Hits bypass embedding, Qdrant, BM25, path scoring, and reranking while preserving source paths, line ranges, scores, and citation metadata.
- **Query embeddings**: keyed by prepared query text, instruction, embedding dimension, and model identity/revision.
- **Repository metadata & temporary job state**: tracks committed metadata (never marking failed/incomplete indexes as ready) and per-job progress, recovering from stale job state left by a restarted worker. Cache eviction (`allkeys-lru`) or sidecar loss never compromises index correctness because Qdrant is always checked for committed state and active jobs are tracked in-process.

On retrieval cache misses, `answer_question` embeds the retrieval query (using the query embedding cache when available) and executes generation-scoped Qdrant dense vector search concurrently with `FastBM25Index` and `_RepoPathIndex` scoring, followed by RRF merge. For structural/deep-search intents, the strongest candidates can expand one hop through the revision-scoped code graph stored with the S3 index bundle and loaded in the bounded local snapshot cache. The combined pool then goes through the existing reranker and `GenerationContextBuilder`; graph links guide retrieval, while source chunks continue to support claims and citations. If Redis is unavailable or times out, operations fall back transparently to uncached execution (`Essential: false` on the Redis sidecar guarantees a Redis crash never terminates the FastAPI container).

See [graph-enhanced retrieval](graph_enhanced_retrieval.md) for the graph schema, limits, and relation-resolution coverage.

## GPU Concurrency & Boundaries

- `inference_app:app` protects GPU execution with a `BoundedSemaphore(GPU_MAX_CONCURRENT_REQUESTS)` (default `1`, max `4`) fronted by a bounded priority queue (`_InferenceGate`, capped at `GPU_MAX_QUEUED_REQUESTS`, timeout `GPU_QUEUE_WAIT_SECONDS`). Interactive requests (`metadata`, `embed_text`, `score_relevance_batch`) preempt queued batch indexing (`embed_batch`) so background indexing does not starve interactive queries.
- Overflow or queue timeouts return HTTP `503` with `Retry-After: 1`; `SageMakerInferenceClient` performs bounded exponential-backoff retries on transient 503/connection errors and clamps inputs to `200,000` characters (well beyond the 8,192-token model limit) to prevent HTTP `413` errors on dense files.

See [deployment and operations](deployment.md) for configuration, temporary cost estimates, and deployment/teardown workflows, and [performance](performance.md) for measured A100 benchmarks.
