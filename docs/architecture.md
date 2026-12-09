# Architecture

Code Compass supports a monolithic runtime (`INFERENCE_MODE=local`) and a split CPU/GPU runtime (`INFERENCE_MODE=sagemaker` for AWS or `INFERENCE_MODE=http` for local two-process development). The split path keeps repository orchestration, Qdrant, BM25/path retrieval, and Bedrock calls in a torch-free CPU FastAPI service (`server_app:app`), while `inference_app:app` serves Qwen3 embedding and reranking on one GPU.

```text
Browser
  -> React on Vercel
  -> Vercel API adapter (OIDC credentials, SigV4)
  -> API Gateway (AWS_IAM; private integration)
  -> ECS Fargate / FastAPI orchestration (server_app:app)
       -> Qdrant (repository chunks and vectors)
       -> SageMaker GPU endpoint or local HTTP GPU service (inference_app:app)
            └── Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B
       -> Amazon Bedrock (rewrite and answer generation)
```

`INFERENCE_MODE` selects the inference backend:
- `local`: in-process `EmbeddingGenerator` and `HybridSearchEngine` reranker (default for local single-process runs and evaluations).
- `http`: CPU `SageMakerInferenceClient` sends `/invocations` JSON requests over pooled `httpx` to `INFERENCE_SERVICE_URL` (for separate native CPU and GPU Python processes).
- `sagemaker`: CPU `SageMakerInferenceClient` invokes `SAGEMAKER_INFERENCE_ENDPOINT_NAME` via `sagemaker-runtime`.

Container builds select `SERVICE=cpu` (torch-free `requirements-cpu.txt` + `server_app:app`), `SERVICE=inference` (`inference_app:app`), or default `SERVICE=legacy` (monolithic SageMaker rollback image). The Vercel adapter switches to the IAM-signed API Gateway path only when `CODE_COMPASS_API_URL` is configured, keeping the legacy direct SageMaker route intact for rollback.

## Indexing

`POST /api/repos/index` reuses cached Qdrant generations by default or schedules `_index_repository` via FastAPI `BackgroundTasks`. The indexer performs a shallow `git clone` (`RepoFetcher`), prunes ignored directories via `os.walk`, parses supported files with Tree-sitter (`CodeParser`) into symbol-aware chunks, and streams 256-chunk length-sorted windows through `embedder.embed_batch` and `QdrantVectorStore.add_embeddings`. It activates the new Qdrant generation only after all windows succeed, then builds the in-memory `FastBM25Index` and `_RepoPathIndex` (`HybridSearchEngine` / `CodebaseRAGSystem`). A failed re-index cleans up the staged generation and preserves any prior cached generation.

## Query

`answer_question` resolves conversational follow-ups, embeds the retrieval query, and executes Qdrant dense vector search concurrently with the CPU-side `FastBM25Index` and precomputed `_RepoPathIndex` scoring. Candidates are deduplicated per file and translation family, merged via Reciprocal Rank Fusion plus supporting path scores, and reranked using length-sorted token-budgeted batches (`last_token_logits` or rollback `full_logits`). Evidence selection constructs bounded prompts via `GenerationContextBuilder` for Amazon Bedrock and validates inline `[n]` citations against selected sources.

## GPU Concurrency & Boundaries

- `inference_app:app` protects GPU execution with a `BoundedSemaphore(GPU_MAX_CONCURRENT_REQUESTS)` (default `1`, max `4`) fronted by a bounded priority queue (`_InferenceGate`, capped at `GPU_MAX_QUEUED_REQUESTS`, timeout `GPU_QUEUE_WAIT_SECONDS`). Interactive requests (`metadata`, `embed_text`, `score_relevance_batch`) preempt queued batch indexing (`embed_batch`) so background indexing does not starve interactive queries.
- Overflow or queue timeouts return HTTP `503` with `Retry-After: 1`; `SageMakerInferenceClient` performs bounded exponential-backoff retries on transient 503/connection errors and clamps inputs to `200,000` characters (well beyond the 8,192-token model limit) to prevent HTTP `413` errors on dense files.
- Qdrant stores persistent vectors, chunks, and cache generations; session metadata, job locks, `FastBM25Index`, and `_RepoPathIndex` remain process-local (`--workers 1`).
- Redis caching, durable asynchronous/incremental indexing, and ECS/API Gateway provisioning remain out of scope for the current GPU milestone and are left for subsequent infrastructure work.

See [deployment and operations](deployment.md) for configuration and [performance](performance.md) for measured A100 benchmarks.
