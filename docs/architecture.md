# Architecture

Code Compass supports both the existing monolithic runtime and a split CPU/GPU runtime. The split path keeps repository orchestration, Qdrant, BM25, and Bedrock calls in a CPU FastAPI service, while a SageMaker endpoint serves embeddings and reranking on one GPU.

```text
Browser
  -> React on Vercel
  -> Vercel API adapter (OIDC credentials, SigV4)
  -> API Gateway (AWS_IAM; private integration)
  -> ECS Fargate / FastAPI orchestration
       -> Qdrant (repository chunks and vectors)
       -> SageMaker GPU endpoint (embedding + reranking)
       -> Bedrock (rewrite and answer generation)
```

The code path is selected with `INFERENCE_MODE=sagemaker` and `SAGEMAKER_INFERENCE_ENDPOINT_NAME`. The default `INFERENCE_MODE=local` preserves local development and evaluation. `SERVICE=cpu` builds the torch-free orchestration image; `SERVICE=inference` builds the GPU image with `inference_app:app`; the default `SERVICE=legacy` remains the current monolithic SageMaker image. The Vercel adapter switches to the IAM-signed API Gateway path only when `CODE_COMPASS_API_URL` is configured, so the existing direct SageMaker route remains available for rollback.

The split runtime and request contract are implemented, but no ECS, API Gateway, or new SageMaker resources have been provisioned. The current deployment remains the legacy monolithic endpoint until the new resources, production GPU, IAM policies, and smoke tests are validated.

## Indexing

`POST /api/repos/index` creates or reuses process-local repository metadata and schedules work through FastAPI `BackgroundTasks`. The indexer clones a public GitHub repository, parses supported files into symbol-aware chunks, embeds them in batches, and writes a new Qdrant generation. It activates the generation only after the write succeeds, then hydrates the in-memory chunk list and BM25 index. A failed replacement leaves the previous Qdrant generation available.

## Query

The API resolves conversational context, obtains the standalone-query embedding from the configured inference backend, and combines dense Qdrant results with BM25, path, and intent signals. Reciprocal Rank Fusion merges candidates before the configured reranker scores them. Evidence selection builds a bounded prompt for Bedrock; citation references are checked against the selected sources before the response is returned.

## State and design boundaries

- Qdrant is persistent storage for vectors, chunks, and repository cache generations.
- Sessions, repository IDs, indexing progress, locks, chunk lists, and BM25 indexes are process-local. The reference deployment therefore uses one backend worker; a restart loses active sessions and jobs.
- Indexing is an in-process background task, not a durable queue. It can be interrupted by process or instance failure.
- The browser's session ID scopes requests but is not user authentication.
- The GPU inference service has a simple bounded semaphore (one concurrent request by default) and rejects overflow with HTTP 503; it does not implement a custom scheduler.
- API Gateway IAM authentication and the Fargate private integration are deployment requirements, not resources created by this repository yet.
- Redis caching and durable asynchronous/incremental indexing are not implemented.
- Only public GitHub repositories are supported. The indexer uses bounded file sizes and ignored-directory rules; repository-wide size quotas and a durable job owner are not implemented.

See [deployment and operations](deployment.md) for the service boundary and [evaluation](evaluation.md) for the pinned corpus and reproducibility controls.
