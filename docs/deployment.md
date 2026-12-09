# Deployment & Operations Guide

This document covers API usage, runtime configuration, the SageMaker serving contract, AWS resources and IAM, deployment workflows, and operational constraints. See [architecture](architecture.md) for indexing/query flows and [evaluation](evaluation.md) for corpus pins, quality metrics, and reproduction commands.

## API

All repository operations are scoped by an `X-Session-Id` header.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/repos/index` | Reuse an unchanged index or asynchronously run full/incremental indexing |
| `GET` | `/api/repos` | List repositories for the current session |
| `GET` | `/api/repos/{repo_id}` | Read indexing status and metadata |
| `GET` | `/api/jobs/{job_id}` | Read asynchronous indexing job status and reuse counts |
| `GET` | `/api/metrics/cache` | Read Redis cache hit/miss/error metrics |
| `POST` | `/api/query` | Ask a grounded question about an indexed repository |
| `POST` | `/api/session/end` | Clear session state; persistent vectors remain cached |

Index a repository, reusing its cache by default:

```bash
curl -X POST http://localhost:8000/api/repos/index \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: code-compass-demo-session' \
  -d '{
    "github_url": "https://github.com/fastapi/fastapi",
    "reindex": false
  }'
```

Set `reindex` to `true` to build and atomically activate a replacement generation.

Query the completed index:

```bash
curl -X POST http://localhost:8000/api/query \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: code-compass-demo-session' \
  -d '{
    "repo_id": 1,
    "question": "Where is request validation handled?",
    "top_k": 8,
    "history": []
  }'
```

## Runtime configuration

| Variable | Default | Purpose |
|---|---|---|
| `AWS_REGION` | `us-east-1` fallback | Amazon Bedrock region |
| `APP_ENV` | `local` | Runtime environment label |
| `LOG_LEVEL` | `INFO` | Application log level; dependency and Uvicorn access noise remains suppressed |
| `ENABLE_PROFILING` | `false` | Retain detailed timing data in process without emitting it to CloudWatch |
| `PORT` | `8080` | Direct container/listener port |
| `BEDROCK_MODEL_ID` | `qwen.qwen3-coder-next` | Bedrock model or inference profile |
| `INFERENCE_MODE` | `local` | `local` (in-process), `http` (separate local GPU process), or `sagemaker` |
| `INFERENCE_SERVICE_URL` | none | HTTP base URL for `inference_app` when `INFERENCE_MODE=http` |
| `SAGEMAKER_INFERENCE_ENDPOINT_NAME` | none | Private embedding/reranking endpoint used when `INFERENCE_MODE=sagemaker` |
| `QDRANT_URL` | required | Qdrant REST endpoint |
| `QDRANT_API_KEY` | none | Cloud key; omit only for an unsecured local instance |
| `QDRANT_API_KEY_SECRET_ARN` | none | Preferred AWS key source when direct key is absent |
| `QDRANT_COLLECTION` | versioned default | Application collection override |
| `QDRANT_EVAL_COLLECTION` | `code_compass_eval_qwen3_embedding_0_6b_last_token_cache_v2` | Isolated evaluation collection; must differ from production |
| `QDRANT_UPSERT_BATCH_SIZE` | `64` | Indexing batch size |
| `QDRANT_TIMEOUT_SECONDS` | `60` | Client request timeout |
| `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated allowed origins |
| `SESSION_TTL_MINUTES` | `120` | Session lifetime |
| `REPO_CACHE_DIR` | `/opt/ml/codecompass/repos` | Writable clone directory |
| `EMBEDDING_MODEL_ID` | `Qwen/Qwen3-Embedding-0.6B` | Local embedding model |
| `QWEN_EMBEDDING_BATCH_SIZE` | `8` | Embedding batch size |
| `QWEN_EMBEDDING_MAX_BATCH_TOKENS` | `16384` | Max estimated tokens per length-sorted embedding batch |
| `RERANKER_MODEL_ID` | `Qwen/Qwen3-Reranker-0.6B` | Local reranking model |
| `RERANKER_LOGITS_MODE` | `full_logits` | Safe default; `last_token_logits` is validated on A100 pending A10G check |
| `RAG_RERANK_BATCH_SIZE` | `4` | Reranker batch size (`8` validated on A100 with `last_token_logits`) |
| `RAG_RERANK_MAX_BATCH_TOKENS` | `16384` | Max estimated tokens per length-sorted reranker batch |
| `GPU_MAX_CONCURRENT_REQUESTS` | `1` | Inference endpoint active GPU slot cap (1–4) |
| `GPU_MAX_QUEUED_REQUESTS` | `32` | Max waiting requests in `_InferenceGate` before 503 backpressure |
| `GPU_QUEUE_WAIT_SECONDS` | `15.0` | Queue wait timeout before returning HTTP 503 |
| `REQUIRE_CUDA` | deployment `1`, local `0` | Require CUDA at startup |
| `RAG_FINAL_SOURCE_LIMIT` | request `top_k` | Maximum sources sent to generation |
| `RAG_SEARCH_MULTIPLIER` | `4` | Candidate depth for shallow questions |
| `RAG_DEEP_SEARCH_MULTIPLIER` | `8` | Candidate depth for implementation questions |
| `MAX_CONCURRENT_INDEX_JOBS` | `2` | Bounded background indexing worker pool size |
| `REDIS_URL` | none | Redis connection URL (e.g. `redis://127.0.0.1:6379/0`); disabled when unset |
| `REDIS_KEY_PREFIX` | `cc:v2` | Versioned Redis key prefix |
| `REDIS_CONNECT_TIMEOUT_SECONDS` | `1.0` | Redis TCP connect timeout |
| `REDIS_OPERATION_TIMEOUT_SECONDS` | `1.0` | Redis socket operation timeout |
| `REDIS_QUERY_EMBEDDING_TTL_SECONDS` | `86400` | TTL for cached query embeddings |
| `REDIS_RETRIEVAL_TTL_SECONDS` | `1800` | TTL for cached retrieval results |
| `REDIS_REPO_METADATA_TTL_SECONDS` | `3600` | TTL for cached repository metadata |
| `REDIS_JOB_TTL_SECONDS` | `3600` | TTL for temporary indexing job state |
| `REDIS_MAX_VALUE_BYTES` | `1048576` | Per-entry byte limit for Redis cache writes |
| `GIT_CLONE_TIMEOUT_SECONDS` | `120` | Timeout for Git clone/fetch/diff subprocesses |
| `MAX_REPO_FILES` | `25000` | Maximum source files indexed per repository |
| `MAX_REPO_TOTAL_BYTES` | `250000000` | Maximum total source bytes indexed per repository |
| `RATE_LIMIT_QUERY_PER_MINUTE` | `120` | Per-session `/api/query` requests per minute (`0` disables) |
| `RATE_LIMIT_INDEX_PER_MINUTE` | `30` | Per-session `/api/repos/index` requests per minute (`0` disables) |
| `METRICS_API_TOKEN` | none | Token required in `X-Metrics-Token` for `/api/metrics/cache`; endpoint disabled when `APP_ENV!=local` and unset |
| `INFERENCE_SHARED_SECRET` | none | Optional `X-Inference-Token` shared secret enforced on `inference_app` `/invocations` |

## Current legacy deployment path

```text
Browser
  │ HTTPS
  ▼
Vercel (React static site + same-origin serverless API adapter)
  │ Vercel OIDC → short-lived AWS credentials
  ▼
SageMaker Runtime InvokeEndpoint API
  │ POST /invocations on port 8080
  ▼
SageMaker real-time endpoint (one GPU instance, one FastAPI worker)
  ├── Qwen3 embedding + reranker models baked into the ECR image
  ├── Qdrant Cloud ── persistent vectors and repository cache
  ├── Amazon Bedrock ── grounded answer generation
  └── CloudWatch Logs ── container and endpoint logs

GitHub Actions (OIDC) ── build/test ──► ECR ──► SageMaker deployment
```

SageMaker endpoints are AWS APIs, not public general-purpose web servers. `ui/api/proxy.js` maps browser REST calls to `/invocations`, uses Vercel OIDC, and never sends AWS credentials to the browser. Direct `/api/*` routes remain available locally.

The container listens on `0.0.0.0:8080`, responds to `/ping`, accepts `/invocations`, handles SageMaker's `serve` argument, and exits cleanly on `SIGTERM`. It reports healthy only after both local models and Qdrant are ready.

## Split CPU/GPU runtime

The application code supports a CPU orchestration image and a separate model-only SageMaker image:

```text
Browser -> Vercel adapter (SigV4) -> API Gateway (AWS_IAM)
       -> private VPC Link / load balancer -> ECS Fargate CPU API
       -> SageMaker Runtime InvokeEndpoint -> single-GPU inference service
       -> Qdrant + Bedrock
```

`ui/api/proxy.js` uses `CODE_COMPASS_API_URL` for the SigV4-signed API Gateway path. Without it, the adapter continues using the existing direct SageMaker invocation as a rollback path. The ECS task role must be allowed to invoke only the dedicated SageMaker inference endpoint; the Vercel role needs `execute-api:Invoke` on the API Gateway route. Keep the CPU service private behind API Gateway and a private load-balancer integration.

Build the images separately with `SERVICE=cpu ./scripts/build.sh` and `SERVICE=inference ./scripts/build.sh`. The default `SERVICE=legacy` preserves the old full application image. The CPU image installs `requirements-cpu.txt` and does not include PyTorch or Transformers; the GPU image uses `inference_app:app`, exposes `/ping` and `/invocations`, and accepts only metadata, embedding, and reranking actions. The inference service defaults to one active GPU request (`GPU_MAX_CONCURRENT_REQUESTS=1`), queues bursts in a bounded priority queue (`GPU_MAX_QUEUED_REQUESTS=32`), and rejects overflow with HTTP 503.

For local split-process development without Docker (e.g., on an HPC GPU node):

```bash
# Terminal 1: GPU inference service
cd server
PORT=8081 RERANKER_LOGITS_MODE=last_token_logits RAG_RERANK_BATCH_SIZE=8 QWEN_EMBEDDING_BATCH_SIZE=16 \
  python -m uvicorn inference_app:app --host 127.0.0.1 --port 8081 --workers 1

# Terminal 2: CPU orchestration service
cd server
PORT=8000 INFERENCE_MODE=http INFERENCE_SERVICE_URL=http://127.0.0.1:8081 \
  RAG_RERANK_BATCH_SIZE=8 QWEN_EMBEDDING_BATCH_SIZE=16 \
  python -m uvicorn server_app:app --host 127.0.0.1 --port 8000 --workers 1
```

The inference endpoint can be created or updated independently, preserving the legacy endpoint:

```bash
SERVICE=inference ./scripts/build.sh
SERVICE=inference ./scripts/push.sh
SERVICE=inference ./scripts/deploy.sh
./scripts/test-inference-endpoint.sh
```

Set `ECR_INFERENCE_REPOSITORY`, `SAGEMAKER_INFERENCE_ENDPOINT_NAME`, `SAGEMAKER_EXECUTION_ROLE_ARN`, and `SAGEMAKER_INSTANCE_TYPE` as needed. The inference deploy path enforces exactly one GPU instance and defaults to `REQUIRE_CUDA=1`; do not promote it until the target GPU has passed memory, latency, quality, concurrency, and smoke validation. `SERVICE=cpu` can build and push the orchestration image, but ECS service and API Gateway infrastructure deployment is not yet automated.

The split image and API contract have local tests and A100 split-process HTTP CUDA validation (with `INFERENCE_SHARED_SECRET`, candidate batch settings, incremental indexing, and fail-open behavior), but container parity, deployment automation, and ECS/API Gateway/ElastiCache infrastructure are not yet provisioned. Before promoting candidate inference settings (`RERANKER_LOGITS_MODE=last_token_logits`, `RAG_RERANK_BATCH_SIZE=8`, `QWEN_EMBEDDING_BATCH_SIZE=16`) to production, validate on the target `ml.g5.xlarge` (A10G 24 GB) GPU: peak VRAM with >=20% headroom, latency P50/P95/P99, retrieval quality, concurrent bursts (`GPU_MAX_CONCURRENT_REQUESTS=1`), live ElastiCache Redis caching/invalidation, and Bedrock end-to-end smoke checks. Keep production traffic on the existing rollback defaults until target-GPU validation passes.

## Required AWS resources

- An ECR repository; `scripts/push.sh` creates it with scan-on-push if missing.
- A SageMaker execution role trusted by `sagemaker.amazonaws.com`.
- Real-time endpoint quota for the selected GPU instance. Scripts default to one `ml.g5.xlarge`; confirm regional memory and quota.
- Bedrock access to `BEDROCK_MODEL_ID` in the same region.
- A reachable Qdrant Cloud cluster and API key. The workflow reads `QDRANT_API_KEY` from a GitHub environment secret; `QDRANT_API_KEY_SECRET_ARN` offers stronger handling.
- GitHub and Vercel OIDC identity providers with narrowly scoped roles.

### SageMaker execution role

For the legacy monolithic endpoint, the runtime role needs:

- ECR pull: `ecr:GetAuthorizationToken`, `ecr:BatchCheckLayerAvailability`, `ecr:GetDownloadUrlForLayer`, and `ecr:BatchGetImage`;
- logging: `logs:CreateLogGroup`, `logs:CreateLogStream`, `logs:PutLogEvents`, `logs:DescribeLogStreams`, and `cloudwatch:PutMetricData`;
- generation: `bedrock:InvokeModel` on the chosen model or inference-profile ARN;
- optional secret loading: `secretsmanager:GetSecretValue` on the Qdrant secret ARN.

For the split inference endpoint, the SageMaker role needs only ECR image pull and CloudWatch logging permissions. The CPU ECS task role needs `sagemaker:InvokeEndpoint` scoped to the dedicated inference endpoint, `bedrock:InvokeModel` for the configured model, and optional `secretsmanager:GetSecretValue` for the Qdrant key.

### GitHub deployment role

The CI role needs the ECR push actions `ecr:GetAuthorizationToken`, `ecr:CreateRepository`, `ecr:DescribeRepositories`, `ecr:BatchCheckLayerAvailability`, `ecr:InitiateLayerUpload`, `ecr:UploadLayerPart`, `ecr:CompleteLayerUpload`, and `ecr:PutImage`; SageMaker create, describe, update, and delete permissions for models, endpoint configurations, and the endpoint; and `iam:PassRole` restricted to the execution role with `iam:PassedToService = sagemaker.amazonaws.com`.

Restrict the GitHub OIDC `sub` claim to this repository, `main`, and the protected production environment.

### Vercel runtime role

For the legacy path, the role needs `sagemaker:InvokeEndpoint` on the current monolithic endpoint. For the split path, it instead needs `execute-api:Invoke` scoped to the API Gateway route; the ECS task role, not Vercel, invokes SageMaker. Restrict the OIDC trust policy to the production Vercel project and environment.

## Deploy from a workstation

### Prerequisites

Install Docker, AWS CLI v2, `jq`, and `openssl`, and configure AWS credentials authorized for ECR and SageMaker.

### Environment variables

Load `AWS_REGION`, `ECR_REPOSITORY`, `SAGEMAKER_ENDPOINT_NAME`, `SAGEMAKER_EXECUTION_ROLE_ARN`, `QDRANT_URL`, and `CORS_ORIGINS` into the current shell. Provide either `QDRANT_API_KEY_SECRET_ARN` or `QDRANT_API_KEY`. `SAGEMAKER_INSTANCE_TYPE` defaults to `ml.g5.xlarge`; the remaining runtime options are documented in [Runtime configuration](#runtime-configuration).

### Deploy

```bash
./scripts/test-local-sagemaker.sh
./scripts/push.sh
./scripts/deploy.sh
```

`test-local-sagemaker.sh` builds the production image, runs it as the non-root production user on port 8080 with SageMaker-style writable mounts, polls the real `GET /ping` status until it receives `200`, then checks `/api/health` and `/invocations`. It prints logs and fails on startup errors.

`build.sh` targets Linux/amd64 and preloads both Hugging Face snapshots. `PRELOAD_MODELS=0` produces a faster development build that needs outbound Hugging Face access at startup and is not recommended for production. `push.sh` authenticates, tags, and pushes to ECR. `deploy.sh` hashes the image and environment into immutable model/config names, updates the stable endpoint only when necessary, waits for `InService`, and recreates a `Failed` endpoint.

The Dockerfile deliberately uses the official PyTorch CUDA runtime as a single stage. A Python builder stage would retain another copy of several gigabytes of CUDA/PyTorch wheels without shrinking the runtime layer. Baking both 0.6B models trades ECR storage and build time for predictable, network-independent startup. Runtime code is copied last for layer caching, caches are removed, and the service runs as a non-root user with only Git retained for cloning.

Old models and endpoint configurations are retained for rollback; delete unused versions periodically after validating a deployment.

## GitHub Actions CI/CD

`.github/workflows/deploy-sagemaker.yml` runs backend tests, the frontend build, API-adapter syntax checks, and container-parity validation on every push and pull request. Production deployment is manual: dispatch the workflow from `main`, set `deploy` to `true`, and pass the protected `production` environment. The ECR push, SageMaker update, and smoke test run only after CI/parity succeed. Deployment jobs request `id-token: write` and use GitHub OIDC; no AWS access keys are stored.

Create a protected GitHub environment named `production` with these secrets:

| Secret | Purpose |
|---|---|
| `AWS_GITHUB_ROLE_ARN` | OIDC deployment role |
| `AWS_REGION` | ECR, SageMaker, Secrets Manager, and Bedrock region |
| `ECR_REPOSITORY` | Backend repository name |
| `SAGEMAKER_ENDPOINT_NAME` | Stable endpoint name |
| `SAGEMAKER_EXECUTION_ROLE_ARN` | Runtime role passed to SageMaker |
| `SAGEMAKER_INSTANCE_TYPE` | Normally `ml.g5.xlarge` |
| `QDRANT_URL` | Qdrant Cloud HTTPS endpoint |
| `QDRANT_API_KEY` | Optional direct Qdrant key; use only when not using Secrets Manager |
| `QDRANT_API_KEY_SECRET_ARN` | Preferred Secrets Manager ARN for the Qdrant key |
| `CORS_ORIGINS` | Production Vercel origin |
| `BEDROCK_MODEL_ID` | Bedrock model or inference profile |

All values use GitHub's `secrets` context. Environment protection and required reviewers are recommended.

The direct Qdrant key is convenient for a personal deployment, but places it in the SageMaker model's container environment. AWS advises against sensitive values in `CreateModel` environment fields. For shared or long-lived deployments, set `QDRANT_API_KEY_SECRET_ARN`; the container retrieves it on startup and the execution role must allow `secretsmanager:GetSecretValue` on that ARN.

For the legacy Vercel path, set `AWS_ROLE_ARN`, `SAGEMAKER_AWS_REGION`, and `SAGEMAKER_ENDPOINT_NAME`. For the split path, set `CODE_COMPASS_API_URL` to the HTTPS API Gateway `/invocations` URL, configure the same Vercel OIDC role for `execute-api:Invoke`, and set the ECS task role for SageMaker endpoint invocation. Enable OIDC and scope the trust policy to the production Vercel project. Leave `REACT_APP_API_URL` unset in production so the UI uses the same-origin adapter; set it to `http://localhost:8000` locally.

## Known Operational Constraints

- Only public GitHub repositories are supported.
- Repository metadata, active sessions, and lexical indexes are process-local (`--workers 1`).
- Indexing runs in a bounded in-process thread pool (`MAX_CONCURRENT_INDEX_JOBS`) and does not survive deployment or process restart; stale Redis job records are recovered on restart and prior committed Qdrant generations remain intact.
- Redis caching is fail-open and optional; if Redis is unavailable, queries execute uncached against Qdrant and in-process BM25/path indexes.
- Real-time invocations have a 60-second response window.
- Session IDs scope data but are not user authentication.
- FastAPI does not authenticate session IDs. The split path depends on API Gateway IAM (`AWS_IAM` authorizer), AWS WAF/throttling at API Gateway, private VPC Link / security groups (so ECS Fargate, ElastiCache Redis, and the inference service are never exposed publicly), TLS + AUTH on ElastiCache Redis (`rediss://`), Secrets Manager for `QDRANT_API_KEY`, and scoped IAM task/execution roles. Do not expose the Fargate service, Redis, or inference endpoint directly to the internet.
- GitHub cloning, Qdrant, and Bedrock require network egress.
- Large repositories take time to parse and embed.
- Both local models benefit substantially from CUDA acceleration.
- Model-based reranking is the largest retrieval-time cost.
- The system does not build a call graph or dependency graph.
- The Python dependency file is version-pinned but not hash-locked.
- Create React App contributes known transitive `npm audit` findings.
- A GPU endpoint accrues charges while it remains `InService`.
