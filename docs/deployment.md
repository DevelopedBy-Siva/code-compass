# Deployment & Operations Guide

This document covers API usage, runtime configuration, the simplified temporary AWS + Vercel Hobby architecture (`us-east-2`), CloudFormation infrastructure, `v4` CI/CD workflows, short-lived cost estimates, and complete teardown procedures. See [architecture](architecture.md) for indexing/query flows and [evaluation](evaluation.md) for corpus pins, quality metrics, and reproduction commands.

## API

All protected repository and query operations require `X-Proxy-Secret` when `PROXY_SHARED_SECRET` is configured (enforced in production) and are scoped by `X-Session-Id` (or `session_id` query parameter on `/api/session/end`). Health endpoints (`/api/health`, `/ping`) remain unauthenticated for ALB and container health checks.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Container and ALB health check (`200` when ready, `503` during startup/shutdown) |
| `POST` | `/api/repos/index` | Reuse an unchanged index or asynchronously run full/incremental indexing |
| `GET` | `/api/repos` | List repositories for the current session |
| `GET` | `/api/repos/{repo_id}` | Read indexing status and metadata |
| `GET` | `/api/jobs/{job_id}` | Read asynchronous indexing job status and reuse counts |
| `GET` | `/api/metrics/cache` | Read Redis cache hit/miss/error metrics (requires `X-Metrics-Token` in production) |
| `POST` | `/api/query` | Ask a grounded question about an indexed repository |
| `POST` | `/api/session/end` | Clear session state; persistent vectors remain cached |

Local example:

```bash
curl -X POST http://localhost:8000/api/repos/index \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: code-compass-demo-session' \
  -d '{
    "github_url": "https://github.com/fastapi/fastapi",
    "reindex": false
  }'
```

## Runtime configuration

### Local Development (`server/.env`) vs ECS & SageMaker

| Variable | Local Default | ECS / SageMaker Production | Purpose |
|---|---|---|---|
| `APP_ENV` | `local` | `production` (ECS) | Runtime environment (`local` or `production`) |
| `LOG_LEVEL` | `INFO` | `INFO` | Application log level |
| `ENABLE_PROFILING` | `false` | `false` | Retain timing data in process without CloudWatch spam |
| `PORT` | `8080` | `8000` (ECS) / `8080` (SageMaker) | Container HTTP listener port |
| `GRACEFUL_SHUTDOWN_SECONDS` | `30` | `30` | Uvicorn SIGTERM graceful shutdown timeout |
| `AWS_REGION` | `us-east-2` | `us-east-2` | Deployment region (allowed by Organizations SCP) |
| `BEDROCK_REGION` | `us-east-2` | `us-east-2` | Optional Bedrock region override (defaults to `AWS_REGION`) |
| `BEDROCK_MODEL_ID` | `qwen.qwen3-coder-30b-a3b-v1:0` | `qwen.qwen3-coder-30b-a3b-v1:0` | Bedrock model active in `us-east-2` |
| `INFERENCE_MODE` | `local` | `sagemaker` (ECS) | `local`, `http`, or `sagemaker` |
| `INFERENCE_SERVICE_URL` | none | unset in ECS | HTTP URL when `INFERENCE_MODE=http` |
| `SAGEMAKER_INFERENCE_ENDPOINT_NAME` | none | `code-compass-inference` (ECS) | SageMaker endpoint name |
| `QDRANT_URL` | required | Qdrant Cloud URL | Qdrant REST endpoint |
| `QDRANT_API_KEY` | local key | Secrets Manager (`code-compass/prod/qdrant-api-key`) | Qdrant Cloud API key |
| `QDRANT_COLLECTION` | versioned v2 | `code_compass_qwen3_embedding_0_6b_last_token_cache_v2` | Application Qdrant collection |
| `CORS_ORIGINS` | `http://localhost:3000` | `https://<your-app>.vercel.app` | Allowed frontend origin |
| `REPO_CACHE_DIR` | `/tmp/codecompass-repos` | `/opt/codecompass/repos` (ECS) | Writable clone directory |
| `EMBEDDING_MODEL_ID` | `Qwen/Qwen3-Embedding-0.6B` | `Qwen/Qwen3-Embedding-0.6B` | Embedding model ID |
| `EMBEDDING_MODEL_REVISION` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | Pinned Hugging Face commit hash |
| `QWEN_EMBEDDING_BATCH_SIZE` | `8` | `16` (A100 candidate) | Embedding batch size |
| `QWEN_EMBEDDING_MAX_BATCH_TOKENS` | `16384` | `16384` | Embedding token budget per batch |
| `RERANKER_MODEL_ID` | `Qwen/Qwen3-Reranker-0.6B` | `Qwen/Qwen3-Reranker-0.6B` | Reranker model ID |
| `RERANKER_MODEL_REVISION` | `e61197ed45024b0ed8a2d74b80b4d909f1255473` | `e61197ed45024b0ed8a2d74b80b4d909f1255473` | Pinned Hugging Face commit hash |
| `RERANKER_LOGITS_MODE` | `full_logits` | `last_token_logits` (validate on A10G) | Reranker logits mode |
| `RAG_RERANK_BATCH_SIZE` | `4` | `8` (A100 candidate) | Reranker batch size |
| `RAG_RERANK_MAX_BATCH_TOKENS` | `16384` | `16384` | Reranker token budget per batch |
| `GPU_MAX_CONCURRENT_REQUESTS` | `1` | `1` (SageMaker) | Inference active GPU slot cap (1–4) |
| `GPU_MAX_QUEUED_REQUESTS` | `32` | `32` (SageMaker) | Queue depth before HTTP 503 backpressure |
| `GPU_QUEUE_WAIT_SECONDS` | `15.0` | `15.0` (SageMaker) | Queue wait timeout before HTTP 503 |
| `REQUIRE_CUDA` | `0` | `1` (SageMaker) | Require CUDA at inference startup |
| `MAX_CONCURRENT_INDEX_JOBS` | `2` | `2` (ECS) | Bounded background indexing pool size |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | `redis://127.0.0.1:6379/0` (ECS sidecar) | Redis URL (`rediss://` TLS verification preserved) |
| `REDIS_KEY_PREFIX` | `cc:v2` | `cc:v2` | Versioned Redis key prefix |
| `REDIS_MAX_CONNECTIONS` | `16` | `16` | Redis connection pool limit |
| `RATE_LIMIT_QUERY_PER_MINUTE` | `120` | `120` | Per-session `/api/query` limit |
| `RATE_LIMIT_INDEX_PER_MINUTE` | `30` | `30` | Per-session `/api/repos/index` limit |
| `RATE_LIMIT_GLOBAL_QUERY_PER_MINUTE` | `300` | `300` | Process-wide `/api/query` limit |
| `RATE_LIMIT_GLOBAL_INDEX_PER_MINUTE` | `60` | `60` | Process-wide `/api/repos/index` limit |
| `PROXY_SHARED_SECRET` | unset | Secrets Manager (`code-compass/prod/proxy-shared-secret`) | Required `X-Proxy-Secret` in production |
| `METRICS_API_TOKEN` | unset | Secrets Manager (`code-compass/prod/metrics-api-token`) | Required `X-Metrics-Token` for `/api/metrics/cache` |

## Production Architecture (`us-east-2`)

```text
Browser
  │ HTTPS
  ▼
Vercel Hobby (React SPA + ui/api/proxy.js in cle1, maxDuration=120, DEMO_ACCESS_PASSCODE gate)
  │ HTTPS (*.cloudfront.net) + X-Proxy-Secret
  ▼
Amazon CloudFront (CachingDisabled, AllViewerExceptHostHeader, OriginReadTimeout=120s, VPC Origin)
  │ HTTP :80 (PrivateLink/VPC Origin ENI inside PrivateSubnet1/PrivateSubnet2)
  ▼
Internal Application Load Balancer (private subnets, idle_timeout=120s)
  │ HTTP :8000 (ALB SG -> ECS SG only)
  ▼
ECS Fargate Task (1 task in public subnets, Linux/amd64, 2 vCPU, 8 GB RAM)
  ├── code-compass-api (FastAPI CPU, port 8000, --workers 1, Essential=true)
  └── redis sidecar (public.ecr.aws/docker/library/redis:7.4.8-alpine, 127.0.0.1:6379, 256MB allkeys-lru, Essential=false)
        ├── Qdrant Cloud (HTTPS :6333, authoritative indexes)
        ├── Amazon Bedrock (qwen.qwen3-coder-30b-a3b-v1:0 in us-east-2)
        ├── SageMaker Inference Endpoint (1x ml.g5.xlarge, Qwen3-Embedding-0.6B + Reranker)
        └── CloudWatch Logs (/ecs/code-compass-api)
```

### CloudFront VPC Origin, Private ALB & No-NAT Networking

- **Zero custom domain or ACM needed**: CloudFront serves a managed HTTPS certificate on `https://<distribution>.cloudfront.net` (`BackendApiUrl` stack output) and connects to the **internal HTTP ALB (`port 80`)** via `AWS::CloudFront::VpcOrigin`.
- **Two private subnets for internal ALB**: CloudFormation creates `PrivateSubnet1` (`172.31.48.0/24`) and `PrivateSubnet2` (`172.31.49.0/24`) with a dedicated `PrivateRouteTable` (local VPC route only, no IGW route) inside default VPC `vpc-055ec1a79925e409f`. `AlbSecurityGroup` permits port `80` only from those two private subnet CIDRs; the ALB has no public IPv4 addresses.
- **Caching & forwarding**: CloudFront uses AWS managed `CachingDisabled` (`4135ea2d-6df8-44a3-9df3-4b5a84be39ad`), AWS managed `AllViewerExceptHostHeader` (`b689b0a8-53d0-40ab-baf2-68738e2966ac`), `AllowedMethods` (`GET, HEAD, OPTIONS, PUT, PATCH, POST, DELETE`), `ViewerProtocolPolicy: https-only`, `ConnectionAttempts: 1`, and `OriginReadTimeout: 120` (within verified account quota `L-AECE9FA7 = 120s`).
- **No NAT Gateway**: The ECS Fargate task runs in the existing public subnets (`subnet-098ab2d13ff8c5d70`, `subnet-0d4371b686b526ad7`) with `assignPublicIp: ENABLED` for outbound GitHub, Qdrant Cloud, and AWS API egress, while `EcsSecurityGroup` restricts inbound port `8000` strictly to `AlbSecurityGroup`.

### Redis Sidecar & Task Replacement Behavior

- Both containers share the `awsvpc` task network namespace (`127.0.0.1:6379`). No Redis port is exposed in security groups or registered with the ALB.
- Redis runs with `--maxmemory 256mb --maxmemory-policy allkeys-lru --save "" --appendonly no` inside a `512 MB` container memory limit.
- `code-compass-api` declares `DependsOn: [{ ContainerName: redis, Condition: HEALTHY }]` so Redis (`redis-cli -h 127.0.0.1 -p 6379 ping`) becomes healthy before FastAPI starts. Because Redis has `Essential: false`, a subsequent Redis crash never kills the FastAPI task (`RedisCache` fails open).
- **After task replacement or cache eviction**: All Redis cache keys are cleared and repopulated lazily on demand. Qdrant Cloud remains authoritative (`cache_ready=True`, `cache_generation`, `source_revision`), and in-process `repo_lock` / `_active_jobs` coordinate active indexing jobs without relying on Redis.

## Vercel Hobby Configuration & Private Demo Access

1. Deploy `ui/` on Vercel Hobby (`Root Directory: ui`). Leave `REACT_APP_API_URL` **unset**.
2. `ui/vercel.json` sets `"regions": ["cle1"]` (Cleveland / `us-east-2` proximity) and `"maxDuration": 120` (ensure **Fluid Compute** is enabled in Vercel Project Settings -> Functions so Hobby functions support >60s up to 300s).
3. Set Vercel server-side Environment Variables (Production):
   - `BACKEND_API_URL=<BackendApiUrl stack output (https://d....cloudfront.net)>`
   - `PROXY_SHARED_SECRET=<value from AWS Secrets Manager code-compass/prod/proxy-shared-secret>`
   - `DEMO_ACCESS_PASSCODE=<private passcode known only to you>`
4. **Access Gate**: `ui/api/proxy.js` validates `DEMO_ACCESS_PASSCODE` at `/api/auth`, issues a signed `HttpOnly; Secure; SameSite=Lax` cookie (`cc_demo_auth`), and rejects unauthenticated `/api/*` requests (except `/api/health` and `/api/auth`) before forwarding to `BACKEND_API_URL`. `ui/src/App.js` prompts for the passcode before loading repositories.

## GitHub Actions (`v4` Branch) & SageMaker (`ml.g5.xlarge`)

- `.github/workflows/ci-cd.yml` runs tests/builds on `push` to `v4` and `pull_request`. Production ECR push and deployment (`push-ecr`, `deploy-production`, `smoke-test`) run **only** on explicit `workflow_dispatch` from `refs/heads/v4` with `deploy=true` and the protected `production` GitHub environment.
- `GitHubDeployRole` OIDC trust is restricted to `repo:<GitHubRepository>:environment:production` and `repo:<GitHubRepository>:ref:refs/heads/v4`.
- **Fresh Account Quota (`us-east-2`)**: Verified `ml.g5.xlarge for endpoint usage` (`L-1928E07B`) = `1.0`. `scripts/deploy.sh` defaults `SAGEMAKER_RECREATE_ON_UPDATE=1` when `instance_count=1` to delete before recreating on endpoint updates, and uses the A100-validated candidate settings (`last_token_logits`, `RAG_RERANK_BATCH_SIZE=8`, `QWEN_EMBEDDING_BATCH_SIZE=16`, `16384` max tokens, `GPU_MAX_CONCURRENT_REQUESTS=1`). Validate on A10G during deployment; do not assume `full_logits` batch 4 is memory-safe on 24 GB A10G under worst-case context lengths.

## Temporary Deployment Lifecycle & Cost Estimate (`us-east-2`)

### Estimated Costs for Temporary Sessions

| Resource | Rate (`us-east-2`) | 4-Hour Session | 8-Hour Session | 24-Hour Session |
|---|---|---:|---:|---:|
| SageMaker `ml.g5.xlarge` (1 instance) | ~$1.408 / hr | ~$5.63 | ~$11.26 | ~$33.79 |
| ECS Fargate (2 vCPU + 8 GB) | ~$0.1165 / hr | ~$0.47 | ~$0.93 | ~$2.80 |
| Internal ALB (hourly + minimal LCUs) | ~$0.0225 / hr + LCUs | ~$0.10 | ~$0.20 | ~$0.60 |
| Public IPv4 (1 ECS task IP; internal ALB has 0) | $0.005 / hr | ~$0.02 | ~$0.04 | ~$0.12 |
| CloudFront + VPC Origin (Free Tier covers 1 TB / 10M reqs) | $0.00 within Free Tier | ~$0.00 | ~$0.00 | ~$0.00 |
| Secrets Manager (3 secrets) + ECR + Logs + Bedrock | Usage-dependent | ~$0.25–$1.50 | ~$0.40–$2.00 | ~$0.50–$3.00 |
| **Estimated Total** | | **~$6.50–$7.80** | **~$12.80–$14.50** | **~$37.80–$40.30** |

*Qdrant Cloud (free cluster) and Vercel Hobby ($0) add $0. AWS Budgets sends email alerts only and never stops running resources.*

### Ordered Lifecycle Commands (`us-east-2`)

1. **Preview and bootstrap CloudFormation** (`DeployEcsService=false`, using `vpc-055ec1a79925e409f` and `subnet-098ab2d13ff8c5d70,subnet-0d4371b686b526ad7`):
   ```bash
   cp infra/parameters.example.json infra/parameters.json
   # Fill CorsOrigins, QdrantUrl, GitHubRepository, AlertEmail
   AWS_REGION=us-east-2 PARAMETERS_FILE=infra/parameters.json ./infra/deploy-infra.sh
   EXECUTE_CHANGESET=1 AWS_REGION=us-east-2 PARAMETERS_FILE=infra/parameters.json ./infra/deploy-infra.sh
   ```
2. **Populate `QdrantApiKeySecret`**:
   ```bash
   aws secretsmanager put-secret-value --region us-east-2 \
     --secret-id code-compass/prod/qdrant-api-key --secret-string '<QDRANT_API_KEY>'
   ```
3. **Publish images & deploy SageMaker `ml.g5.xlarge`** (via GitHub Actions `workflow_dispatch` on `v4` or locally):
   ```bash
   export AWS_REGION=us-east-2
   SERVICE=cpu ./scripts/build.sh && SERVICE=cpu ECR_CPU_REPOSITORY=code-compass-cpu ./scripts/push.sh
   SERVICE=inference ./scripts/build.sh && SERVICE=inference ECR_INFERENCE_REPOSITORY=code-compass-inference ./scripts/push.sh
   SERVICE=inference ECR_INFERENCE_REPOSITORY=code-compass-inference \
     SAGEMAKER_INFERENCE_ENDPOINT_NAME=code-compass-inference \
     SAGEMAKER_EXECUTION_ROLE_ARN='<SageMakerExecutionRoleArn>' \
     IMAGE_URI='<inference_image_uri_with_digest>' ./scripts/deploy.sh
   SAGEMAKER_INFERENCE_ENDPOINT_NAME=code-compass-inference ./scripts/test-inference-endpoint.sh
   ```
4. **Start ECS task (FastAPI + Redis sidecar)**: set `DeployEcsService=true` and `CpuImageUri=<cpu_image_uri_with_digest>` in `infra/parameters.json`, then re-run `EXECUTE_CHANGESET=1 AWS_REGION=us-east-2 PARAMETERS_FILE=infra/parameters.json ./infra/deploy-infra.sh` (subsequent updates use `./scripts/deploy-ecs.sh`).
5. **Configure Vercel** (`BACKEND_API_URL=<BackendApiUrl output>`, `PROXY_SHARED_SECRET` from `ProxySharedSecretArn`, `DEMO_ACCESS_PASSCODE`) and redeploy UI.
6. **Validate, benchmark, and record demo** (save results locally or in `server/evals/` before teardown).
7. **Complete teardown** (dry-run first, then `CONFIRM_TEARDOWN=1`):
   ```bash
   AWS_REGION=us-east-2 ./scripts/teardown.sh
   CONFIRM_TEARDOWN=1 AWS_REGION=us-east-2 ./scripts/teardown.sh
   ```
   `scripts/teardown.sh` deletes the SageMaker endpoint/configs/models, scales ECS to 0, force-deletes ECR repositories, disables and deletes the CloudFront distribution and VPC Origin, deletes the CloudFormation stack (internal ALB, private subnets, security groups, IAM roles/OIDC, log groups, Budgets), and force-deletes Secrets Manager entries while preserving Qdrant Cloud collections and GitHub repositories.
