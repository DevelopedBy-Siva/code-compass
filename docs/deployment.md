# Deployment & Operations Guide

This document covers API usage, runtime configuration, the simplified temporary AWS + Vercel Hobby architecture (`us-east-2`), CloudFormation infrastructure, CI/CD workflows, short-lived cost estimates, and complete teardown procedures. See [architecture](architecture.md) for indexing/query flows and [evaluation](evaluation.md) for corpus pins, quality metrics, and reproduction commands.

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

### 1. Local Development (`server/.env`) vs ECS & SageMaker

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
  │ HTTPS + X-Proxy-Secret
  ▼
AWS Application Load Balancer (ACM TLS 1.3/1.2 on 443, idle_timeout=120s)
  │ HTTP :8000 (ALB Security Group -> ECS Security Group only)
  ▼
ECS Fargate Task (1 task, Linux/amd64, 2 vCPU, 8 GB RAM)
  ├── code-compass-api (FastAPI CPU, port 8000, --workers 1, Essential=true)
  └── redis sidecar (public.ecr.aws/docker/library/redis:7.4.8-alpine, 127.0.0.1:6379, 256MB allkeys-lru, Essential=false)
        ├── Qdrant Cloud (HTTPS :6333, authoritative indexes)
        ├── Amazon Bedrock (qwen.qwen3-coder-30b-a3b-v1:0 in us-east-2)
        ├── SageMaker Inference Endpoint (1x ml.g5.xlarge, Qwen3-Embedding-0.6B + Reranker)
        └── CloudWatch Logs (/ecs/code-compass-api)
```

### Redis Sidecar & Task Replacement Behavior

- Both containers share the `awsvpc` task network namespace (`127.0.0.1:6379`). No Redis port is exposed in security groups or registered with the ALB.
- Redis runs with `--maxmemory 256mb --maxmemory-policy allkeys-lru --save "" --appendonly no` inside a `512 MB` container memory limit.
- `code-compass-api` declares `DependsOn: [{ ContainerName: redis, Condition: HEALTHY }]` so Redis (`redis-cli -h 127.0.0.1 -p 6379 ping`) becomes healthy before FastAPI starts. Because Redis has `Essential: false`, a subsequent Redis crash never kills the FastAPI task (`RedisCache` fails open).
- **After task replacement or cache eviction**: All Redis cache keys (`query_embedding`, `retrieval`, `repo_metadata`, `job_state`) are cleared and repopulated lazily on demand. Qdrant Cloud remains authoritative (`cache_ready=True`, `cache_generation`, `source_revision`), and in-process `repo_lock` / `_active_jobs` coordinate active indexing jobs without relying on Redis.

### Networking, Domain & ACM Trade-Offs

- **No NAT Gateway**: ECS runs in public subnets of the default VPC (`vpc-055ec1a79925e409f` in `us-east-2`) with `assignPublicIp: ENABLED` and inbound traffic restricted to TCP `8000` from `AlbSecurityGroup`.
- **Backend Domain & ACM Requirement**: AWS ACM does **not** issue public certificates for `*.elb.amazonaws.com` ALB hostnames, and Vercel serverless `fetch` rejects untrusted self-signed certificates. Provisioning the ALB HTTPS `443` listener therefore requires either:
  1. **Recommended**: Any owned custom domain or cheap temporary domain (`~$3–$5/yr`, e.g., Route 53 `.click`/`.link` or Cloudflare/Namecheap) using ACM DNS validation CNAME + `CNAME`/`ALIAS` to `AlbDnsName`.
  2. **Zero-domain temporary alternative**: If no custom domain is available, place a single CloudFront distribution (`https://<id>.cloudfront.net`, default AWS certificate) in front of the ALB before configuring `BACKEND_API_URL` in Vercel (not included in the default template to keep architecture minimal).

## Vercel Hobby Configuration & Private Demo Access

1. Deploy `ui/` on Vercel Hobby (`Root Directory: ui`). Leave `REACT_APP_API_URL` **unset**.
2. `ui/vercel.json` sets `"regions": ["cle1"]` (Cleveland / `us-east-2` proximity) and `"maxDuration": 120` (requires **Fluid Compute** enabled in Vercel Project Settings -> Functions so Hobby functions can exceed 60s up to 300s).
3. Set Vercel server-side Environment Variables (Production):
   - `BACKEND_API_URL=https://api.<your-domain>`
   - `PROXY_SHARED_SECRET=<value from AWS Secrets Manager code-compass/prod/proxy-shared-secret>`
   - `DEMO_ACCESS_PASSCODE=<private passcode known only to you>`
4. **Access Gate**: `ui/api/proxy.js` validates `DEMO_ACCESS_PASSCODE` at `/api/auth`, issues a signed `HttpOnly; Secure; SameSite=Lax` cookie (`cc_demo_auth`), and rejects unauthenticated `/api/*` requests (except `/api/health` and `/api/auth`) before forwarding to `BACKEND_API_URL`. `ui/src/App.js` prompts for the passcode before loading repositories.

## SageMaker Inference (`ml.g5.xlarge` A10G) & Quota Notes

- **Fresh Account Quota (`us-east-2`)**: Verified `ml.g5.xlarge for endpoint usage` (`L-1928E07B`) = `1.0`. Because quota is `1.0`, an in-place `update-endpoint` cannot launch a second instance concurrently; `scripts/deploy.sh` defaults `SAGEMAKER_RECREATE_ON_UPDATE=1` when `instance_count=1` to delete the old endpoint before recreating on updates.
- **Candidate Configuration** (A100-validated; validate on A10G before recording/benchmarking):
  - `RERANKER_LOGITS_MODE=last_token_logits`, `RAG_RERANK_BATCH_SIZE=8`, `RAG_RERANK_MAX_BATCH_TOKENS=16384`, `QWEN_EMBEDDING_BATCH_SIZE=16`, `QWEN_EMBEDDING_MAX_BATCH_TOKENS=16384`, `GPU_MAX_CONCURRENT_REQUESTS=1`, `GPU_MAX_QUEUED_REQUESTS=32`, `GPU_QUEUE_WAIT_SECONDS=15.0`.
  - Do not assume `full_logits` batch 4 is memory-safe on 24 GB A10G under worst-case context lengths (peak A100 reserved VRAM was `38.06 GB` vs `7.94 GB` with `last_token_logits`).

## Temporary Deployment Lifecycle & Cost Estimate (`us-east-2`)

### Estimated Costs for Temporary Sessions

| Resource | Rate (`us-east-2`) | 4-Hour Session | 8-Hour Session | 24-Hour Session |
|---|---|---:|---:|---:|
| SageMaker `ml.g5.xlarge` (1 instance) | ~$1.408 / hr | ~$5.63 | ~$11.26 | ~$33.79 |
| ECS Fargate (2 vCPU + 8 GB) | ~$0.1165 / hr (`2*0.04048 + 8*0.004445`) | ~$0.47 | ~$0.93 | ~$2.80 |
| ALB (hourly + minimal LCUs) | ~$0.0225 / hr + LCUs | ~$0.10 | ~$0.20 | ~$0.60 |
| Public IPv4 (2 ALB + 1 ECS = 3 IPs) | $0.015 / hr | ~$0.06 | ~$0.12 | ~$0.36 |
| Secrets Manager (3 secrets, prorated/mo) | $0.40 / secret-mo (~$1.20/mo) | < $0.05 (or $1.20 if deleted immediately) | < $0.05 | ~$0.05 |
| ECR + CloudWatch Logs + Bedrock | Usage-dependent (~12 GB ECR = $1.20/mo) | ~$0.25–$1.50 | ~$0.40–$2.00 | ~$0.50–$3.00 |
| **Estimated Total** | | **~$7–$8** | **~$13–$15** | **~$38–$41** |

*Qdrant Cloud (free cluster) and Vercel Hobby ($0) add $0. AWS Budgets sends email alerts only and never stops running resources.*

### Ordered Lifecycle Commands (`us-east-2`)

1. **Preview and bootstrap CloudFormation** (`DeployEcsService=false`, using `vpc-055ec1a79925e409f` and subnets `subnet-098ab2d13ff8c5d70,subnet-0d4371b686b526ad7`):
   ```bash
   cp infra/parameters.example.json infra/parameters.json
   # Fill BackendDomainName, CorsOrigins, QdrantUrl, GitHubRepository, AlertEmail
   AWS_REGION=us-east-2 PARAMETERS_FILE=infra/parameters.json ./infra/deploy-infra.sh
   EXECUTE_CHANGESET=1 AWS_REGION=us-east-2 PARAMETERS_FILE=infra/parameters.json ./infra/deploy-infra.sh
   ```
2. **Validate ACM DNS & point domain to `AlbDnsName`**, then populate `QdrantApiKeySecret`:
   ```bash
   aws secretsmanager put-secret-value --region us-east-2 \
     --secret-id code-compass/prod/qdrant-api-key --secret-string '<QDRANT_API_KEY>'
   ```
3. **Publish images** (via GitHub Actions `workflow_dispatch` on `main` or locally):
   ```bash
   export AWS_REGION=us-east-2
   SERVICE=cpu ./scripts/build.sh && SERVICE=cpu ECR_CPU_REPOSITORY=code-compass-cpu ./scripts/push.sh
   SERVICE=inference ./scripts/build.sh && SERVICE=inference ECR_INFERENCE_REPOSITORY=code-compass-inference ./scripts/push.sh
   ```
4. **Create SageMaker `ml.g5.xlarge` endpoint & verify**:
   ```bash
   SERVICE=inference AWS_REGION=us-east-2 ECR_INFERENCE_REPOSITORY=code-compass-inference \
     SAGEMAKER_INFERENCE_ENDPOINT_NAME=code-compass-inference \
     SAGEMAKER_EXECUTION_ROLE_ARN='<SageMakerExecutionRoleArn>' \
     IMAGE_URI='<inference_image_uri_with_digest>' ./scripts/deploy.sh
   AWS_REGION=us-east-2 SAGEMAKER_INFERENCE_ENDPOINT_NAME=code-compass-inference ./scripts/test-inference-endpoint.sh
   ```
5. **Start ECS task (FastAPI + Redis sidecar)**: set `DeployEcsService=true` and `CpuImageUri=<cpu_image_uri_with_digest>` in `infra/parameters.json`, then re-run `EXECUTE_CHANGESET=1 ... ./infra/deploy-infra.sh` (subsequent updates use `./scripts/deploy-ecs.sh`).
6. **Configure Vercel** (`BACKEND_API_URL`, `PROXY_SHARED_SECRET` fetched from `ProxySharedSecretArn`, `DEMO_ACCESS_PASSCODE`) and redeploy UI.
7. **Validate, benchmark, and record demo** (save results under `server/evals/` or local screenshots before teardown).
8. **Complete teardown** (dry-run first, then `CONFIRM_TEARDOWN=1`):
   ```bash
   AWS_REGION=us-east-2 ./scripts/teardown.sh
   CONFIRM_TEARDOWN=1 AWS_REGION=us-east-2 ./scripts/teardown.sh
   ```
   `scripts/teardown.sh` deletes the SageMaker endpoint/configs/models, scales ECS to 0, force-deletes ECR repositories, deletes the CloudFormation stack (ECS, ALB, target groups, security groups, ACM cert, IAM roles/OIDC, log groups, Budgets), and force-deletes Secrets Manager entries while preserving Qdrant Cloud collections and GitHub repositories.
