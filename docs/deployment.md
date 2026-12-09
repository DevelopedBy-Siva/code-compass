# Deployment & Operations Guide

This document covers API usage, runtime configuration, the production AWS + Vercel + Redis Cloud architecture, CloudFormation infrastructure, CI/CD workflows, cost management, and rollback/teardown procedures. See [architecture](architecture.md) for indexing/query flows and [evaluation](evaluation.md) for corpus pins, quality metrics, and reproduction commands.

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

| Variable | Default | Purpose |
|---|---|---|
| `AWS_REGION` | `us-east-1` fallback | AWS region for Bedrock, SageMaker, ECR, and Secrets Manager |
| `APP_ENV` | `local` | Runtime environment (`local`, `production`) |
| `LOG_LEVEL` | `INFO` | Application log level; dependency and Uvicorn access noise remains suppressed |
| `ENABLE_PROFILING` | `false` | Retain detailed timing data in process without emitting it to CloudWatch |
| `PORT` | `8080` (`8000` in ECS) | Container HTTP listener port |
| `GRACEFUL_SHUTDOWN_SECONDS` | `30` | Uvicorn SIGTERM graceful shutdown timeout |
| `BEDROCK_MODEL_ID` | `qwen.qwen3-coder-next` | Bedrock model or inference profile |
| `INFERENCE_MODE` | `local` | `local` (in-process), `http` (separate local GPU process), or `sagemaker` |
| `INFERENCE_SERVICE_URL` | none | HTTP base URL for `inference_app` when `INFERENCE_MODE=http` |
| `SAGEMAKER_INFERENCE_ENDPOINT_NAME` | none | SageMaker embedding/reranking endpoint used when `INFERENCE_MODE=sagemaker` |
| `QDRANT_URL` | required | Qdrant Cloud REST endpoint |
| `QDRANT_API_KEY` | none | Qdrant API key (injected via ECS Secrets Manager in production) |
| `QDRANT_API_KEY_SECRET_ARN` | none | Optional Secrets Manager ARN fallback for Qdrant key |
| `QDRANT_COLLECTION` | versioned default | Application Qdrant collection |
| `QDRANT_EVAL_COLLECTION` | `code_compass_eval_qwen3_embedding_0_6b_last_token_cache_v2` | Isolated evaluation collection; must differ from production |
| `QDRANT_UPSERT_BATCH_SIZE` | `64` | Indexing batch size |
| `QDRANT_TIMEOUT_SECONDS` | `60` | Client request timeout |
| `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated allowed origins |
| `SESSION_TTL_MINUTES` | `120` | Session lifetime |
| `REPO_CACHE_DIR` | `/opt/ml/codecompass/repos` (`/opt/codecompass/repos` in CPU container) | Writable clone directory |
| `EMBEDDING_MODEL_ID` | `Qwen/Qwen3-Embedding-0.6B` | Embedding model repository ID |
| `EMBEDDING_MODEL_REVISION` | none | Optional pinned Hugging Face commit hash for reproducible builds |
| `QWEN_EMBEDDING_BATCH_SIZE` | `8` (`16` candidate) | Embedding batch size |
| `QWEN_EMBEDDING_MAX_BATCH_TOKENS` | `16384` | Max estimated tokens per length-sorted embedding batch |
| `RERANKER_MODEL_ID` | `Qwen/Qwen3-Reranker-0.6B` | Reranking model repository ID |
| `RERANKER_MODEL_REVISION` | none | Optional pinned Hugging Face commit hash for reproducible builds |
| `RERANKER_LOGITS_MODE` | `full_logits` | Safe baseline; `last_token_logits` validated on A100 pending A10G check |
| `RAG_RERANK_BATCH_SIZE` | `4` (`8` candidate) | Reranker batch size (`8` validated on A100 with `last_token_logits`) |
| `RAG_RERANK_MAX_BATCH_TOKENS` | `16384` | Max estimated tokens per length-sorted reranker batch |
| `GPU_MAX_CONCURRENT_REQUESTS` | `1` | Inference endpoint active GPU slot cap (1–4) |
| `GPU_MAX_QUEUED_REQUESTS` | `32` | Max waiting requests in `_InferenceGate` before 503 backpressure |
| `GPU_QUEUE_WAIT_SECONDS` | `15.0` | Queue wait timeout before returning HTTP 503 |
| `REQUIRE_CUDA` | deployment `1`, local `0` | Require CUDA at startup |
| `MAX_CONCURRENT_INDEX_JOBS` | `2` | Bounded background indexing worker pool size |
| `REDIS_URL` | none | Redis connection URL (`redis://...` local, `rediss://...` Redis Cloud) |
| `REDIS_URL_SECRET_ARN` | none | Optional Secrets Manager ARN fallback for `REDIS_URL` |
| `REDIS_KEY_PREFIX` | `cc:v2` | Versioned Redis key prefix |
| `REDIS_CONNECT_TIMEOUT_SECONDS` | `1.0` | Redis TCP connect timeout |
| `REDIS_OPERATION_TIMEOUT_SECONDS` | `1.0` | Redis socket operation timeout |
| `REDIS_MAX_CONNECTIONS` | `16` | Redis connection pool size |
| `REDIS_SSL_CA_CERTS` | none | Optional custom CA bundle path for `rediss://` |
| `REDIS_QUERY_EMBEDDING_TTL_SECONDS` | `86400` | TTL for cached query embeddings |
| `REDIS_RETRIEVAL_TTL_SECONDS` | `1800` | TTL for cached retrieval results |
| `REDIS_REPO_METADATA_TTL_SECONDS` | `3600` | TTL for cached repository metadata |
| `REDIS_JOB_TTL_SECONDS` | `3600` | TTL for temporary indexing job state |
| `REDIS_MAX_VALUE_BYTES` | `1048576` | Per-entry byte limit for Redis cache writes |
| `RATE_LIMIT_QUERY_PER_MINUTE` | `120` | Per-session `/api/query` limit (`0` disables) |
| `RATE_LIMIT_INDEX_PER_MINUTE` | `30` | Per-session `/api/repos/index` limit (`0` disables) |
| `RATE_LIMIT_GLOBAL_QUERY_PER_MINUTE` | `300` | Process-wide `/api/query` limit (`0` disables) |
| `RATE_LIMIT_GLOBAL_INDEX_PER_MINUTE` | `60` | Process-wide `/api/repos/index` limit (`0` disables) |
| `PROXY_SHARED_SECRET` | none | Required in production (`sagemaker` mode); matched against `X-Proxy-Secret` |
| `PROXY_SHARED_SECRET_ARN` | none | Optional Secrets Manager ARN fallback for `PROXY_SHARED_SECRET` |
| `METRICS_API_TOKEN` | none | Token required in `X-Metrics-Token` for `/api/metrics/cache` |
| `INFERENCE_SHARED_SECRET` | none | Optional `X-Inference-Token` secret for `inference_app` `/invocations` |

## Production Architecture

```text
Browser
  │ HTTPS
  ▼
Vercel (React SPA + ui/api/proxy.js serverless proxy, maxDuration=120)
  │ HTTPS + X-Proxy-Secret
  ▼
AWS Application Load Balancer (ACM TLS 1.3/1.2 on 443, idle_timeout=120s)
  │ HTTP :8000 (VPC-internal via ALB Security Group -> ECS Security Group)
  ▼
ECS Fargate CPU Service (1 task, Linux/amd64, 2 vCPU, 4 GB RAM, --workers 1)
  ├── Redis Cloud (rediss:// TLS + ACL auth)
  ├── Qdrant Cloud (HTTPS :6333)
  ├── Amazon Bedrock (converse API)
  ├── SageMaker Inference Endpoint (1x ml.g5.xlarge, Qwen3-Embedding-0.6B + Reranker)
  └── CloudWatch Logs (/ecs/code-compass-api)
```

### Networking & Security Trade-Offs

- **No NAT Gateway**: A NAT Gateway adds ~$32.85/month plus per-GB processing charges. Instead, the ECS Fargate task runs in a public subnet with `assignPublicIp: ENABLED` so it can reach GitHub (`git clone`), Qdrant Cloud, Redis Cloud, and AWS APIs directly. The ECS Security Group permits inbound TCP `8000` **only** from the ALB Security Group and blocks all other ingress.
- **Public IPv4 billing**: AWS charges $0.005/hour (~$3.65/month) per public IPv4 address (two ALB nodes across two AZs + one ECS task = ~$10.95/month total, still much cheaper than a NAT Gateway).
- **Dynamic IPs & IP allowlisting**: Because the single ECS task receives an ephemeral public IP on task replacement and Vercel Serverless Functions use dynamic egress IPs, do not rely on static-IP allowlisting for Vercel->ALB or ECS->Redis Cloud/Qdrant Cloud unless you add a NAT Gateway with an Elastic IP. Instead, enforce `PROXY_SHARED_SECRET` on ALB->ECS, TLS + strong ACL credentials on Redis Cloud, and Qdrant API keys.
- **Single-task ECS rollouts**: ECS uses `DesiredCount: 1` with `minimumHealthyPercent: 0` and `maximumPercent: 100`. Deployments stop the running task (`stopTimeout: 45` > `GRACEFUL_SHUTDOWN_SECONDS=30`) before launching the replacement, trading a brief restart window for guaranteed single-writer safety over process-local state.

## Redis Cloud Configuration (Manual Setup)

Create a managed Redis Cloud database close to `us-east-1` (`AWS / us-east-1`):

1. **Plan**: Free 30 MB tier for smoke testing or **250 MB / 1 GB Fixed plan** in `AWS / us-east-1` for production headroom.
2. **Security**:
   - Enable **TLS** (`rediss://` endpoint).
   - Enable **password + ACL username** (e.g., `default` or dedicated `codecompass` user).
   - Restrict commands if creating a custom ACL user (allow `GET`, `SET`, `DEL`, `INCR`, `EXPIRE`, `PING`).
3. **Memory & Eviction**:
   - Set eviction policy to **`volatile-lru`** (evicts only keys with TTLs if memory fills, preserving non-expiring metadata if any) or **`allkeys-lru`** (all Code Compass keys already carry TTLs between 30m and 24h).
4. **Secrets Manager**:
   - Store the resulting `rediss://<username>:<password>@<host>:<port>/0` string in the `RedisUrlSecret` created by CloudFormation (`code-compass/prod/redis-url`). Never commit or print the URL.

## Vercel Configuration

1. Deploy `ui/` as a Vercel project (`Root Directory: ui`).
2. Leave `REACT_APP_API_URL` **unset** in Vercel so browser clients issue same-origin `/api/*` requests.
3. Set server-side Vercel environment variables (Production/Preview):
   - `BACKEND_API_URL=https://api.<your-domain>`
   - `PROXY_SHARED_SECRET=<exact value from AWS Secrets Manager code-compass/prod/proxy-shared-secret>`
4. **Remove obsolete AWS OIDC permissions**: Vercel no longer calls SageMaker or API Gateway directly; delete `AWS_ROLE_ARN`, `SAGEMAKER_AWS_REGION`, `SAGEMAKER_ENDPOINT_NAME`, and `CODE_COMPASS_API_URL` from Vercel environment variables and retire the old Vercel IAM OIDC role.
5. **Function timeout**: `ui/vercel.json` sets `"maxDuration": 120` to match the ALB `120s` idle timeout. Verify your Vercel plan supports 120s (Fluid Compute on Hobby or Vercel Pro).
6. **Demo access control**: `X-Proxy-Secret` authenticates Vercel to ECS, not individual end users. Keep the Vercel demo protected (e.g., Vercel Deployment Protection / password gate) until end-user auth and external rate limiting are added.

## SageMaker Inference (`ml.g5.xlarge`) & Rollback

### Safe Baseline vs A100-Validated Candidate Settings

`scripts/deploy.sh` defaults to `RERANKER_LOGITS_MODE=full_logits`, `RAG_RERANK_BATCH_SIZE=4`, and `QWEN_EMBEDDING_BATCH_SIZE=8` as a conservative fallback. Before promoting the A100-validated candidate configuration to production, validate it on `ml.g5.xlarge` (A10G 24 GB):

```ini
RERANKER_LOGITS_MODE=last_token_logits
RAG_RERANK_BATCH_SIZE=8
RAG_RERANK_MAX_BATCH_TOKENS=16384
QWEN_EMBEDDING_BATCH_SIZE=16
QWEN_EMBEDDING_MAX_BATCH_TOKENS=16384
GPU_MAX_CONCURRENT_REQUESTS=1
GPU_MAX_QUEUED_REQUESTS=32
GPU_QUEUE_WAIT_SECONDS=15.0
```

Note: Do not assume the legacy monolithic image (`SERVICE=legacy`) or `full_logits` batch-4 settings are memory-safe under arbitrary large-document bursts on a 24 GB A10G (peak reserved VRAM for `full_logits` batch 4 on A100 reached 38.06 GB on long contexts, whereas `last_token_logits` peaked at 7.94 GB).

### Production Inference Validation Commands (Run After Deploying `ml.g5.xlarge`)

```bash
export AWS_REGION=us-east-1
export SAGEMAKER_INFERENCE_ENDPOINT_NAME=code-compass-inference

# 1. Verify SageMaker /invocations contract (metadata, embed_text, embed_batch, score_relevance_batch)
./scripts/test-inference-endpoint.sh

# 2. Run retrieval quality validation against the isolated eval collection (via ECS or workstation)
python server/evals/run_phase2c_retrieval_validation.py \
  --run \
  --corpus-manifest server/evals/fixtures/phase2c_corpus_manifest.json \
  --output server/evals/results/phase2c_a10g_validation.json
```

### Legacy Monolith Rollback

If split-mode deployment requires immediate rollback, the monolithic image (`SERVICE=legacy`) remains supported via `scripts/build.sh`, `scripts/push.sh`, and `scripts/deploy.sh` (`SERVICE=legacy`).

## Infrastructure & CI/CD Deployment Plan

Infrastructure is defined in [`infra/code-compass-infra.yaml`](../infra/code-compass-infra.yaml) and deployed via [`infra/deploy-infra.sh`](../infra/deploy-infra.sh):

1. **Preview CloudFormation changeset (no resources created)**:
   ```bash
   cp infra/parameters.example.json infra/parameters.json
   # Fill VpcId, PublicSubnetIds, BackendDomainName, CorsOrigins, QdrantUrl, GitHubRepository, AlertEmail
   AWS_REGION=us-east-1 PARAMETERS_FILE=infra/parameters.json ./infra/deploy-infra.sh
   ```
2. **Apply bootstrap stack** (`DeployEcsService=false` creates VPC SGs, ECR repos, Secrets Manager entries, ACM cert, ALB, CloudWatch LogGroups/Alarms, Budgets, and IAM roles):
   ```bash
   EXECUTE_CHANGESET=1 AWS_REGION=us-east-1 PARAMETERS_FILE=infra/parameters.json ./infra/deploy-infra.sh
   ```
3. **DNS & ACM validation**:
   - Add the ACM DNS validation CNAME from the ACM console (automatic if `Route53HostedZoneId` was supplied).
   - Point `BackendDomainName` (`CNAME` or Route 53 `ALIAS`) to the `AlbDnsName` stack output.
4. **Populate Secrets Manager**:
   ```bash
   aws secretsmanager put-secret-value --region us-east-1 \
     --secret-id code-compass/prod/qdrant-api-key --secret-string '<QDRANT_API_KEY>'
   aws secretsmanager put-secret-value --region us-east-1 \
     --secret-id code-compass/prod/redis-url --secret-string '<REDIS_CLOUD_REDISS_URL>'
   ```
5. **Configure GitHub `production` environment secrets** and trigger `.github/workflows/ci-cd.yml` (`workflow_dispatch`, `deploy=true`, `deploy_sagemaker_inference=true` when creating/updating the GPU endpoint), or push images manually and flip `DeployEcsService=true` with the immutable `CpuImageUri` (`@sha256:...`).

### GitHub Actions Secrets (`production` environment)

| Secret | Purpose |
|---|---|
| `AWS_GITHUB_ROLE_ARN` | `GitHubDeployRoleArn` stack output (OIDC) |
| `AWS_REGION` | `us-east-1` |
| `ECR_CPU_REPOSITORY` | `code-compass-cpu` |
| `ECR_INFERENCE_REPOSITORY` | `code-compass-inference` |
| `ECS_CLUSTER` | `code-compass-cluster` |
| `ECS_SERVICE` | `code-compass-api` |
| `ECS_CONTAINER_NAME` | `code-compass-api` |
| `SAGEMAKER_INFERENCE_ENDPOINT_NAME` | `code-compass-inference` |
| `SAGEMAKER_EXECUTION_ROLE_ARN` | `SageMakerExecutionRoleArn` stack output |
| `SAGEMAKER_INSTANCE_TYPE` | `ml.g5.xlarge` |
| `BACKEND_API_URL` | `https://api.<your-domain>` |
| `PROXY_SHARED_SECRET` | Secret value from `ProxySharedSecretArn` (for CI smoke test) |

## Cost Estimate (`us-east-1`) & Teardown

AWS Budgets sends email alerts at 50% / 80% actual and 100% forecasted spend, **but never automatically stops running AWS resources**.

### Fixed Monthly Costs (When Always-On)

| Resource | Configuration | Est. Monthly Cost |
|---|---|---|
| SageMaker `ml.g5.xlarge` | 1 instance @ ~$1.408/hr (730 hrs) | **~$1,027.84 / mo** *(stop/delete when idle!)* |
| ECS Fargate (Linux/x86-64) | 2 vCPU ($0.04048/hr) + 4 GB ($0.004445/hr) | ~$42.54 / mo |
| Application Load Balancer | 1 ALB ($0.0225/hr) + minimal LCU | ~$16.43+ / mo |
| Public IPv4 addresses | 2 ALB IPs + 1 ECS IP ($0.005/hr each) | ~$10.95 / mo |
| Secrets Manager | 4 secrets @ $0.40/secret | ~$1.60 / mo |
| ECR Storage | ~8–10 GB GPU + CPU images @ $0.10/GB | ~$1.00 / mo |
| CloudWatch Logs & Alarms | Log ingestion/retention + 2 alarms | ~$1.00–$3.00 / mo |
| ACM Certificate | Public DNS-validated cert | $0.00 |
| **Total (GPU always-on)** | | **~$1,102 / mo** |
| **Total (GPU deleted between demos, ECS+ALB running)** | | **~$73 / mo** |

### Usage-Dependent / External Costs

- **Amazon Bedrock** (`qwen.qwen3-coder-next`): billed per input/output token.
- **ALB LCUs & AWS Data Transfer**: $0.008/LCU-hr + $0.09/GB internet egress beyond free tier.
- **Redis Cloud**: $0 (30 MB Free tier) or ~$5–$7/mo (250 MB Fixed plan).
- **Qdrant Cloud**: $0 (1 GB Free cluster) or paid cluster tier.
- **Vercel**: $0 (Hobby) or $20/mo (Pro).

### Pause / Stop / Teardown Expensive Resources

To stop GPU billing immediately (~$33.80/day saved) while keeping ECS/ALB/secrets intact:

```bash
aws sagemaker delete-endpoint --region us-east-1 --endpoint-name code-compass-inference
```

To also pause ECS compute without deleting the stack:

```bash
aws ecs update-service --region us-east-1 --cluster code-compass-cluster --service code-compass-api --desired-count 0
```

To resume later:

```bash
SERVICE=inference IMAGE_URI="<account>.dkr.ecr.us-east-1.amazonaws.com/code-compass-inference@sha256:<digest>" ./scripts/deploy.sh
aws ecs update-service --region us-east-1 --cluster code-compass-cluster --service code-compass-api --desired-count 1
```

To roll back ECS to a previous task definition revision:

```bash
aws ecs update-service --region us-east-1 --cluster code-compass-cluster --service code-compass-api --task-definition code-compass-prod-api:<previous-revision>
```
