# Deployment & Operations Guide

This document covers API usage, runtime configuration, the simplified temporary AWS + Vercel Hobby architecture (`us-east-2`), Terraform staged provisioning (`infra/terraform/`), `v4` CI/CD workflows, short-lived cost estimates, and complete teardown procedures. See [architecture](architecture.md) for indexing/query flows and [evaluation](evaluation.md) for corpus pins, quality metrics, and reproduction commands.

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
| `POST` | `/api/query` | Ask a grounded question synchronously (used by regression & benchmarks) |
| `POST` | `/api/query/stream` | Stream a grounded answer incrementally over SSE (`status`, `sources`, `delta`, `done`, `error`) |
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
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | Secrets Manager (`code-compass/prod/redis-url`) when `use_external_redis=true` (or sidecar loopback in Stage 1) | Redis URL (`rediss://` TLS verification preserved) |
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
Vercel Hobby (React SPA + ui/api/proxy.js in cle1, maxDuration=120)
  │ HTTPS (*.cloudfront.net) + X-Proxy-Secret
  ▼
Amazon CloudFront (Managed-CachingDisabled, Managed-AllViewerExceptHostHeader, OriginReadTimeout=120s, VPC Origin)
  │ HTTP :80 (PrivateLink/VPC Origin ENIs inside 172.31.48.0/24 and 172.31.49.0/24)
  ▼
Internal Application Load Balancer (private subnets, idle_timeout=120s)
  │ HTTP :8000 (ALB SG -> ECS SG only)
  ▼
ECS Fargate Task (1 task in public subnets, Linux/amd64, 2 vCPU, 8 GB RAM)
  └── code-compass-api (FastAPI CPU, port 8000, --workers 1, Essential=true)
        ├── Dedicated Redis EC2 (t4g.micro ARM64, private IP :6379, requirepass, 256 MB LRU)
        ├── Qdrant Cloud (HTTPS :6333, authoritative indexes)
        ├── Amazon Bedrock (qwen.qwen3-coder-30b-a3b-v1:0 Converse + ConverseStream)
        ├── SageMaker Inference Endpoint (1x ml.g5.xlarge, Qwen3-Embedding-0.6B + Reranker)
        └── CloudWatch Logs (/ecs/code-compass-api)
```

### CloudFront VPC Origin, Private ALB & No-NAT Networking

- **Zero custom domain or ACM needed**: CloudFront serves a managed HTTPS certificate on `https://<distribution>.cloudfront.net` (`backend_api_url` Terraform output) and connects to the **internal HTTP ALB (`port 80`)** via `aws_cloudfront_vpc_origin.alb`.
- **Two private subnets for internal ALB**: Terraform creates `aws_subnet.private[0]` (`172.31.48.0/24`) and `aws_subnet.private[1]` (`172.31.49.0/24`) with a dedicated `aws_route_table.private` (local VPC route only, no IGW route) inside default VPC `vpc-055ec1a79925e409f`. `aws_security_group.alb` permits port `80` only from those private subnet CIDRs and the `com.amazonaws.global.cloudfront.origin-facing` managed prefix list; the ALB has no public IPv4 addresses.
- **Caching & forwarding**: CloudFront uses `Managed-CachingDisabled`, `Managed-AllViewerExceptHostHeader` (forwards `X-Proxy-Secret`, `X-Session-Id`, `Content-Type`, and query parameters), `AllowedMethods` (`GET, HEAD, OPTIONS, PUT, PATCH, POST, DELETE`), `ViewerProtocolPolicy: https-only`, `ConnectionAttempts: 1`, and `origin_read_timeout = 120` (within verified account quota `L-AECE9FA7 = 120s`).
- **No NAT Gateway**: The ECS Fargate task runs in existing public subnets (`subnet-098ab2d13ff8c5d70`, `subnet-0d4371b686b526ad7`) with `assign_public_ip = true` for outbound GitHub, Qdrant Cloud, and AWS API egress, while `aws_security_group.ecs` restricts inbound port `8000` strictly to `aws_security_group.alb`.

### Dedicated Redis EC2 Instance & Sidecar Migration

- **Hardware & OS**: `t4g.micro` (ARM64, 1 GB RAM, 8 GB encrypted `gp3`, Amazon Linux 2023 ARM64 via SSM parameter lookup), IMDSv2 mandatory (`http_tokens = "required"`), no SSH keys or inbound SSH (managed via SSM Session Manager).
- **Container & Cache Limits**: Official `public.ecr.aws/docker/library/redis:7.4.8-alpine` pinned by Linux ARM64 manifest digest (`sha256:d6550289...`), `512m` Docker memory limit, `--maxmemory 256mb --maxmemory-policy allkeys-lru --save "" --appendonly no`, `systemd` service restarting idempotently until `code-compass/prod/redis-url` is populated.
- **Security & Transport Risk**: Inbound TCP `6379` is allowed strictly from `aws_security_group.ecs`; ECS outbound TCP `6379` goes strictly to `aws_security_group.redis`; Redis requires `requirepass` retrieved from Secrets Manager via the EC2 instance role (`ReadRedisUrlSecretOnly`). Intra-VPC traffic over the EC2 private IP uses authenticated plaintext TCP (`redis://`) — residual risk is unencrypted wire traffic inside the VPC perimeter. External `rediss://` deployments preserve full TLS certificate and hostname verification.
- **Persistence & Task Replacement**: Redis persistence is disabled; restarting EC2 or evicting keys clears ephemeral cache entries cleanly while Qdrant Cloud (`cache_ready=True`) remains authoritative. Set `use_external_redis = false` at any time to roll back immediately to the localhost ECS sidecar.

## Vercel Hobby Configuration

1. Deploy `ui/` on Vercel Hobby (`Root Directory: ui`). Leave `REACT_APP_API_URL` **unset**.
2. `ui/vercel.json` sets `"regions": ["cle1"]` (Cleveland / `us-east-2` proximity) and `"maxDuration": 120` (ensure **Fluid Compute** is enabled in Vercel Project Settings -> Functions so Hobby functions support >60s up to 300s). `ui/api/proxy.js` streams `/api/query/stream` incrementally via `response.body` without full-body JSON buffering.
3. Set Vercel server-side Environment Variables (Production):
   - `BACKEND_API_URL=<backend_api_url Terraform output (https://d....cloudfront.net)>`
   - `PROXY_SHARED_SECRET=<value written to Secrets Manager code-compass/prod/proxy-shared-secret>`

## GitHub Actions (`v4`) & SageMaker Quota Procedure

- `.github/workflows/ci-cd.yml` runs Terraform fmt/validate, backend + Redis + streaming + migration tests, frontend build + proxy/SSE tests, CPU container smoke tests, and GPU inference contract checks (`PRELOAD_MODELS=1`) on `push` to `v4` and `pull_request`.
- Immutable ECR image publishing (`push-ecr`) runs **only** on explicit `workflow_dispatch` from `refs/heads/v4` with `deploy=true` and `publish_target=cpu-only` (default, leaves live SageMaker image untouched) or `cpu-and-inference` inside the protected `production` GitHub environment.
- `scripts/build.sh` builds with `--provenance=false --sbom=false --output type=docker,oci-mediatypes=false` and `scripts/push.sh` asserts `application/vnd.docker.distribution.manifest.v2+json` for `inference` images so SageMaker never receives an OCI image index.
- Terraform is the **single source of truth** for AWS infrastructure (`apply` and `destroy` are explicit local operations).
- **Quota-safe SageMaker updates (`L-1928E07B = 2.0` in `us-east-2`)**: Never use `create_before_destroy = true` on `aws_sagemaker_endpoint_configuration` or `aws_sagemaker_endpoint`. To change the inference image or container environment variables safely without exceeding quota during replacement, first set `enable_sagemaker_endpoint = false` -> `terraform apply`, wait for deletion, then set `enable_sagemaker_endpoint = true` with the new `inference_image_uri` -> `terraform apply`.
- **Runtime SageMaker replica scaling (without replacing endpoint config)**:
  - Keep `sagemaker_initial_instance_count = 1` in `aws_sagemaker_endpoint_configuration`.
  - **Fixed dual-GPU benchmarking (Terraform-managed, recommended)**: set `enable_sagemaker_capacity_target = true`, `enable_sagemaker_autoscaling = false`, `sagemaker_min_capacity = 2`, `sagemaker_max_capacity = 2`. Application Auto Scaling reconciles `DesiredInstanceCount` to `2` via `UpdateEndpointWeightsAndCapacities` with zero endpoint config replacement. Before removing `aws_appautoscaling_target.sagemaker`, first apply `sagemaker_min_capacity = 1, sagemaker_max_capacity = 1` (destroying an Application Auto Scaling target does not automatically scale the variant back to 1).
  - **Dynamic TargetTrackingScaling (Phase 4+)**: set `enable_sagemaker_autoscaling = true`, `sagemaker_min_capacity = 1`, `sagemaker_max_capacity = 2`, `sagemaker_target_tracking_value = 300` (`SageMakerVariantInvocationsPerInstance` is measured in invocations/minute/instance; `300` = `5.0 req/s`), `sagemaker_scale_out_cooldown_seconds = 60`, `sagemaker_scale_in_cooldown_seconds = 300`.
  - **Alternative temporary CLI override (out-of-band)**: `aws sagemaker update-endpoint-weights-and-capacities --region us-east-2 --endpoint-name code-compass-inference --desired-weights-and-capacities VariantName=AllTraffic,DesiredInstanceCount=2`, and roll back with `DesiredInstanceCount=1`. Because `aws_sagemaker_endpoint_configuration` keeps `initial_instance_count = 1` and `EndpointConfig` is unchanged, `terraform plan` shows zero drift during out-of-band capacity tests.
- **ECS horizontal scaling safety gate**: `enable_ecs_multi_replica` defaults to `false` and blocks `ecs_desired_count > 1`, `enable_ecs_autoscaling = true`, or overlapping deployment percentages (`min_healthy > 0` / `max_percent > 100`) until distributed session and indexing coordination are implemented and validated.

## Temporary Deployment Lifecycle & Cost Estimate (`us-east-2`)

### Estimated Costs for Temporary Sessions

| Resource | Rate (`us-east-2`) | 4-Hour Session | 8-Hour Session | 24-Hour Session |
|---|---|---:|---:|---:|
| SageMaker `ml.g5.xlarge` (1 instance) | ~$1.408 / hr | ~$5.63 | ~$11.26 | ~$33.79 |
| ECS Fargate (2 vCPU + 8 GB) | ~$0.1165 / hr | ~$0.47 | ~$0.93 | ~$2.80 |
| Redis EC2 (`t4g.micro` + 8 GB gp3) | ~$0.0095 / hr | ~$0.04 | ~$0.08 | ~$0.23 |
| Internal ALB (hourly + minimal LCUs) | ~$0.0225 / hr + LCUs | ~$0.10 | ~$0.20 | ~$0.60 |
| Public IPv4 (1 ECS task IP + 1 Redis EC2 IP) | $0.005 / hr each | ~$0.04 | ~$0.08 | ~$0.24 |
| CloudFront + VPC Origin (Free Tier covers 1 TB / 10M reqs) | $0.00 within Free Tier | ~$0.00 | ~$0.00 | ~$0.00 |
| Secrets Manager (4 secrets) + ECR + Logs + Bedrock | Usage-dependent | ~$0.30–$1.55 | ~$0.45–$2.05 | ~$0.55–$3.05 |
| **Estimated Total** | | **~$6.60–$7.85** | **~$13.00–$14.60** | **~$38.20–$40.70** |

*Qdrant Cloud (free cluster) and Vercel Hobby ($0) add $0. AWS Budgets sends email alerts only and never stops running resources.*

### Staged Migration Commands (Live Deployment -> Streaming + Redis EC2)

1. **Publish new CPU image (`publish_target=cpu-only`)** via `.github/workflows/ci-cd.yml` on `v4` (`deploy=true`), keeping the live SageMaker `inference_image_uri` unchanged.
2. **Stage 1 — Provision EC2 Redis & Streaming IAM while keeping ECS sidecar running** (`enable_redis_ec2 = true`, `use_external_redis = false`):
   ```bash
   terraform -chdir=infra/terraform plan -out=redis-stage1.tfplan
   terraform -chdir=infra/terraform apply redis-stage1.tfplan
   ```
3. **Populate `code-compass/prod/redis-url` out-of-band and verify Redis via SSM**:
   ```bash
   REDIS_PRIVATE_IP="$(terraform -chdir=infra/terraform output -raw redis_ec2_private_ip)"
   REDIS_PASSWORD="$(openssl rand -hex 24)"
   aws secretsmanager put-secret-value --region us-east-2 \
     --secret-id code-compass/prod/redis-url \
     --secret-string "redis://:${REDIS_PASSWORD}@${REDIS_PRIVATE_IP}:6379/0"
   ```
   Wait ~30s for `code-compass-redis.service` to start on EC2 (`aws ssm start-session --target "$(terraform -chdir=infra/terraform output -raw redis_ec2_instance_id)"` -> `systemctl status code-compass-redis && docker ps`).
4. **Stage 2 — Cut over ECS to External Redis + new Streaming CPU Digest** (set `use_external_redis = true` and update `cpu_image_uri` in `terraform.tfvars`):
   ```bash
   terraform -chdir=infra/terraform plan -out=redis-stage2.tfplan
   terraform -chdir=infra/terraform apply redis-stage2.tfplan
   ```
5. **Redeploy Vercel UI** (`vercel --prod` or Git push to `v4`) so `ui/api/proxy.js` and `ui/src/App.js` serve SSE streaming.
6. **Complete Terraform Teardown**:
   ```bash
   terraform -chdir=infra/terraform destroy
   ```
   `terraform destroy` removes the ECS service/task, Redis EC2 instance + encrypted EBS volume, SageMaker endpoint/config/model, non-empty ECR repositories (`force_delete = true`), CloudFront distribution and VPC origin, internal ALB, private subnets, security groups, Secrets Manager secrets (`recovery_window_in_days = 0`), CloudWatch log groups/alarms, Budgets, and application IAM roles/OIDC provider, while preserving the default VPC, public subnets, Qdrant Cloud, GitHub repository, and Vercel project.
