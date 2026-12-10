# Code Compass — Phase 6A: Pre-Deployment Correctness Audit & AWS Deployment Preparation

**Status**: Pre-deployment audit complete, 3 correctness/capacity findings fixed and test-verified (`150 passed, 23 subtests passed` in `pytest` and `unittest`), real Docker Redis `7.4.8-alpine` validated, live read-only Qdrant Cloud capacity audited, and reviewed single-task Terraform plan generated (`Plan: 8 to add, 1 to change, 1 to destroy`). **Stopped before publishing images or running `terraform apply`**.

---

## 1. Pre-Deployment Audit Findings

### 1.1 Snapshot Correctness & Qdrant Capacity Audit (`vector_store.py`, `rag_system.py`, Live Qdrant Cloud)
- **Verified Safe Invariants**:
  - **Generation-isolated point IDs**: [vector_store.py](file:///Users/sivasanker/Code/code-compass/server/src/vector_store.py#L184-L199) derives deterministic `uuid5(NAMESPACE_URL, f"{repo_key}:{generation}:{idx}:{chunk_hash}")` IDs per indexing attempt, so concurrent indexing workers write completely disjoint points.
  - **Two-step staged publication**: Points stage with `cache_ready=False`, count-checked (`exact=True`) against `expected_count` before `set_payload(..., cache_ready=True, wait=True)`, and re-verified post-activation (`verified_ready_count == staged_count`). Incomplete/failed upserts cannot become queryable and are cleaned up only for their own `staged_generation`.
  - **Incremental embedding reuse**: [rag_system.py](file:///Users/sivasanker/Code/code-compass/server/src/rag_system.py#L1782-L1804) fetches unchanged point vectors by ID (`get_vectors_by_ids`) and re-embeds only changed chunks, independent of Redis leases.
- **Findings Requiring Fixes Before Deployment**:
  1. **Destructive auto-cleanup coupled to single-replica RAM & evictable Redis (`qdrant_retain_generations=2`)**:
     - [rag_system.py](file:///Users/sivasanker/Code/code-compass/server/src/rag_system.py#L1964) previously computed `protected_gens = local_reg.active_generations_for_repo(...)` (single-replica RAM only—blind to other ECS tasks or Redis-backed sessions) while [vector_store.py](file:///Users/sivasanker/Code/code-compass/server/src/vector_store.py#L634-L647) fell back to `retain_extra = 0` and deleted all prior generations when `near_capacity` triggered or when `retain_previous_generations=0` was passed.
     - If Redis evicts session metadata or `near_capacity` triggers during multi-replica activity, active queries pinned to a previous generation would lose Qdrant chunks mid-request.
     - **Resolution**: Added explicit opt-in flag `QDRANT_AUTO_CLEANUP_ENABLED` (`default=false`) so automatic destructive deletion on activation is disabled during initial single-task and early multi-replica deployments.
  2. **Stale worker activation ordering & Redis metadata overwrite risk**:
     - `list_ready_generations` previously sorted by `(activated_at, indexed_at, cache_generation)`, allowing a paused/stale worker activating late (`activated_at` newer, `indexed_at` older) to hijack "latest" over a newer completed snapshot, and `rag_system.py` did not re-check lease preemption or newer `indexed_at` before calling `activate_repository_generation` / `set_repo_metadata`.
     - **Resolution**: Sorted `list_ready_generations` by `(indexed_at, activated_at, cache_generation)`, added `expected_source_revision` + post-activation generation identity verification in `activate_repository_generation`, added `get_indexing_lease_owner`, and gated publication in `_index_repository` on lease non-preemption and `existing_latest["indexed_at"] <= indexed_at_iso`.
  3. **Live Qdrant Cloud capacity & `strict_mode_config` findings (read-only inspection)**:
     - Live collection `code_compass_qwen3_embedding_0_6b_last_token_cache_v2` currently holds **`54,113` points** (`53,765` indexed, `1024`-d float32 Cosine, `on_disk_payload: true`, **`hnsw_config.on_disk: false`**) and **`strict_mode_config.unindexed_filtering_retrieve: false`**.
     - **Finding A (Capacity)**: With `1024`-d float32 vectors + HNSW (`m=16`) resident in RAM (`on_disk: false`, ~4.5–5.0 KB RAM/point), a `900,000`-point guard (~4.05 GB RAM) exceeds typical 1–2 GB Qdrant Cloud clusters. Adjusted `QDRANT_MAX_COLLECTION_POINTS` default to **`180,000`** with non-destructive capacity warnings while `QDRANT_AUTO_CLEANUP_ENABLED=false`.
     - **Finding B (`source_revision` strict index)**: `payload_schema` on live Qdrant currently indexes only `cache_ready`, `repository_key`, and `cache_generation` (not `source_revision`). Writable ECS startup (`_ensure_repository_payload_index`) creates the `source_revision` KEYWORD index once; added a fallback in [vector_store.py](file:///Users/sivasanker/Code/code-compass/server/src/vector_store.py#L460-L478) so `read_only=True` evaluation runners won't fail with Qdrant strict HTTP `400` before Stage 1 ECS startup creates that index.

### 1.2 S3 Artifact Correctness Audit ([artifact_store.py](file:///Users/sivasanker/Code/code-compass/server/src/artifact_store.py), [rag_system.py](file:///Users/sivasanker/Code/code-compass/server/src/rag_system.py))
- **Verified Safe Invariants**:
  - Immutable keys: `{prefix}/{repo_hash}/{commit}/{generation}/ccidx-v1/{retrieval_cfg_sig}/(bundle.zip|manifest.json)`.
  - Two-phase publish (`bundle.zip` then `manifest.json`, both with `IfNoneMatch="*"`): readers query `manifest.json` first, hiding incomplete uploads.
  - Strict validation: `allow_pickle=False` for all 5 `.npy` CSR arrays, exact ZIP member set (`_EXPECTED_BUNDLE_ENTRIES`), compressed cap (`128 MiB`), uncompressed cap (`512 MiB`), SHA-256 verification, and exact repo/commit/generation/config match.
  - Zero S3 calls on warm hits (`LocalIndexRegistry` hit or usable cached `ret:` result); transparent fallback to Qdrant on miss/corruption/outage.
  - **30-day S3 lifecycle expiry safety**: S3 holds only reconstructible lexical caches (`ccidx-v1`); expiration triggers clean Qdrant fallback with zero authoritative data loss.
- **Finding Fixed**:
  - **Missing S3 artifact lazy repair without re-embedding**: Previously `_hydrate_snapshot` reconstructed CPU structures from Qdrant on a missing S3 artifact (`404` / pre-Phase-5 snapshot / post-30d expiry) without writing the repaired `ccidx-v1` artifact back to S3. Added non-blocking daemon backfill `_schedule_artifact_repair` on `404` miss so future cold replicas hydrate from S3 with zero re-embedding and zero query blocking.
  - Added defensive `.get(...)` defaults in `_serialize_chunk` for legacy pre-Phase-5 Qdrant payloads.

### 1.3 ECS Deployment & Memory Readiness Audit ([ecs.tf](file:///Users/sivasanker/Code/code-compass/infra/terraform/ecs.tf), [server_app.py](file:///Users/sivasanker/Code/code-compass/server/server_app.py), [ci-cd.yml](file:///Users/sivasanker/.github/workflows/ci-cd.yml))
- **Graceful `SIGTERM` & SSE drain**: `ecs.tf` configures `stopTimeout = 45` (`> GRACEFUL_SHUTDOWN_SECONDS = 30`). `server_app.py` sets `shutting_down = True` & `shutdown_event.set()`, waits up to `10s` for `active_streams == 0`, then runs `rag_system.close()` (marking in-progress Redis jobs `interrupted` and releasing leases/protection). Interrupted indexing jobs remain safely retryable (`_is_remote_job_active` returns `False` when lease/worker is dead).
- **Task Scale-in Protection**: `_EcsTaskProtection` (`ECS_SCALE_IN_PROTECTION_ENABLED=false` during single-task Stage 1) uses `ECS_AGENT_URI/task-protection/v1/state` with bounded `ExpiresInMinutes=15`, periodic 20s renewal during indexing, and balanced refcount release in `finally` / `close()`.
- **Local Memory Budget Adjusted (`2 GiB -> 1 GiB` index cache cap)**: Based on Phase 5 `tracemalloc` measurements (`194 MB` peak on load / `~541 MB` live heap structures vs ~120 MB raw estimated strings/arrays), Python heap overhead is ~2–2.5x `estimate_chunks_bytes`. Tightened `LOCAL_INDEX_MAX_BYTES` from `2,147,483,648` to **`1,073,741,824` (`1 GiB`)** so retained indexes (~`2.2–2.5 GB` real RSS) + `2` concurrent hydrations + `2` indexing jobs + HTTP buffers remain safely inside the `8 GB` Fargate task.
- **ECS Capacity Ownership**: Preserves `ecs_desired_count = 1`, `enable_ecs_multi_replica = false`, `enable_ecs_autoscaling = false`, and `lifecycle { ignore_changes = [desired_count] }` cleanly.

---

## 2. Corrective Changes Applied

1. [config.py](file:///Users/sivasanker/Code/code-compass/server/src/config.py) & [.env.example](file:///Users/sivasanker/Code/code-compass/server/.env.example): Added `QDRANT_AUTO_CLEANUP_ENABLED=false`, lowered `QDRANT_MAX_COLLECTION_POINTS` default to `180_000`, lowered `LOCAL_INDEX_MAX_BYTES` default to `1_073_741_824`.
2. [vector_store.py](file:///Users/sivasanker/Code/code-compass/server/src/vector_store.py): Added `prune_old_generations` + `expected_source_revision` verification in `activate_repository_generation`, sorted `list_ready_generations` by `indexed_at` first, added read-only strict-mode fallback for `source_revision` lookup, and defaulted capacity target to `180_000`.
3. [redis_cache.py](file:///Users/sivasanker/Code/code-compass/server/src/redis_cache.py): Added `get_indexing_lease_owner`.
4. [rag_system.py](file:///Users/sivasanker/Code/code-compass/server/src/rag_system.py): Passed `prune_old_generations=settings.qdrant_auto_cleanup_enabled` and `expected_source_revision`, added pre-activation stale-lease and newer-generation guard, added non-blocking lazy S3 artifact repair (`_schedule_artifact_repair`), and hardened `_serialize_chunk`.
5. [ecs.tf](file:///Users/sivasanker/Code/code-compass/infra/terraform/ecs.tf) & [variables.tf](file:///Users/sivasanker/Code/code-compass/infra/terraform/variables.tf): Wired `QDRANT_AUTO_CLEANUP_ENABLED=false`, `QDRANT_MAX_COLLECTION_POINTS=180000`, and `LOCAL_INDEX_MAX_BYTES=1073741824`.
6. Tests added: [test_redis_748_phase6a.py](file:///Users/sivasanker/Code/code-compass/server/tests/test_redis_748_phase6a.py) (real Docker `redis:7.4.8-alpine`) and `test_phase6a_auto_cleanup_disabled_stale_worker_guard_and_lazy_s3_repair` in [test_distributed_phase5.py](file:///Users/sivasanker/Code/code-compass/server/tests/test_distributed_phase5.py).

---

## 3. Test Results

- **Full Backend Pytest (`pytest -v`)**: **`150 passed, 23 subtests passed`** (`0 failed`) in `43.09s`.
- **CI `unittest` Runner (`python -m unittest discover -s tests`)**: **`150 tests OK`** (`0 failed`) in `41.435s`.
- **Real Isolated Redis `7.4.8-alpine` (`256mb`, `allkeys-lru`, no persistence)**:
  - Verified `WATCH`/`MULTI`/`EXEC` CAS mutations, 8-thread concurrent `conv:` updates, `request_id` idempotency, 3600s sliding TTL + 86400s `hard_expires_at` clamp, Lua lease renew/release ownership, Lua sliding-window shared rate limiting across 2 clients, `FLUSHDB` eviction, real container `docker pause`/`unpause` outage (`RedisUnavailableError` on session/state, fail-open `None` on perf cache), and intact Qdrant snapshot recovery after full Redis wipe.
- **Deployment Contract Tests (`pytest server/tests/test_deployment_contract.py -q`)**: `19 passed`.
- **Terraform Check**: `terraform fmt -check -recursive infra/terraform` (exit `0`) and `terraform -chdir=infra/terraform validate` (`Success! The configuration is valid.`).

---

## 4. Remaining Correctness Risks & Operational Limits

1. **Outage Local Fallback Rate-Limit Ceiling**: During a Redis outage, shared global/session rate limits (`check_rate_limit` returning `("unavailable", False)`) fall back per replica to `max(1, limit // 3)` in local memory (`server_app.py`) plus `_QUERY_SEMAPHORE=16` / `_INDEX_SEMAPHORE=8`. Under `N` future replicas during a Redis outage, aggregate throughput scales up to `N * (limit // 3)`, though stateful session/index-mutation endpoints already fail closed (`503 session_store_unavailable`) during Redis outages.
2. **Qdrant Collection Growth While `QDRANT_AUTO_CLEANUP_ENABLED=false`**: Disabling automatic generation deletion guarantees active queries never lose snapshots if Redis evicts session records, but re-indexing repeatedly will accumulate older generations toward the ~180k–220k vector RAM envelope of the 1 GB Qdrant Cloud node until manually/scheduled pruned. Monitor `total_vectors` via Qdrant telemetry.
3. **Unvalidated Live AWS Network Paths Until Stage 1 Deployment**: Real VPC Redis RTT, S3 GET throughput, Qdrant Cloud WAN pagination, and Bedrock/SageMaker TTFT remain verified in Phase 6B rather than local emulators.

---

## 5. Retrieval Quality Comparison & Replay Verification Commands

### Why Phase 5 Local Metrics Differed From Phase E AWS Baseline
- **Phase 5 local harness (`Hit@8 = 1.0`, `MRR@8 = 0.8083`)**: Evaluated 120 synthetic queries over a single generated 120-module (~360-chunk) repository (`phase5org/bench-app`) using explicit symbol names (`process_workflow_mod_XXX`), `LocalInferenceServer` 64-d hash-projection vectors, and keyword-overlap reranking. That benchmark establishes **100.0% functional parity** (`Top-8 agreement = 1.0`, `BM25 max diff = 0.0`) before and after `ccidx-v1` S3 serialization — **not** production retrieval accuracy.
- **Pinned Phase E AWS baseline (`Hit@8 = 0.8917`, `MRR@8 = 0.7024`)**: Evaluated 120 real developer natural-language queries across `Documenso`, `FastAPI`, and `Django` (`~54k` real chunks in Qdrant Cloud `code_compass_qwen3_embedding_0_6b_last_token_cache_v2`) using live SageMaker `Qwen3-Embedding-0.6B` (1024-d) and `Qwen3-Reranker-0.6B`. Never equate synthetic parity scores with pinned AWS retrieval benchmarks.

### Exact Replay Commands (Execute After Phase 6B Single-Task Deploy)
```bash
# 1. Original Pinned 120-Question Retrieval Evaluation (read-only against Qdrant + SageMaker, $0 Bedrock):
python server/evals/run_aws_baseline_benchmark.py phase-e \
  --region us-east-2 \
  --eval-collection code_compass_qwen3_embedding_0_6b_last_token_cache_v2 \
  --corpus-manifest server/evals/fixtures/phase2c_corpus_manifest.json

# 2. Live ECS End-to-End Verification (Cold Hydration, Warm-Cache vs Uncached Query, Streaming TTFT, Redis Lookup):
python server/evals/run_aws_baseline_benchmark.py phase-b \
  --region us-east-2 \
  --backend-url https://d3elo6et26dlwl.cloudfront.net \
  --allow-paid-bedrock --allow-mutating-index

# 3. Live Multi-Client Concurrency Latency (Warm-cache, Uncached, Streaming TTFT, Redis Lookup via CloudFront/ALB):
python server/evals/run_aws_baseline_benchmark.py phase-c-d \
  --region us-east-2 \
  --backend-url https://d3elo6et26dlwl.cloudfront.net \
  --clients 1,2 --requests-per-client 5 --max-paid-requests 20 \
  --allow-paid-bedrock

# 4. Offline CPU Hydration & S3 Format Microbenchmark (no cloud cost):
python server/evals/benchmark_hydration_and_artifacts.py > /tmp/hydration_check.json
```
*(In-VPC ECS-to-S3 vs ECS-to-Qdrant cold load timings, full/incremental indexing S3 publish overhead, and peak task memory should be captured directly from ECS CloudWatch logs `operation=s3_artifact_publish` / `operation=s3_artifact_load` / `ContainerInsights` during Stage 1 verification.)*

---

## 6. Reviewed Terraform Plan Summary (`enable_s3_index_artifacts = true`, Single Task)

Command run (read-only):
`terraform -chdir=infra/terraform plan -no-color -var="enable_s3_index_artifacts=true"`

- **Plan totals**: **`8 to add, 1 to change, 1 to destroy`** (0 unintended replacements; EC2 Redis instance, Redis URL secret, SageMaker endpoint/autoscaling, CloudFront, ALB, and VPC untouched).
- **Planned resources**:
  - `+ aws_s3_bucket.index_artifacts[0]`: `code-compass-prod-index-artifacts-592937488537` (`force_destroy = true`, `us-east-2`)
  - `+ aws_s3_bucket_ownership_controls.index_artifacts[0]` (`BucketOwnerEnforced`)
  - `+ aws_s3_bucket_public_access_block.index_artifacts[0]` (all 4 public blocks `true`)
  - `+ aws_s3_bucket_server_side_encryption_configuration.index_artifacts[0]` (`AES256`, bucket key `true`)
  - `+ aws_s3_bucket_policy.index_artifacts[0]` (explicit `Deny` on `aws:SecureTransport = false`)
  - `+ aws_s3_bucket_lifecycle_configuration.index_artifacts[0]` (abort multipart in `1d`, expire `index-artifacts/*` in `30d`)
  - `+ aws_iam_role_policy.ecs_task_s3_artifacts[0]` (`ReadWriteS3IndexArtifacts` scoped to `code-compass-prod-index-artifacts-592937488537/index-artifacts/*`)
  - `-/+ aws_ecs_task_definition.api[0]`: Revision `3 -> 4` adding env vars `S3_INDEX_ARTIFACTS_ENABLED="true"`, `S3_INDEX_BUCKET="code-compass-prod-index-artifacts-592937488537"`, `S3_INDEX_PREFIX="index-artifacts"`, `LOCAL_INDEX_MAX_BYTES="1073741824"`, `MAX_CONCURRENT_HYDRATIONS="2"`, `QDRANT_RETAIN_GENERATIONS="2"`, `QDRANT_AUTO_CLEANUP_ENABLED="false"`, `QDRANT_MAX_COLLECTION_POINTS="180000"`, `ECS_SCALE_IN_PROTECTION_ENABLED="false"`.
  - `~ aws_ecs_service.api[0]`: In-place update pointing to task definition revision `4` (`desired_count` remains `1`).

---

## 7. Exact Single-Task Deployment & Live Verification Sequence (Phase 6B)

> **Do not run until ready to deploy live.** GPU SageMaker image must NOT be rebuilt or pushed.

### Step A: Publish CPU-Only Image via GitHub Actions
In GitHub -> **Actions -> `CI/CD Pipeline` -> `Run workflow`** on branch `v4`:
- `deploy`: **`true`**
- `publish_target`: **`cpu-only`** *(skips uploading/pushing `code-compass-inference`; preserves live SageMaker digest)*
Copy the immutable `cpu_image_uri` printed in the workflow summary (`592937488537.dkr.ecr.us-east-2.amazonaws.com/code-compass-cpu@sha256:<digest>`).

### Step B: Prepare `infra/terraform/terraform.tfvars` & Apply Single-Task Stage 1
Update `infra/terraform/terraform.tfvars`:
```hcl
cpu_image_uri                  = "592937488537.dkr.ecr.us-east-2.amazonaws.com/code-compass-cpu@sha256:<NEW_DIGEST>"
enable_s3_index_artifacts      = true
enable_ecs_scale_in_protection = false
enable_ecs_multi_replica       = false
enable_ecs_autoscaling         = false
ecs_desired_count              = 1
```
Then apply:
```bash
terraform -chdir=infra/terraform plan -out=phase6b.tfplan
terraform -chdir=infra/terraform apply phase6b.tfplan
```

### Step C: Live AWS Verification Commands (Post-Apply)
```bash
# 1. Verify ECS task healthy on revision 4 with Desired=1, Running=1 and SageMaker untouched:
aws ecs describe-services --region us-east-2 --cluster code-compass-cluster --services code-compass-api \
  --query 'services[0].{status:status,desired:desiredCount,running:runningCount,taskDef:taskDefinition}'
aws sagemaker describe-endpoint --region us-east-2 --endpoint-name code-compass-inference \
  --query '{status:EndpointStatus,variant:ProductionVariants[0].CurrentInstanceCount}'

# 2. Verify CloudFront -> ALB -> ECS /api/health and Redis / S3 connectivity:
curl -sS https://d3elo6et26dlwl.cloudfront.net/api/health
aws logs tail /ecs/code-compass-api --region us-east-2 --since 10m --filter-pattern "Qdrant"
aws s3 ls "s3://$(terraform -chdir=infra/terraform output -raw s3_index_artifact_bucket_name)/index-artifacts/" --recursive

# 3. Verify SageMaker / Redis telemetry unchanged + run pinned eval + Phase B smoke check:
python server/evals/run_aws_baseline_benchmark.py phase-e --region us-east-2 --eval-collection code_compass_qwen3_embedding_0_6b_last_token_cache_v2
```

---

## 8. Migration and Rollback Instructions

- **Zero-Downtime Migration**: Existing Qdrant snapshots in `code_compass_qwen3_embedding_0_6b_last_token_cache_v2` are read-compatible; ECS startup creates the `source_revision` payload index automatically. Missing S3 artifacts for existing repos are lazily generated in the background upon first cold hydration without re-embedding.
- **Fast Config Rollback**: Set `enable_s3_index_artifacts = false` and revert `cpu_image_uri` to the Phase 4 digest (`sha256:e6372a949050472f57fabfd506d6ace5a7ee7d37d142f1ebb64877968090ef6d`) in `terraform.tfvars`, keep `ecs_desired_count = 1`, `enable_ecs_multi_replica = false`, and run `terraform apply`. Because `force_destroy = true` and S3 stores only disposable caches, rollback destroys only the artifact bucket and restores Phase 4 ECS task config with zero Qdrant or Redis data loss.
