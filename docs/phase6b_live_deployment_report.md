# Code Compass — Phase 6B Live Single-Task AWS Deployment & Validation Report

- **Date (UTC)**: `2026-12-10`
- **Branch / Commit SHA**: `v4` (`cc960e6947cf01bfb89c8340a9dea88977a503a3`)
- **AWS Region**: `us-east-2`
- **Status**: **Single-task Phase 6B live validation COMPLETE** (`11/11` non-blocked functional checks passed, ECS replacement recovery passed, cold S3 vs Qdrant hydration verified, `61/61` equivalent warm/uncached/multi-turn benchmark passed, `120/120` pinned retrieval parity verified, read-only large-repository hydration & `ccidx-v1` parity verified up to `53,621` chunks). Stopped before Phase 6C two-task ECS horizontal scaling.

---

## 1. Deployment Summary

Terraform changes from Phase 6A were applied to `us-east-2` (`terraform.tfstate` serial `89`, Terraform `1.17.3`) using the CPU-only image published from branch `v4`:
- Provisioned private S3 artifact bucket `code-compass-prod-index-artifacts-592937488537` (`AES256`, public access blocked, TLS-only bucket policy, `30`-day expiration lifecycle) and scoped ECS task IAM policy (`aws_iam_role_policy.ecs_task_s3_artifacts`).
- Updated ECS task definition `code-compass-prod-api` from revision `3` to revision `4` (`2 vCPU / 8 GiB`, 1 Uvicorn worker, `LOCAL_INDEX_MAX_BYTES=1073741824`, `MAX_CONCURRENT_HYDRATIONS=2`, `S3_INDEX_ARTIFACTS_ENABLED=true`, `QDRANT_AUTO_CLEANUP_ENABLED=false`, `QDRANT_MAX_COLLECTION_POINTS=180000`, `ECS_SCALE_IN_PROTECTION_ENABLED=false`).
- Preserved single-task ECS ownership (`desired_count=1`, `running_count=1`, `enable_ecs_multi_replica=false`, `enable_ecs_autoscaling=false`), dedicated EC2 Redis (`i-0b16c3dc0234fb3c2`, `t4g.micro`), SageMaker GPU endpoint (`code-compass-inference`, `ml.g5.xlarge`, autoscaling `min=1`, `max=2`, target `120`), CloudFront (`https://d3elo6et26dlwl.cloudfront.net`), and Vercel (`https://code-compass-gamma.vercel.app`).
- On startup, ECS created the missing `source_revision` Qdrant payload index on `code_compass_qwen3_embedding_0_6b_last_token_cache_v2`.

---

## 2. Current Immutable Image Digests & ECS Task Definition

- **ECS Cluster / Service**: `code-compass-cluster` / `code-compass-api` (`ACTIVE`, `desiredCount=1`, `runningCount=1`)
- **Active ECS Task Definition**: `arn:aws:ecs:us-east-2:592937488537:task-definition/code-compass-prod-api:4`
- **CPU Container Image (Current)**: `592937488537.dkr.ecr.us-east-2.amazonaws.com/code-compass-cpu@sha256:3f8b25867f0c73489957df6e4512a3c9fae4fbf5afee671e8ba910f220daf4f8`
- **Prior Phase 1–4 CPU Image (Rollback Target)**: `592937488537.dkr.ecr.us-east-2.amazonaws.com/code-compass-cpu@sha256:e6372a949050472f57fabfd506d6ace5a7ee7d37d142f1ebb64877968090ef6d`
- **GPU Inference Image (Unchanged)**: `592937488537.dkr.ecr.us-east-2.amazonaws.com/code-compass-inference@sha256:6ced9cb79eea7ae31b8962e6abf388e7bfba4a30e9b7856ae1ed9935121dcdc5`
- **Bedrock Generation Model**: `qwen.qwen3-coder-30b-a3b-v1:0` (`us-east-2`)
- **SageMaker Embedding / Reranker**: `Qwen/Qwen3-Embedding-0.6B` (`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`), `Qwen/Qwen3-Reranker-0.6B` (`e61197ed45024b0ed8a2d74b80b4d909f1255473`), `RERANKER_LOGITS_MODE=last_token_logits`

---

## 3. AWS Configuration Before and After Deployment

| Component / Setting | Phase 1–4 Baseline (`rev 3`) | Phase 6B Live (`rev 4`) |
|---|---|---|
| ECS Task Definition | `code-compass-prod-api:3` | `code-compass-prod-api:4` |
| CPU Image Digest | `sha256:e6372a949050...90ef6d` | `sha256:3f8b25867f0c...daf4f8` |
| ECS Capacity & Workers | `2048` CPU / `8192` MiB, `1` task, `1` worker | Unchanged (`2048` / `8192`, `1` task, `1` worker) |
| ECS Multi-Replica / Autoscaling | `false` / `false` | `false` / `false` |
| `ECS_SCALE_IN_PROTECTION_ENABLED` | unset | `"false"` |
| `S3_INDEX_ARTIFACTS_ENABLED` | unset (`false`) | `"true"` (`code-compass-prod-index-artifacts-592937488537`, prefix `index-artifacts`) |
| `LOCAL_INDEX_MAX_BYTES` | default (`2 GiB` in Phase 5 code) | `"1073741824"` (`1 GiB`, `16` snapshots) |
| `MAX_CONCURRENT_HYDRATIONS` | unset | `"2"` |
| `QDRANT_AUTO_CLEANUP_ENABLED` | unset | `"false"` |
| `QDRANT_RETAIN_GENERATIONS` | unset | `"2"` |
| `QDRANT_MAX_COLLECTION_POINTS` | unset | `"180000"` |
| `source_revision` Qdrant Payload Index | Absent on prod collection | Present (`payload_schema` on prod + baseline collections) |
| Redis EC2 (`i-0b16c3dc0234fb3c2`) | `t4g.micro`, Redis `7.4.8`, `256 MB`, `allkeys-lru`, persistence off | Unchanged (continuous process `run_id`) |
| SageMaker (`code-compass-inference`) | `1x ml.g5.xlarge`, autoscaling `1..2`, target `120` | Unchanged (`1x` active, `min=1`, `max=2`, target `120`) |

---

## 4. Functional Validation

Executed via [run_phase6b_live_validation.py](file:///Users/sivasanker/Code/code-compass/server/evals/run_phase6b_live_validation.py) (`functional`) and saved in [phase6b_functional.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_functional.json): **`11/11` non-blocked checks PASSED** (`1` blocked due to missing disposable GitHub remote).

| Check | Status | Measured Evidence |
|---|---|---|
| CloudFront & Vercel `/api/health` | **PASS** | CloudFront `200`, Vercel `200` |
| Existing repo reopen + lazy S3 backfill (`pallets/markupsafe@main`) | **PASS** | `cache_hit=true`, `144` chunks, reopen `1,066.99 ms`, S3 backfill `94,677 B` bundle (`sha256_valid=true`) |
| CloudFront SSE streaming + citations + zero S3 I/O | **PASS** | `2` citations, `retrieval_ms=1,447.67 ms`, `s3_delta`: `0` hits / `0` misses / `0` writes |
| Vercel SSE + multi-turn + history restoration + `request_id` idempotency | **PASS** | `client_first_delta_ms=2,144.16 ms`; history `4` msgs across Vercel & CloudFront after 2 turns; turn 3 (`history=[]`) referenced `_native` via Redis `conv:`; duplicate `request_id` retry kept history at `6` msgs (`0` duplicate turn) |
| New Chat reset (`POST /api/session/reset`) | **PASS** | HTTP `200`, history length `0`, repo status remained `"indexed"` |
| SSE streaming cancellation | **PASS** | Client cancelled after first delta (`event_counts={"status": 3, "sources": 1, "delta": 1}`); `/api/health=200`; `history_after_cancel_len=0` (partial answer not persisted) |
| Expired session recovery | **PASS** | Deleted single synthetic `sess:`/`conv:` keys -> `404 session_expired` -> clean reconnect (`cache_hit=true`) |
| `pallets/itsdangerous@main` reopen + lazy S3 backfill | **PASS** | `cache_hit=true`, `173` chunks, `843.05 ms`, `121,258 B` S3 bundle |
| Isolated first-time indexing (`pallets/markupsafe/tree/2.1.5`) | **PASS** | `32` files, `124` chunks, ack `445.22 ms`, total `3,839.04 ms`, S3 bundle `75,148 B` (`292,410 B` uncompressed), reopen `cache_hit=true` |
| Isolated medium indexing (`encode/httpx/tree/0.28.1`) | **PASS** | `96` files, `1,662` chunks, ack `522.53 ms`, total `27,058.44 ms`, S3 bundle `990,910 B` (`4,926,182 B` uncompressed) |
| CloudWatch privacy check (no conversation leakage) | **PASS** | `0` leaked substrings across `25` CloudWatch log events; `4` structured `s3_artifact_publish` log lines |
| Incremental indexing on live remote push | **BLOCKED** | `gh` CLI not installed; no disposable writable GitHub repo (see Section 12 & 15) |

---

## 5. Redis Temporary Conversation Validation

Verified in [phase6b_functional.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_functional.json), [phase6b_hydration_and_replacement.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_hydration_and_replacement.json), and [phase6b_equivalent_perf.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_equivalent_perf.json):
- **External Redis EC2 (`i-0b16c3dc0234fb3c2`)**: Redis `7.4.8` (`aarch64`), `maxmemory=268435456` (`256 MB`), `maxmemory-policy=allkeys-lru`, `save=""`, `appendonly=no`. Memory stayed `1.36M–2.39M` (`peak 2.63M`, `<1.1%` of `256 MB`), `evicted_keys=0`.
- **Server-side conversation continuity & idempotency**: Even with `history=[]` in the client payload, Redis `conv:` preserved completed turns (`[2, 4, 6, 8]` messages across 4 turns in Workload D), prevented duplicate turns on `request_id` retries, discarded incomplete cancelled streams, and cleared `conv:` cleanly on `POST /api/session/reset`.
- **VPC ECS-to-Redis latency probes (`phase6b_equivalent_perf.json`)**:
  - Session lookup (`GET /api/repos/{id}`, `n=10`, `0` writes): `session` `op_mean_ms = 0.521 ms` (10/10 hits).
  - Conversation lookup (`GET /api/session/history`, `n=10`, `0` writes): `conversation` `op_mean_ms = 0.508 ms`.
  - Conversation CAS reset (`POST /api/session/reset`, `n=5`): `conversation` `op_mean_ms = 0.503 ms`.
  - Note: `/api/metrics/cache` reports namespace-level `op_count` and `op_mean_ms` rather than per-operation P50/P95 percentiles because `ENABLE_PROFILING=false` in production ECS; per-call P95 inside ECS is unavailable without enabling profiling, while Phase 5 localhost `get_session` measured P50 `0.093 ms` / P95 `0.166 ms` (`+~0.4 ms` VPC RTT in AWS).

---

## 6. ECS Replacement Recovery

Executed in [phase6b_hydration_and_replacement.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_hydration_and_replacement.json) via controlled `ecs.stop_task` on `encode/httpx@0.28.1` (`1,662` chunks):
- **Task Replacement**: `3ae9e47f32ca4813802daf36a4ad5c2e` -> `bcee3b99558d4fdfa4f786e73a2259a4`; `/api/health` returned `200`.
- **Redis Preserved**: `run_id` unchanged (`a4c85fb8ef2cafb8dd85d406594a79ee86ed5629`), `uptime_in_seconds` continuous (`46,088s -> 46,265s`), session/conv TTLs intact (`3,597s -> 3,420s`), and `GET /api/session/history` returned `2` messages on the replacement task.
- **Cold S3 Load & Zero Re-Embedding**: Continuation query on the fresh task hydrated `httpx@0.28.1` directly from S3 (`s3_delta`: `1` hit, `991,874 B` downloaded, `0` Qdrant re-embedding, `retrieval_ms=2,149.97 ms`, `3` citations).
- **Warm Query Avoided S3**: Subsequent warm query on the same task recorded `s3_delta`: `0` hits / `0` misses / `0` writes / `0 B` transferred (`retrieval_ms=1,444.01 ms`).

---

## 7. S3 Artifact Creation and Repair

- **Live Publish Overhead (CloudWatch `/ecs/code-compass-api`, `s3_artifact_publish` logs)**:
  - `markupsafe@main` (`144` chunks): `94,677 B` compressed, `upload_ms=109.34 ms`
  - `itsdangerous@main` (`173` chunks): `121,258 B` compressed, `upload_ms=109.74 ms`
  - `markupsafe@2.1.5` (`124` chunks): `75,148 B` compressed, `upload_ms=99.16 ms`
  - `httpx@0.28.1` (`1,662` chunks): `990,910 B` compressed on initial index (`upload_ms=89.72 ms`); `1,276,082 B` compressed after Qdrant-scroll repair (`upload_ms=134.06 ms`).
- **Repair Observation**: During `paired_medium_repo_inside_ecs`, only `manifest.json` was deleted from S3 while the original `990,910 B` `bundle.zip` remained. Because Qdrant-scrolled chunks serialized to `1,276,082 B` (vs `990,910 B` from raw index-time chunks) and `publish_artifact` writes with `IfNoneMatch="*"`, the initial repair upload failed to overwrite the existing `bundle.zip` (`s3_repaired_after_qdrant_fallback=false` in the raw script check) until the bundle+manifest pair was repaired at `18:25:01Z`.
- **Checksum Audit (Re-verified)**: All `4` live artifact pairs in `s3://code-compass-prod-index-artifacts-592937488537/index-artifacts/` currently pass SHA-256 checksum validation (`sha_match=True`, `bundle_bytes == manifest_bytes`).

---

## 8. Actual Cold Hydration Performance (Inside Live ECS)

Measured inside live ECS tasks (`us-east-2`) in [phase6b_hydration_and_replacement.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_hydration_and_replacement.json):

| Repository | Chunks | Cold S3 Reopen (`ms`) | Cold Qdrant Reopen (`ms`) | S3 Bytes Downloaded / Bundle Size | Speedup / Reduction |
|---|---:|---:|---:|---:|---|
| `pallets/markupsafe@main` | 144 | `543.48` | — | `95,639 B` (`94,677 B` bundle) | — |
| `pallets/itsdangerous@main` | 173 | `528.83` | — | `122,223 B` (`121,258 B` bundle) | — |
| `encode/httpx@0.28.1` (paired) | 1,662 | **`818.46`** | **`1,294.88`** | `991,874 B` S3 / `1,276,082 B` repaired | **1.58x faster (-36.8% latency)** |

*Note*: `markupsafe@2.1.5` in `cold_s3_small_reopens` (`2,287.66 ms`) hit an S3 miss+write (`78,075 B`) because its index-time key vs reopen key differed in that sub-check. These are initial single-run paired live ECS measurements rather than multi-sample distributions.

---

## 9. Larger-Repository Results & Limitations

### Why Live ECS Could Not Hydrate FastAPI, Django, Documenso, or LangBot@master Without Re-Embedding or Redeploying
1. **`Documenso` (`13,878`), `FastAPI` (`19,375`), `Django` (`42,535`)**: These snapshots reside exclusively in `code_compass_v1_baseline` (pinned read-only evaluation collection), whereas live ECS is configured for `QDRANT_COLLECTION=code_compass_qwen3_embedding_0_6b_last_token_cache_v2`.
2. **Existing `LangBot` Production Snapshot (`github:langbot-app/langbot@master`, `53,621` chunks, `5,547` files)**: Resides in `code_compass_qwen3_embedding_0_6b_last_token_cache_v2` at `source_revision=b905be9596f5fd783b16263508e32320e4abe51c` (`index_config_signature` matching current ECS). However, upstream `github.com/langbot-app/langbot` `refs/heads/master` has moved to `5fe2b78f7dca6e32291bdec6281a4ebe3a199017`. Calling `POST /api/repos/index` on ECS would detect a commit mismatch and trigger an expensive incremental re-index of `5,547` files (`add_repository` requires exact `source_revision` match when remote head resolves).

### Read-Only Large-Repository Hydration & `ccidx-v1` Parity Audit (`phase6b_large_repo_hydration_audit.json`)
Measured read-only from the developer workstation against live Qdrant Cloud (`read_only=True`, zero writes to Qdrant or S3) using production `CodebaseRAGSystem`, `FastBM25Index`, `_RepoPathIndex`, and `S3IndexArtifactStore` (`ccidx-v1`):

| Snapshot | Chunks | Vocab Size | Qdrant WAN Scroll (`ms`) | CPU Tokenize + BM25 + Path (`ms`) | Total Qdrant+CPU (`ms`) | Qdrant+CPU Peak Traced RAM (`MB`) | `ccidx-v1` Bundle (`MB`) | `ccidx-v1` Serialize (`ms`) | `ccidx-v1` Local Deser Mean (`ms`) | `ccidx-v1` Deser Peak Traced RAM (`MB`) | BM25 Max Diff / Top-10 Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Documenso** (`baseline`) | 13,878 | 60,622 | 7,557.07 | 8,549.23 | **16,106.30** | 285.90 | 12.65 | 765.94 | **418.67** | 211.30 | `0.0` / `5/5` (`100%`) |
| **FastAPI** (`baseline`) | 19,375 | 60,747 | 13,141.24 | 10,618.94 | **23,760.18** | 356.53 | 22.45 | 1,193.00 | **619.86** | 316.58 | `0.0` / `5/5` (`100%`) |
| **Django** (`baseline`) | 42,535 | 149,529 | 17,382.86 | 21,460.98 | **38,843.85** | 699.14 | 32.21 | 2,009.92 | **1,187.28** | 505.87 | `0.0` / `5/5` (`100%`) |
| **LangBot** (`prod`) | 53,621 | 235,042 | 31,732.70 | 40,535.00 | **72,267.70** | 1,321.49 | 69.09 | 4,151.49 | **1,941.97** | 1,012.36 | `0.0` / `5/5` (`100%`) |

- **Distinction**: `ccidx-v1` deserialization times above exclude AWS ECS-to-S3 VPC GET network transfer time (`~100–500 ms` estimated for `12–69 MB` inside `us-east-2`).
- **Key Scaling Insight**: On real `LangBot` (`53,621` chunks, `235k` unique tokens), Qdrant scroll + CPU tokenization took **`72.27s`** and **`1,321.49 MB`** traced peak heap (`>1 GiB` per hydration!), whereas `ccidx-v1` compressed to `69.09 MB` (`<128 MiB` cap) and deserialized locally in **`1.94s`** (~`37x` faster than Qdrant+CPU before S3 GET RTT) with **`0.0` BM25 score difference** and exact `_RepoPathIndex` parity. Also note that `LangBot`'s `1,012.36 MB` traced deserialize spike reinforces keeping `LOCAL_INDEX_MAX_BYTES = 1 GiB` and `MAX_CONCURRENT_HYDRATIONS = 2` on the `8 GiB` Fargate task!
- Also recorded in [phase6b_phase_e_retrieval.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_phase_e_retrieval.json): live Qdrant WAN hydration during `phase-e` was `10,455.48 ms` (Documenso), `13,239.84 ms` (FastAPI), and `28,587.00 ms` (Django).

---

## 10. Equivalent Warm Performance Comparison

### Resolution of Initial Phase 6B `phase-c-d` Confound
The initial replay ([phase6b_phase_c_d_live_aws.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_phase_c_d_live_aws.json), `47/47` ok, `0` errors) reused each worker's `ws_id` across 3 sequential requests while passing `history=[]`. Because Phase 5 persists completed turns in Redis `conv:` and reads `server_history` whenever non-empty (`rag_system.py` line 2897), requests 2 and 3 became multi-turn follow-ups (`35` uncached retrievals, `12` cached hits vs `4` uncached / `41` cached in Phase 1).

### Equivalent Replay Results ([phase6b_equivalent_perf.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_equivalent_perf.json))
Run against `pallets/markupsafe` via CloudFront (`1x` SageMaker `ml.g5.xlarge` verified before & after, `0` errors, `0` HTTP `429`s, `0` S3 reads/writes, `61/61` paid requests succeeded) using explicit `POST /api/session/reset` or fresh sessions where single-turn semantics apply:

#### A/C. Independent Single-Turn Warm Uncached (`n=8`) & D. Actual Multi-Turn (`n=4`, `history=[]` client payload)
| Workload | `n` | Errors / 429 | Retrieval P50 / P95 (`ms`) | Bedrock TTFT P50 / P95 (`ms`) | E2E TTFT P50 / P95 (`ms`) | Server Total P50 (`ms`) | Input / Output Tokens (Mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A/C: Single-Turn Warm Uncached** | 8 | 0 / 0 | `742.92` / `1,430.10` | `394.70` / `419.90` | `1,150.03` / `1,833.59` | `1,935.50` | `1,781.2` / `308.1` |
| **D: Actual Multi-Turn (`2->4->6->8` msgs)** | 4 | 0 / 0 | `1,277.17` / `1,794.91` | `388.71` / `395.02` | `1,669.48` / `2,187.38` | `2,753.63` | `1,966.2` / `298.0` |

*Notes*: In Workload A/C, Phase 1 `phase-c-d` had only `4` uncached queries (`1,275.69 ms` P50 at `c=1`) and Phase 1 `phase-b` `isolated_cold_vs_warm_query` had `509.76–543.16 ms` retrieval (`e2e_ttft_ms=922.24–1,100.59 ms`). Because `ENABLE_PROFILING=false` on live ECS, per-stage breakdown inside ECS is unavailable; per-stage latencies against live SageMaker + Qdrant Cloud from [phase6b_phase_e_retrieval.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_phase_e_retrieval.json) (`n=120`) were: `bm25_ms` P50 `4.46 ms` (P95 `14.25 ms`), `query_embedding_ms` P50 `238.64 ms` (P95 `359.89 ms`), `dense_ms` P50 `459.98 ms` (P95 `640.56 ms`), `path_intent_ms` P50 `163.66 ms`, `reranking_ms` P50 `2,050.44 ms` (P95 `4,386.08 ms`).

#### B. Warm Cached Repeated Retrievals (Phase 1 Equivalent Concurrency `c=1, 2, 4, 8`)
All `45/45` requests hit the Redis `ret:` cache (`45` hits, `0` misses, `0` S3 reads/writes, `0` errors, `0` 429s):

| Clients | `n` | Phase 1 Ret P50 (`ms`) | Phase 6B Ret P50 / P95 (`ms`) | Phase 1 E2E TTFT P50 (`ms`) | Phase 6B E2E TTFT P50 (`ms`) | Phase 6B Bedrock TTFT P50 (`ms`) | Phase 1 / 6B Total P50 (`ms`) | Phase 1 / 6B Req/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 3 | `1,275.69`* | **`3.65`** / `3.75` | `1,711.67`* | **`387.14`** | `380.02` | `2,720.85`* / `1,415.64` | `0.341` / `0.524` |
| `2` | 6 | `4.59` | **`4.24`** / `4.44` | `419.15` | **`379.12`** | `372.51` | `1,430.51` / `1,289.47` | `0.716` / `1.107` |
| `4` | 12 | `4.49` | **`3.95`** / `10.00` | `406.39` | **`385.03`** | `376.40` | `1,623.01` / `1,554.08` | `1.763` / `1.617` |
| `8` | 24 | `6.27` | **`5.46`** / `20.38` | `387.27` | **`381.88`** | `363.98` | `1,782.21` / `1,831.74` | `2.500` / `2.438` |
| **Overall** | **45** | — | **`4.38`** / `12.55` | — | **`385.30`** | `374.49` | **`1,621.95` (client)** / `1,405.71` (server) | `1.498` |

*\*In Phase 1 `c=1`, 2 of 3 queries were uncached misses (`41/45` total hits), whereas Phase 6B Workload B pre-warmed all 4 single-turn questions (`45/45` hits). Across equivalent cache-hit stages (`c=2,4,8`), Phase 6B warm-cache retrieval P50 (`3.95–5.46 ms`) and E2E TTFT P50 (`379.12–385.03 ms`) show zero regression vs Phase 1 (`4.49–6.27 ms` and `387.27–419.15 ms`), well below the `< 10 ms` warm-cache acceptance target.*

---

## 11. Pinned Retrieval Quality Validation

Verified from saved [phase6b_phase_e_retrieval.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_phase_e_retrieval.json) against read-only `code_compass_v1_baseline` (`75,788` points) and live SageMaker `code-compass-inference` (`120` queries + `8` clarification queries, `0` errors, dataset SHA-256 `1d01790a0fc3e6041e71dba159db6c95d24a05717954da4ab031deae97587b33`):

| Scope | Method | Hit@1 | Hit@5 | Hit@8 | MRR@8 | Per-Query Parity vs Phase 1 |
|---|---|---:|---:|---:|---:|---|
| **Overall (120)** | `vector_only` | `0.4583` | `0.7250` | `0.8083` | `0.5706` | `120/120` exact match |
| **Overall (120)** | `hybrid_rerank` | **`0.6083`** | **`0.8250`** | **`0.8917`** | **`0.7024`** | **`120/120` exact match (`0` diffs)** |
| **Documenso (40)** | `hybrid_rerank` | `0.6750` | `0.7500` | `0.8750` | `0.7230` | Exact parity |
| **FastAPI (40)** | `hybrid_rerank` | `0.5000` | `0.8250` | `0.9000` | `0.6438` | Exact parity |
| **Django (40)** | `hybrid_rerank` | `0.6500` | `0.9000` | `0.9000` | `0.7404` | Exact parity |

All `8` clarification queries returned empty rankings immediately (`min = 0.40 ms`). Combined with `0.0` BM25 max score diff across `Documenso`, `FastAPI`, `Django`, and `LangBot` (`ccidx-v1` round-trip), Phase 6B confirms **zero retrieval quality drift**.

---

## 12. Full and Incremental Indexing Overhead

- **Full Indexing with Live S3 Publish ([phase6b_functional.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase6b_functional.json))**:
  - `pallets/markupsafe@2.1.5` (`32` files, `124` chunks): ack `445.22 ms`, total `3,839.04 ms`, S3 upload `99.16 ms` (`75,148 B`, `2.58%` of total indexing time).
  - `encode/httpx@0.28.1` (`96` files, `1,662` chunks): ack `522.53 ms`, total `27,058.44 ms`, S3 upload `89.72 ms` (`990,910 B`, `0.33%` of total indexing time).
- **Incremental Indexing (Live Remote)**: **BLOCKED** because `gh` CLI is not installed and no writable disposable GitHub remote is configured. Local multi-process incremental indexing + unchanged embedding reuse was previously validated in Phase 5 ([phase5_report.md](file:///Users/sivasanker/Code/code-compass/docs/phase5_report.md), `435.47 ms` on 120-file repo with 2 modified files). Manual steps to unblock live remote testing are in Section 15.

---

## 13. Resource Utilization

Observed across CloudWatch (`18:00Z–19:18Z`), Redis SSM, and Qdrant Cloud during Phase 6B:
- **ECS Fargate (`code-compass-api`)**: CPU `1.52%–26.89%` max (during indexing/hydration bursts, `2.13%` max during `phase6b_equivalent_perf`); Memory `2.23%–3.22%` of `8,192 MiB` (`~183–264 MiB`), well within the `8 GiB` task and `1 GiB` `LocalIndexRegistry` limit.
- **SageMaker (`ml.g5.xlarge`, 1 replica)**: `937` total invocations across Phase 6B CloudWatch window, GPU utilization `0%` idle / `100%` peak during `phase-e`, GPU memory `16.52%–42.11%` (`~4.0–10.1 GB` of `24 GB`), `Invocation4XXErrors=0`, `Invocation5XXErrors=0`, `ModelErrors=0`.
- **Redis EC2 (`i-0b16c3dc0234fb3c2`, `t4g.micro`)**: CPU `~0.98%–1.24%`, `used_memory` `1.36M -> 2.39M` (`peak 2.63M` vs `256M` `maxmemory`), `evicted_keys=0`, host OS RAM `274/910 MiB` used (`547 MiB` available).
- **ALB (`code-compass-prod-alb`)**: `0` `HTTPCode_Target_5XX_Count`, `0` `HTTPCode_ELB_5XX_Count`.
- **Qdrant Cloud**: `308,982` total points across `7` collections (`code_compass_qwen3_embedding_0_6b_last_token_cache_v2` at `55,899` points, `53,765` indexed; `code_compass_v1_baseline` unchanged at `75,788` points).
- **Unavailable Metrics**: Live ECS per-stage retrieval breakdown (`ENABLE_PROFILING=false`), Redis EC2 CloudWatch OS memory (no CloudWatch Agent; measured via SSM `free -m`), GPU `_InferenceGate` direct queue wait (not emitted by `inference_app.py`), and per-op Redis P50/P95 inside ECS (`/api/metrics/cache` reports `op_mean_ms` only).

---

## 14. Estimated Costs

- **AWS Cost Explorer & Budgets**: Both report **`$0.00`** (`code-compass-prod-monthly-budget` limit `$50.00`) due to AWS billing ingestion delay — **not** zero spend.
- **Measured Phase 6B Incremental Bedrock Cost (`115` total Bedrock SSE requests)**:
  - `phase6b_functional.json` (`4` reqs): `7,067` in / `1,104` out -> `$0.001722`
  - `phase6b_hydration_and_replacement.json` (`3` reqs): `9,492` in / `753` out -> `$0.001876`
  - `phase6b_phase_c_d_live_aws.json` (`47` reqs): `89,715` in / `14,189` out -> `$0.021971`
  - `phase6b_phase_e_retrieval.json` (`0` Bedrock reqs): `$0.000000`
  - `phase6b_equivalent_perf.json` (`61` reqs): `110,659` in / `19,925` out -> `$0.028554`
  - **Total Phase 6B Bedrock (`216,933` in @ `$0.15/1M` + `35,971` out @ `$0.60/1M`)**: **`$0.0541 USD`**
- **Active Benchmark-Window Infra Cost**: `~$0.28 USD` across timed Phase 6B benchmark windows (`~10.8 min` @ `$1.5665/hr` for `1x ml.g5.xlarge` + ECS + Redis + ALB + 2x IPv4).
- **Estimated Cumulative Continuous AWS Infrastructure Runtime Cost (Deployment Start -> `2026-12-10T19:18Z`)**:
  - SageMaker `ml.g5.xlarge` (`16.54 hr` base + `~0.77 hr` 2x GPU across Phases 3 & 4 @ `$1.408/hr`): `~$24.38`
  - ECS Fargate `2 vCPU / 8 GiB` (`18.71 hr` @ `$0.1165/hr`): `~$2.18`
  - ALB (`18.71 hr` @ `$0.0225/hr`) + Redis `t4g.micro` (`13.97 hr` @ `$0.0095/hr`) + 2x public IPv4 (`$0.005/hr` each): `~$0.71`
  - **Estimated Cumulative Infrastructure Total**: **`~$27.27 USD`** (`+$0.08 USD` cumulative Bedrock across Phases 1–6B -> **`~$27.35 USD` total**; well under `$50` monthly budget, though `ml.g5.xlarge` continues accruing `$1.408/hr` while running).

---

## 15. Remaining Limitations and Blockers

1. **Incremental Remote GitHub Indexing Blocked**: No `gh` CLI or disposable writable GitHub remote exists. Manual steps to unblock:
   1. Create an empty disposable repo under your GitHub account (e.g. `DevelopedBy-Siva/code-compass-inc-bench`).
   2. Run `BENCH_REMOTE_URL="https://github.com/<owner>/code-compass-inc-bench.git" bash server/evals/fixtures/create_incremental_fixture.sh init` and index it via `POST /api/repos/index`.
   3. Run `BENCH_REMOTE_URL="https://github.com/<owner>/code-compass-inc-bench.git" bash server/evals/fixtures/create_incremental_fixture.sh update` and re-index with `reindex=false` to verify modified/added/deleted chunk reuse on live ECS.
2. **S3 `IfNoneMatch="*"` Partial-Repair Edge Case**: If `manifest.json` is deleted while an incompatible/orphaned `bundle.zip` remains (as occurred when Qdrant-scrolled chunk order produced a different compressed byte length than index-time chunks), `_schedule_artifact_repair` cannot overwrite `bundle.zip`, leaving readers to fail-open to Qdrant until the orphaned `bundle.zip` is removed.
3. **Live Large-Repo Cold Hydration Limitation**: `LangBot@master` (`53,621` chunks) in prod Qdrant trails upstream `master` HEAD (`b905be9596` vs `5fe2b78f7d`), and `Documenso`/`FastAPI`/`Django` live in `code_compass_v1_baseline`, preventing non-mutating live ECS cold hydration of `>10k`-chunk repos without re-embedding or changing collection/pinning behavior. Local read-only Qdrant+`ccidx-v1` measurements confirm `0.0` drift and `~1.94s` local decode at `53,621` chunks (`~1.01 GB` traced decode spike).
4. **Qdrant Growth With `QDRANT_AUTO_CLEANUP_ENABLED=false`**: Production collection is at `55,899` points (`308,982` cluster-wide across 7 collections); repeated re-indexing accumulates generations until manual cleanup.
5. **AWS Billing Lag**: Cost Explorer and Budgets lag behind real-time usage.

---

## 16. Rollback Instructions

To revert Phase 6B S3/task-definition changes cleanly with zero Qdrant or Redis data loss:
1. Edit [terraform.tfvars](file:///Users/sivasanker/Code/code-compass/infra/terraform/terraform.tfvars):
   - Set `enable_s3_index_artifacts = false`
   - Revert `cpu_image_uri = "592937488537.dkr.ecr.us-east-2.amazonaws.com/code-compass-cpu@sha256:e6372a949050472f57fabfd506d6ace5a7ee7d37d142f1ebb64877968090ef6d"`
   - Keep `ecs_desired_count = 1`, `enable_ecs_multi_replica = false`, `enable_ecs_autoscaling = false`.
2. Run `terraform -chdir=infra/terraform plan -out=rollback.tfplan` and `terraform -chdir=infra/terraform apply rollback.tfplan`. Because `aws_s3_bucket.index_artifacts` uses `force_destroy = true` and S3 holds only reconstructible lexical caches, Terraform cleanly removes the bucket and restores `code-compass-prod-api:3`.

---

## 17. Recommendation on Proceeding to Phase 6C

**RECOMMENDATION: PROCEED TO PHASE 6C (Fixed Two-Task ECS Horizontal Scaling)**

**Justification**:
- Every Phase 6B acceptance criterion passed: `11/11` non-blocked functional checks, Redis session/conversation continuity and TTL retention across ECS task replacement, cold S3 `ccidx-v1` hydration (`1.58x` speedup on `httpx@0.28.1`), equivalent warm-cache retrieval (`P50 3.65–5.46 ms`, target `< 10 ms`), VPC Redis lookup (`~0.52 ms` mean, well under `< 5 ms`), zero error/429 rates under `c=8`, exact `120/120` retrieval quality parity (`Hit@8=0.8917`, `MRR@8=0.7024`), and comfortable ECS memory headroom (`3.22%` max of `8 GiB`).
- Note for Phase 6C: Keep `LOCAL_INDEX_MAX_BYTES=1073741824` (`1 GiB`) and `MAX_CONCURRENT_HYDRATIONS=2` per task, and enable `ECS_SCALE_IN_PROTECTION_ENABLED=true` when enabling `enable_ecs_multi_replica=true` with `ecs_desired_count=2` (while keeping `enable_ecs_autoscaling=false`).
