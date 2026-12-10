# Code Compass — Phase 6C ECS Horizontal Scaling Report

- **Date**: 2026-12-10 (America/Phoenix)
- **AWS region**: `us-east-2`
- **Git commit at start**: `cc960e6947cf01bfb89c8340a9dea88977a503a3`
- **Final ECS service**: desired `1`, running `1`, pending `0`; task definition `code-compass-prod-api:6`
- **Result**: Two-task performance and recovery checks completed. The small concurrent indexing check exposed duplicate embedding across replicas; both generations are complete and were preserved. ECS capacity was restored to one task and the public health endpoint is healthy.

## 1. Scope and deployment history

When this work began, the live service had already been changed to two tasks and task definition `:5`; the two-task Terraform plan and state backup were already present in the workspace. I did not apply that initial deployment. I verified the live state, then ran the authorized performance, cross-replica, failure-recovery, and repository checks. The one-task Phase 6B figures below are the matched baseline; there was no new one-task live run immediately before the two-task deployment.

The tracked worktree was clean at the starting commit. The previously supplied Phase 6B report and three validation scripts were untracked and were preserved. Terraform state backup hashes and the starting Git state are in the resource snapshot.

Live configuration verified on `:5`:

| Setting | Verified value |
|---|---|
| CPU image | `code-compass-cpu@sha256:3f8b25867f0c73489957df6e4512a3c9fae4fbf5afee671e8ba910f220daf4f8` |
| GPU image | `code-compass-inference@sha256:6ced9cb79eea7ae31b8962e6abf388e7bfba4a30e9b7856ae1ed9935121dcdc5` |
| ECS desired/running | `2 / 2` |
| ECS autoscaling | Disabled; no ECS scalable target existed |
| ALB stickiness | Disabled (`stickiness.enabled=false`) |
| S3 artifacts | Enabled |
| Qdrant automatic cleanup | Disabled |
| SageMaker replicas | `1` before and after the performance run |

The saved initial plan only changed the ECS deployment percentages, task definition, and cluster-scoped task-protection IAM policy. A fresh full plan later showed an unrelated replacement of the Redis EC2 instance due to the current AMI data source. That plan was not applied. A targeted ECS plan was clean. Review of the protection code found 15-minute expiry and renewal during indexing, with release in `finally` and shutdown; however, ECS-agent errors are swallowed, so release cannot be guaranteed. To honor the request’s reliable-release condition, I set `enable_ecs_scale_in_protection=false` and applied a reviewed targeted plan that changed only the task definition/service and removed the protection IAM policy. No images or Redis, SageMaker, S3 bucket, or Qdrant cleanup settings changed.

The final task definition `:6` keeps the same immutable CPU image, S3 enabled, Qdrant cleanup disabled, scale-in protection disabled, and ECS autoscaling disabled. Since Terraform ignores service `desired_count`, the documented direct `aws ecs update-service --desired-count` procedure was used for fixed-capacity experiments and rollback. `terraform.tfvars` now records `ecs_desired_count=1`. A fresh targeted final ECS plan reported no changes. The full plan’s unrelated Redis AMI replacement remains unapplied.

## 2. Two-task verification and request distribution

Both `:5` tasks were `RUNNING` and container `HEALTHY`; their resolved CPU digests matched the expected immutable digest. The ALB had two healthy targets. Across the equivalent 61-request performance run, existing request IDs mapped to both task-specific CloudWatch streams: **27 requests on task `83214…` and 34 on `e9b78…`**. All 61 requests succeeded, with zero HTTP errors and zero 429s. The ALB 5xx metric returned no datapoints during the short measurement window.

## 3. Conversation continuity, idempotency, and reset

The focused four-turn conversation restored history after every turn (`2, 4, 6, 8` messages). Normal ALB routing placed all four turns on one task, so this run alone did not prove a task switch. A separate same-key idempotency check did: the original request ran on task `613ab…`, two duplicate retries ran on `420a…`, and Redis history still contained exactly one turn (two messages). Two concurrent same-session requests with distinct IDs also landed on different task streams and left 12 messages in history. New Chat reset cleared history to zero while the repository remained `indexed`.

The controlled failure test provided direct continuity evidence across tasks. Task `83214…` handled the first conversation turn. After that task fully stopped, a follow-up request was handled by replacement task `f15…`; it succeeded with citations and Redis history advanced from two to six messages. A request attempted while the old task was still draining also succeeded on that old task. No failed requests were observed. ECS restored two healthy targets **112 seconds after the StopTask event**. Replacement start, ALB registration, service steady-state, and task stop timestamps are in the raw recovery file. No in-flight SSE stream migration was tested.

## 4. Repository, S3, and Qdrant results

MarkupSafe reopened with `cache_hit=true`. On the final single registered task `420a…`, a unique uncached query increased the task-local S3 hit counter from `0` to `1`, downloaded `95,639` bytes, and changed the local index registry from one to two snapshots with one hydration miss. A reset repeat of the same question returned retrieval P50 `3.61 ms`; S3 hit/byte counters did not increase and the retrieval counter registered a hit. Because only one ECS target was registered for this probe, task attribution is unambiguous. The task-failure replacement also served a successful conversation follow-up and preserved repository status.

Four existing S3 bundle/manifest pairs were checksum-verified before the indexing probe. The small indexing check added two bundle/manifest pairs; all **six** pairs matched their manifest SHA-256 values. No objects were deleted. The pinned evaluation collection remained at `75,788` points.

Before the probe, Qdrant had seven collections and **308,982 total points**, including **55,899** in the production collection. After the probe, the cluster had **309,230 total points** and the production collection had **56,147**. No collection or generation was deleted and automatic cleanup remained off.

### Concurrent same-repository indexing finding

Two simultaneous indexing requests for the pinned small repository `pallets/markupsafe@2.1.4` (124 chunks) were handled by separate tasks. They returned **two distinct job IDs**. Both jobs completed and each embedded all 124 chunks. Task-specific `s3_artifact_publish` logs identified one generation from each task. Qdrant contains two separate generations for the same source revision, each with exactly 124 points and `cache_ready=true`; both corresponding S3 artifacts pass checksum validation. There are no incomplete snapshots, but the duplicate 124-chunk embedding and second generation are real extra work.

I preserved both completed generations as required. This reveals that concurrent same-repository job creation is not deduplicated under this race, despite the shared lease and job state mechanisms. Do not treat same-repository concurrent indexing as efficient or deduplicated until this coordination race is fixed and retested. No third-party repository was changed.

## 5. Performance comparison

Both runs used the Phase 6B equivalent methodology, with fresh or reset sessions for independent single-turn cases. Each cached concurrency stage had 3, 6, 12, and 24 requests respectively; the small sample counts limit precision. SageMaker stayed at one `ml.g5.xlarge` replica in both runs.

| Concurrency | Requests | Throughput req/s, 1 task → 2 tasks | Warm retrieval P50 ms, 1 → 2 | Warm retrieval P95 ms, 1 → 2 | E2E TTFT P50 ms, 1 → 2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0.524 → 0.621 | 3.65 → 7.07 | 3.75 → 7.60 | 387.14 → 387.63 |
| 2 | 6 | 1.107 → 1.092 | 4.24 → 3.92 | 4.44 → 8.56 | 379.12 → 372.41 |
| 4 | 12 | 1.617 → 1.785 | 3.95 → 6.01 | 10.00 → 7.26 | 385.03 → 370.63 |
| 8 | 24 | 2.438 → 3.538 | 5.46 → 6.69 | 20.38 → 10.27 | 381.88 → 377.93 |

At concurrency 8, measured throughput rose about **45%** and end-to-end P50 response latency fell from `1,832 ms` to `1,524 ms`; this is useful but far from linear scaling. Warm retrieval P50 stayed below the 10 ms target at each stage, though it increased by 1–2 ms at concurrency 4 and 8. E2E TTFT remained effectively unchanged. The uncached eight-request workload measured retrieval P50/P95 of `753/1,596 ms` and E2E TTFT P50 `1,189 ms`, compared with Phase 6B’s `743/1,430 ms` and `1,150 ms`.

The warm run’s aggregate metric deltas showed retrieval cache hits and misses, but `/api/metrics/cache` is load-balanced and does not identify the responding task, so those deltas are not a service-wide per-task hit rate. Warm cached retrieval avoided new SageMaker invocations; the full workload reported 30 endpoint invocations and the endpoint remained at one GPU replica.

## 6. Resource use and bottlenecks

- **ECS**: CloudWatch average CPU was about `0.5%`, peak `1.46%`; memory held at `2.23%` of 8 GiB. No uncontrolled memory growth or local-index eviction was observed in sampled counters.
- **Redis**: Redis 7.4.8, `256 MiB`, `allkeys-lru`, persistence disabled. Memory rose `1.64 MiB` to `2.10 MiB`, peak `2.63 MiB`; evictions stayed at zero. Host available memory was `549–551 MiB`; EC2 CPU averaged about `1.0%`. Redis process CPU over the benchmark interval was estimated at `0.68%`.
- **Redis latency**: Session lookup’s application-measured operation mean was `1.014 ms` across four recorded operations; per-operation P95 is unavailable with profiling disabled. The session API path had HTTP wall-time P95 `158.96 ms`, which includes CloudFront/network time and is not a Redis-only percentile. Reset API wall-time P95 was `147.14 ms`; application conversation-operation mean was `0.46 ms`.
- **SageMaker**: One replica before and after. GPU utilization CloudWatch reported 0% during the short window despite 30 endpoint invocations, while GPU memory remained about 42%; treat utilization as incomplete. Model latency averaged about `223–267 ms` in the reported minutes.
- **Qdrant**: Point counts and generation readiness were checked. Per-query Qdrant latency and cluster CPU/storage headroom telemetry were not available through the existing connection, so no Qdrant utilization claim is made.
- **S3**: No writes during the retrieval-only benchmark. Two artifact pairs were written by the explicitly requested concurrent indexing probe; all six current bundles passed checksum verification.

Low ECS CPU alongside external inference and generation waits means CPU utilization alone will miss meaningful request concurrency. For Phase 6D, first emit active requests per task and active indexing jobs through existing CloudWatch metrics, then calibrate scale-out thresholds against matched workloads. `ALBRequestCountPerTarget` is a useful interim request-rate signal but does not capture long-lived stream occupancy or indexing pressure. Keep CPU as a guardrail, not the sole trigger; do not choose a 60% target without measurements.

## 7. Cost estimate

The 61-request performance run used `110,709` Bedrock input and `20,122` output tokens; estimated Bedrock cost was **$0.0287**. The seven separately recorded conversation/idempotency/concurrency calls add about **$0.0033**. Eight additional recovery, warm-query, and cross-task idempotency calls lacked saved token counts; using the observed run average estimates another **$0.0038**, for roughly **$0.036** in Bedrock cost. The extra Fargate task was live for about 1.8 hours, estimated at **$0.22** including its public IPv4 charge. Total Phase 6C incremental cost is therefore approximately **$0.26**, plus small S3 request/storage charges; the estimate excludes shared infrastructure costs that were already running.

Cost Explorer returned zero daily amounts marked `Estimated=true` through Dec 9. Billing ingestion is delayed; these results are not evidence of zero spending.

## 8. Final state, limitations, and next phase

- Final service: desired `1`, running `1`, pending `0`, task definition `:6`; its task and single ALB target are healthy. CloudFront `/api/health` returns `{"status":"ok"}`.
- ECS autoscaling remains off; SageMaker remained at one replica. The CPU and GPU immutable image digests are unchanged.
- Scale-in protection is off because release reliability could not be guaranteed. Neither idle task was protected before either fixed-capacity scale-in.
- `terraform.tfvars` records one desired task. Because the service ignores Terraform `desired_count`, actual fixed capacity is controlled through the documented `update-service` procedure.
- Existing raw Phase 6B files were preserved. This phase did not repeat the 120-question retrieval evaluation.
- Per-task identity is available for query and S3 publication logs, but the existing protected metrics route does not expose task identity when multiple targets are registered, and some job-status requests lack matching log events. The cold-S3 test was therefore run with a single registered target. Every individual job-status target during the multi-task run cannot be proven from current telemetry.
- Reset, repository-status, and job-poll calls succeeded, but their individual target tasks could not be mapped from existing logs. The report does not treat those responses alone as proof that each action crossed replicas.
- Host process-table access was denied (`ps`/`pgrep` unavailable in this sandbox). All benchmark command sessions launched in this turn completed; a full host-wide process inventory could not be verified.
- Performance samples are small and short; no 12/16-concurrency stage was run. Qdrant service capacity telemetry and direct Redis per-operation P95 are unavailable.

**Rollback / fixed-capacity procedure:** set `ecs_desired_count=1`; because Terraform ignores `desired_count`, call `aws ecs update-service --cluster code-compass-cluster --service code-compass-api --desired-count 1`, wait for service stability, and verify one healthy task and ALB target. The production service is already in that state. To undo the protection-off change, do not re-enable it until release reliability is fixed; no image rollback is needed.

**Phase 6D recommendation:** keep one task in normal service. Before three-task benchmarking, fix and regression-test the concurrent same-repository job-creation race; it produced two full embeddings and two ready generations for one source revision. Preserve the existing completed generations. Add per-task active-request/indexing metrics before choosing autoscaling thresholds.

## Raw results

- [Equivalent performance JSON](../server/evals/results/phase6c_equivalent_perf.json)
- [Task request-to-log mapping](../server/evals/results/phase6c_task_request_mapping.json)
- [Cross-replica conversation validation](../server/evals/results/phase6c_cross_replica_validation.json)
- [Cross-replica idempotency validation](../server/evals/results/phase6c_cross_replica_idempotency.json)
- [Task failure and recovery](../server/evals/results/phase6c_task_failure_recovery.json)
- [Replacement warm-query probe](../server/evals/results/phase6c_replacement_hydration_and_warm_query.json)
- [Single-task cold/warm S3 hydration](../server/evals/results/phase6c_replacement_s3_hydration.json)
- [Per-task cache samples](../server/evals/results/phase6c_task_local_cache_probe.json)
- [Concurrent indexing and generation audit](../server/evals/results/phase6c_concurrent_indexing.json)
- [Resource, Qdrant, S3, Terraform-state, and billing snapshot](../server/evals/results/phase6c_resource_snapshot.json)
