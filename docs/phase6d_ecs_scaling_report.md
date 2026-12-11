# Code Compass — Final Fixed-Capacity ECS Scaling Validation

- **Date**: 2026-12-10 (America/Phoenix)
- **Region**: `us-east-2`
- **Status**: Corrective image deployed and one-task validation passed. The two-task cross-replica reservation returned one shared job ID, but the end-to-end indexing retest failed. Per the stop condition, no two-task performance run or three-task benchmark was started.
- **Final ECS service**: desired `1`, running `1`, pending `0`; task definition `code-compass-prod-api:7`; task and ALB target healthy.
- **Final CPU image**: `code-compass-cpu@sha256:235746648d90c724663842648ccb3b2a979862fbe14377f53e676a3400d9162f` (tagged with v4 commit `b7eb1d0012a1e6070c687b1e8ad127fbe6f360e2`).
- **Autoscaling**: ECS autoscaling remains disabled. SageMaker autoscaling policy and GPU image were preserved.

## 1. Corrective deployment

Local `v4` and remote `origin/v4` both resolved to `b7eb1d0012a1e6070c687b1e8ad127fbe6f360e2`. ECR contained the matching commit tag at immutable CPU digest `sha256:235746648d90c724663842648ccb3b2a979862fbe14377f53e676a3400d9162f`.

Before deployment, Terraform state was backed up to `/private/tmp/code-compass-phase6d-predeploy.tfstate` with mode `0600` (SHA-256 `6500e1611ac1d5332ff8469bac0eac99caae30d7bf9442c8c3bed5b0dd2556cd`). The full plan replaced the ECS task definition because its CPU image changed and updated the ECS service to use the new revision. No Redis, S3, Qdrant, SageMaker, IAM, or networking resources were in the plan. The reviewed plan was applied; it created task definition `:7` and updated the service. The final full plan reports no changes.

Verified final task settings:

- S3 index artifacts enabled.
- Qdrant automatic cleanup disabled.
- ECS scale-in protection disabled.
- ECS autoscaling target absent.
- Redis AMI remains pinned to `ami-03f70ffa1f60a3d93`.
- Inference image unchanged; SageMaker target tracking remains `SageMakerVariantInvocationsPerInstance` at target `120`, with one current replica.

CloudFront `/api/health` returned `{"status":"ok"}`. The protected `/api/metrics/cache` endpoint returned HTTP 200 and reported the task identity, zero active/queued counters, and disabled scale-in protection. The deployed task resolved the expected immutable ECR digest and the single ALB target was healthy.

## 2. One-task benchmark

The first benchmark attempt used `https://github.com/pallets/markupsafe/tree/2.1.4`. That URL resolves the annotated tag object `bc65ecff…`, while the clone checks out commit `b7cd6523…`. Ready-index lookup compares those identities, so the tag-path requests repeatedly queued jobs; all 61 requests in that attempt returned `invalid_request` before model generation. The failed raw file is preserved separately and is not treated as a performance result.

The app and architecture were frozen, so the valid comparison used the exact immutable commit URL `https://github.com/pallets/markupsafe/tree/b7cd6523579ea5a08d89799f2a64ec2c2bc45eca`. All 61 Phase 6B-equivalent requests succeeded with zero errors. The benchmark ran at one ECS task, and SageMaker stayed at one replica before and after.

| Concurrency | Requests | Successes | Throughput req/s | E2E latency P50 ms | Retrieval P50 / P95 ms | Streaming TTFT P50 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 3 | 0.686 | 1,247.83 | 3.96 / 4.44 | 410.71 |
| 2 | 6 | 6 | 1.238 | 1,247.76 | 3.87 / 4.18 | 388.11 |
| 4 | 12 | 12 | 1.961 | 1,523.18 | 4.36 / 16.02 | 384.50 |
| 8 | 24 | 24 | 3.057 | 1,852.58 | 6.08 / 27.60 | 372.61 |

The one-task data shows rising throughput through concurrency 8 and increasing full-request latency; sample counts per stage are small. Warm retrieval P50 remained low. The uncached eight-query set had retrieval P50/P95 of `729.75 / 1,438.75 ms` and E2E TTFT P50 of `1,133.02 ms`. The benchmark recorded 60 SageMaker invocations in its CloudWatch window, with one actual replica. GPU utilization reported 0% while GPU memory remained about 42%; treat short-window GPU utilization as incomplete.

## 3. Live two-task indexing race retest — failed gate

Before the race, the production Qdrant collection was green with `56,395` points against the configured `180,000`-point per-collection cap. The cluster had `309,478` points across seven green collections. Four completed MarkupSafe generations were present, each with 124 points.

At exactly two healthy ECS tasks and two healthy ALB targets, two independent sessions concurrently submitted an explicit reindex request for the same exact commit. Both HTTP submissions returned 200 and the same job ID, `5cf54f75-3357-4f98-bd81-7b8963b15437`. Task-specific logs prove the calls reached different tasks:

| Task identity | Reservation role | Job ID |
|---|---|---|
| `06a0dea5418d44e58e2c0f526711abf0` | Owner | `5cf54f75-3357-4f98-bd81-7b8963b15437` |
| `2e3fcb81c3eb4177bc0169449236e121` | Joiner | `5cf54f75-3357-4f98-bd81-7b8963b15437` |

The end-to-end validation failed: the joiner’s repository status became `failed` with `Previous indexing worker exited before completion`; the owner session remained `indexing`; the shared job later reported `completed` with `chunks_embedded=0`. No `s3_artifact_publish` event occurred. Qdrant stayed at `56,395` production points, and the four prior generations remained intact. Both sessions therefore did not observe one successful indexed repository, and the worker did not embed the 124 chunks.

The remaining race is in the pre-reservation window. `create_or_reset_repository` publishes a queued repository job record before `submit_indexing_job` installs the atomic reservation. A concurrent replica can inspect that queued record before it has a reservation, heartbeat, or worker lease, and mark it interrupted as a dead worker. The later atomic reservation still returns the same job ID to the joiner, but the joiner’s repository has already been marked failed. This is the exact failure observed here. Because the application implementation was frozen for this run, I made no code change.

This fails the live retest gate. I stopped before the two-task performance benchmark and before starting any three-task service. No new Qdrant generation or S3 artifact was created by the race attempt.

## 4. Capacity, resources, and cost

Only the corrected one-task performance workload has usable capacity data. ECS CPU averaged `0.59–1.12%` with a sampled peak of `1.68%`; memory averaged `2.42–2.43%` with a peak of `2.47%`. Redis was Redis 7.4.8 with 256 MiB `allkeys-lru`; memory was `2.34 MB` after the one-task run, peak `2.63 MB`, and evictions remained zero. One CloudWatch runtime sample during the benchmark saw six active streams and zero queued requests; the 30-second sampler otherwise recorded mostly idle moments, so it did not capture per-stage peaks reliably.

The equivalent benchmark’s estimated cost was **$0.0607** (including about `$0.0298` in estimated Bedrock cost). The failed tag-path run recorded zero Bedrock tokens and its script estimated `$0.0183` of infrastructure-window cost. The additional two-task window lasted about 253 seconds, or roughly `$0.01` of incremental Fargate/public IPv4 cost. These estimates exclude existing shared-service charges and are approximate.

## 5. Comparison and scaling recommendation

No valid corrected-image performance benchmark was run at two or three ECS tasks. The two-task run was limited to the failed indexing gate. The historical Phase 6C two-task numbers predate this corrective image and are not comparable to the valid one-task measurements above. There is not enough evidence to say whether three tasks add meaningful capacity or to choose a safe ECS autoscaling threshold.

Keep ECS autoscaling disabled. The simple ALB request-rate metric cannot represent stream occupancy or indexing pressure, while the new active-request counters were sampled too coarsely to calibrate a target during this short workload. The live race failure must be corrected and regression-tested before another multi-task performance comparison. After that gate passes, repeat matched one-, two-, and three-task measurements, then review any scaling policy separately. SageMaker autoscaling remains as configured; its actual replica count was one during the valid workload.

## 6. Final live state and limitations

ECS was restored to exactly one running healthy task on task definition `:7`. CloudFront health returned `ok`; the single ALB target was healthy; protected capacity metrics reported zero active and queued work. ECS autoscaling remains disabled. The post-restore Terraform plan reports no changes.

No full retrieval-quality evaluation was repeated. No Qdrant generation or S3 artifact was deleted. The tag-path index smoke and exact-commit one-task benchmark created complete snapshots and artifacts; the cross-replica race attempt created none. No GPU image, SageMaker policy, Redis size, Redis configuration, or application source code was changed in this phase.

## Raw results

- [Deployment and final-state snapshot](../server/evals/results/phase6d_deployment_validation.json)
- [Failed tag-path one-task attempt](../server/evals/results/phase6d_tasks1_equivalent_perf.json)
- [Valid exact-commit one-task benchmark](../server/evals/results/phase6d_tasks1_pinned_commit_equivalent_perf.json)
- [Live cross-replica indexing race](../server/evals/results/phase6d_live_indexing_race.json)
- [Phase 6C baseline and methodology](phase6c_ecs_horizontal_scaling_report.md)
