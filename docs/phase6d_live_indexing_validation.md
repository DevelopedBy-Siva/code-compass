# Code Compass — Final Live Indexing Correctness Validation

- **Date**: 2026-12-10 (America/Phoenix)
- **Region**: `us-east-2`
- **Conclusion**: **PASS** — the corrected image reused the annotated-tag snapshot, and the fixed two-task run converged both sessions on one completed generation. ECS was restored to one healthy task with autoscaling disabled.
- **Scope**: Focused live correctness validation only. No benchmark, retrieval-quality evaluation, cleanup, or implementation patch was performed.

## 1. Deployment

- **v4 commit**: `98f10651732784725114a2ab1ea1ad6a0fc59416` (`env bug fix`)
- **Immutable CPU image**: `592937488537.dkr.ecr.us-east-2.amazonaws.com/code-compass-cpu@sha256:bf22f0396dfba28de87750d13cd1c6f408fc4fa34c738262911847a1b5e132d1`
- **Task definition**: `code-compass-prod-api:8`
- **Terraform state backup**: `/private/tmp/code-compass-phase6d-live-predeploy.tfstate`, mode `0600`, SHA-256 `6934060a5e48b986bd743d2e28cd81c9b8218c62355ca7c47a4c4c116280661e`
- **Reviewed deployment plan**: one task-definition replacement (CPU image), one ECS service update, and retirement of the previous task definition. No Redis, SageMaker, S3, Qdrant, IAM, or networking resources changed. The task replacement used `minimumHealthyPercent=0`; the old one-task implementation stopped before the new one started.
- **Final full Terraform plan**: `No changes`.

Deployment and final-state checks confirmed S3 artifacts enabled, Qdrant automatic cleanup disabled, ECS scale-in protection disabled, ECS autoscaling target absent, and Redis AMI still pinned to `ami-03f70ffa1f60a3d93`. SageMaker remained `InService` at one instance; `code-compass-inference-target-tracking` remained on `SageMakerVariantInvocationsPerInstance` with target `120`.

## 2. Git revision normalization and snapshot reuse

The annotated tag URL `https://github.com/pallets/markupsafe/tree/2.1.4` and exact commit URL `https://github.com/pallets/markupsafe/tree/b7cd6523579ea5a08d89799f2a64ec2c2bc45eca` both returned source revision `b7cd6523579ea5a08d89799f2a64ec2c2bc45eca`.

Qdrant already held four complete 124-point generations for that revision before the requests. Reopening each URL in a separate session returned HTTP 200, `status=indexed`, `cache_hit=true`, no job, and the same generation `47b08704-b513-4312-8b82-58070004db35`. Both sessions then queried successfully and received five sources. Reopening the revision did not create another indexing job.

## 3. Two-task race

The service ran exactly two healthy tasks on `code-compass-prod-api:8`, both resolving the expected CPU digest. Before indexing, the production collection was green at `56,395 / 180,000` points, leaving `123,605` points to the configured cap. The target revision had `496` Qdrant points across four ready generations and eight S3 objects (four bundle/manifest pairs).

Two independent sessions submitted equivalent explicit reindex requests close together: the annotated `2.1.4` tag and its exact commit SHA. Both returned HTTP 200 and shared job `10165e97-37c5-4974-a9b0-114f168d5471`. The tag request returned the pinned commit SHA; the SHA request returned the same SHA.

**Task attribution:** the application log directly records owner request `a1e9c449` on task `6bd09f3a866549a484cb985176d29204` with `reservation_owner=True`. The two-target ALB was verified as `round_robin` with stickiness disabled. On the same client connection, the preflight metrics request reached task `925c5d378fda45339ac8e8b7dc53b4e7`, followed by the owner submission on `6bd09f3a866549a484cb985176d29204` and the immediately subsequent joiner submission (`c7e11b55`), which the round-robin sequence attributes to task `925c5d378fda45339ac8e8b7dc53b4e7`. The joiner request has no dedicated application log entry; its task attribution is based on the observed routing sequence and ALB configuration.

Both sessions polled the same job through queued/indexing to completed. Read-only polling did not cause any failure or job replacement. The owner task logged one reservation and one artifact publication; no second worker or publication appeared.

## 4. Worker execution, Qdrant, and S3

The completed job reports:

- `status=completed`, `phase=completed`
- `files_reused=32`, `files_parsed=0`
- `chunks_reused=124`, `chunks_embedded=0`, `total_chunks=124`
- `indexing_mode=incremental`
- Generation `dc89c2c1-1458-40e3-984a-a00e060dbdf8`

This was successful reuse, not a no-op or failed worker: task logs show the owner performed a 1.54-second indexing pass, produced 32 files and 124 chunks, logged `embedding=0.00s`, and published the generation to S3. All 124 chunks were reused from compatible prior data, so no embedding recomputation was needed.

Qdrant increased from `56,395` to `56,519` points. Exactly one new `cache_ready=true` generation was found for the stable repository key and exact source revision, with 124 points. All four prior generations remained present with 124 points apiece.

S3 increased from eight to ten objects for the revision: exactly one new `bundle.zip` and one matching `manifest.json` for the new generation. The manifest names the same generation, revision, and 124 chunks; its recorded SHA-256 matches the downloaded bundle. The eight prior objects remained intact.

## 5. Queries and final infrastructure state

Both race sessions successfully queried the completed revision. Each returned HTTP 200, five sources, `status=indexed`, and generation `dc89c2c1-1458-40e3-984a-a00e060dbdf8`.

After the race, ECS was restored to desired/running/pending `1/1/0` on task definition `:8`. The remaining task is healthy on the expected immutable digest. The ALB has exactly one healthy target. CloudFront distribution `E1JRJKEFUWO6KE` is `Deployed`; `/api/health` returns `{"status":"ok"}`. Protected runtime metrics report zero active index jobs and zero active or queued requests. ECS autoscaling is still disabled and scale-in protection remains disabled.

## 6. Incremental cost estimate

The extra Fargate task ran from `2026-12-10 19:06:27.632` to `19:18:28.399` America/Phoenix, about 721 seconds. For the 2-vCPU, 8-GB Linux/x86 task plus its public IPv4 address, the estimated incremental compute/network cost is approximately **$0.025**. The compute estimate applies AWS's published US East (N. Virginia) per-second Fargate example rates as a proxy for Ohio, plus the published `$0.005/hour` public IPv4 rate; small S3 requests, CloudFront traffic, and the focused query inference calls are additional and were not separately metered. [AWS Fargate pricing](https://aws.amazon.com/fargate/pricing/), [AWS VPC public IPv4 pricing](https://aws.amazon.com/vpc/pricing/).

## 7. Raw results

- [Live API, identity, job polling, Qdrant/S3 audit, and query responses](../server/evals/results/phase6d_live_validation.json)
- [Task-specific CloudWatch event window](../server/evals/results/phase6d_live_validation_logs.json)
- [Prior failed live race for comparison](../server/evals/results/phase6d_live_indexing_race.json)

No generations or artifacts were deleted. No Redis flush/resize, SageMaker image or policy change, GPU configuration change, autoscaling enablement, extra task, benchmark, or retrieval-quality evaluation was performed.
