# Code Compass — Phase 6E ECS Autoscaling Mechanism Retest

- **Date:** 2026-12-10 (America/Phoenix; experiment and AWS evidence are UTC on 2026-12-11)
- **Region:** `us-east-2`
- **Conclusion:** **PASS for policy-driven scale-out and one scale-in transition under a mixed application workload.** ECS scaled from one to two, then three healthy targets under sustained above-target ALB traffic, and from three to two after sustained reduced traffic. A second scale-in from two to one was not observed within the fixed reduced-demand stage; final restoration to one was performed through the reviewed Terraform plan. This does not validate a production RAG capacity policy or sustained high-throughput generation.
- **Final state:** One healthy ECS task on task definition `code-compass-prod-api:8` and CPU image `sha256:bf22f0396dfba28de87750d13cd1c6f408fc4fa34c738262911847a1b5e132d1`, built from commit `98f10651732784725114a2ab1ea1ad6a0fc59416`; ECS autoscaling disabled; Terraform final plan has no changes.

## 1. Previous throttle source

The five failed requests from the prior experiment (`61d55528`, `728720ce`, `97f836b2`, `68a6a1a3`, `0077fc89`) are confirmed as **Bedrock throttles**. Each ECS application log entry records `ThrottlingException`, normalized code `throttled`, and `stream_started=false`; the application returned the error within an HTTP 200 SSE response. CloudWatch `AWS/Bedrock` recorded 40 `InvocationThrottles` for `qwen.qwen3-coder-30b-a3b-v1:0` in the 04:26 UTC minute. The applicable on-demand quota was 100 requests/minute and 100 million tokens/minute. SageMaker had zero invocation 4xx/5xx/model errors; its only invocation was 12 at 04:21 UTC, with zero invocations during the error minute. The configured application guards were 16 concurrent queries, 120 requests/minute per session, and 300 global queries/minute; the prior experiment had zero application 429s and zero ALB target 5xx. The upstream exception and Bedrock metric agree, so the source is confirmed rather than inferred from the client response alone.

The retest used a conservative paid stream profile and had no stream errors. It did not request quota changes or alter retry/model configuration.

## 2. Policy and workload

The existing target-tracking policy was enabled through a reviewed full Terraform plan and applied. Its configuration was retained as requested: `ALBRequestCountPerTarget`, target 100 requests per target per minute, minimum one, maximum three, scale-out cooldown 120 seconds, scale-in cooldown 300 seconds, and scale-in enabled. No AWS-managed alarm was changed manually. The plan contained exactly two additions and no changes or destroys. The CPU image, task definition, SageMaker policy, Redis, Qdrant, S3 artifact configuration, and scale-in protection setting were preserved.

Before the workload, the protected runtime endpoint reported zero active indexing jobs and zero active/queued query, streaming, and index-submission work. The workload used eight initialized independent sessions, the existing MarkupSafe snapshot, legitimate query streaming, repository-status/history reads, session resets, and snapshot lookups. All lookups returned HTTP 200 and reused an existing indexed revision; no new repository or indexing job was created.

The measured run lasted **1,982.98 seconds (33 minutes 03 seconds)**, within the 45-minute cap. It attempted **426 paid streams** (all succeeded), below the 1,200 cap. Actual endpoint results were:

| Endpoint/work item | Requests | HTTP 200 | Notes |
|---|---:|---:|---|
| Streaming queries | 426 | 426 | SSE success; no error events |
| Session resets | 426 | 426 | One before each stream |
| Repository status | 993 | 993 | Lightweight operation |
| Session history | 992 | 992 | Lightweight operation |
| Existing snapshot lookup during session setup | 8 | 8 | Cache/snapshot hit; no job |
| Existing snapshot preflight lookup | 1 | 1 | No job |
| **Total application requests** | **2,846** | **2,846** | Excludes health/monitor calls outside the workload harness |

| Stage | Duration | Streams | Lightweight reads | Measured ALB requests/minute, approximately | Stream results |
|---|---:|---:|---:|---:|---:|
| Low demand | 3 min | 36 | 105 | 59.52 | 36/36 success |
| Moderate demand | 4 min | 80 | 480 | 160.26 | 80/80 success |
| Higher demand | 5 min | 150 | 1,000 | 260.14 | 150/150 success |
| Reduced demand | 20 min | 160 | 400 | 36.08 | 160/160 success |

Each lightweight read, reset, and stream is counted as an application request. The measured ALB values below are the actual `RequestCountPerTarget` metric `Sum`, not the offered schedule. They include session initialization and resets. After target count increased, per-target counts fell even while the total offered stage remained higher.

## 3. ALB metrics and scaling transitions

The high alarm required three one-minute points above 100. It entered `ALARM` at **05:03:55 UTC** after datapoints of 149, 160, and 160. The target-tracking policy then increased desired count to two. Continued high per-target traffic and the configured cooldown produced a second automatic increase to three.

| UTC datapoint | `RequestCountPerTarget` Sum | Healthy ALB targets observed | Interpretation |
|---|---:|---:|---|
| 04:55 | 52 | 1 | Low stage, below target |
| 04:56 | 59 | 1 | Low stage, below target |
| 04:57 | 59 | 1 | Low stage, below target |
| 04:58 | 149 | 1 | Above target |
| 04:59 | 160 | 1 | Above target |
| 05:00 | 160 | 1 | Above target; high alarm’s three-point condition met |
| 05:01 | 160 | 1 then 2 starting | Above target; task addition in progress |
| 05:02 | 249 | 2 | Higher stage; scale-out continued |
| 05:03 | 261 | 2 | Above target |
| 05:04 | 229.5 | 2 then 3 starting | Above target |
| 05:05 | 131 | 3 coming healthy | Per-target load falling after scale-out |
| 05:06 | 129.5 | 3 | Per-target load still above target |
| 05:07 | 28.33 | 3 | High alarm cleared as per-target demand fell |
| 05:08–05:21 | about 12/min | 3 | Reduced stage; below low threshold 90 |
| 05:25 | 17.67 | 2 | Partial minute after policy scale-in |

Application Auto Scaling activities recorded:

| Transition | Activity started | Activity completed | Duration | Result |
|---|---|---|---:|---|
| 1 → 2 | 05:03:55 UTC | 05:05:00 UTC | 65 sec | Successful; two running tasks and targets became healthy |
| 2 → 3 | 05:06:55 UTC | 05:08:06 UTC | 71 sec | Successful; three running tasks and healthy targets observed by 05:08:22 |
| 3 → 2 | 05:24:48 UTC | 05:25:24 UTC | 36 sec | Successful; two running tasks and healthy targets observed during continued reduced traffic |

The low alarm entered `ALARM` at 05:24:48 UTC after 15 one-minute datapoints below 90 (about 12 requests per target per minute). The policy decreased capacity from three to two while the reduced-demand stage was still sending real traffic. The 300-second scale-in cooldown made another policy step to one fall beyond the fixed reduced-stage window. The experiment was not extended to force that second step. Thus, the tested automatic scale-in transition **passed from three to two**; automatic scale-in to the minimum **remains unverified**. Final capacity of one was restored with Terraform, not counted as a policy-driven transition.

## 4. Request distribution and application results

CloudWatch task logs were correlated against every stream response request ID. All **426/426** IDs matched, with no unmatched IDs. Requests reached all three tasks:

| Task ID | Matched streaming request IDs |
|---|---:|
| `38c7e5439e7b481f96f8bf8b5cfa65fb` | 288 |
| `b34a039327dd4d20a1c8527458b220d1` | 95 |
| `9ab0725859f64e02b14d27ec35bd5a34` | 43 |

The streams reported 781,581 input and 147,080 output tokens. Client total latency was P50/P95 **1,503/3,871 ms**; client first-delta latency was P50/P95 **480/681 ms**. Server end-to-end TTFT was P50/P95 **351/418 ms** and retrieval latency was P50/P95 **6.54/7.73 ms**. All stream records were successful and the error guard did not trip. These observations show the service continued to answer queries while targets were added and while the first scale-in completed. The workload intentionally limited paid traffic to 8–30 streams/minute per stage and does not demonstrate sustained high-throughput generation or production RAG capacity.

SageMaker stayed `InService` at **one current and desired replica** throughout recorded samples and final verification. No indexing or embedding job was run. The stream token totals are generation telemetry; they are not indexing-worker or embedding counts.

## 5. Cost estimate

The 426 successful streams consumed 781,581 input and 147,080 output tokens. Using the listed Qwen3 Coder 30B A3B rates of $0.1545 per million input tokens and $0.618 per million output tokens, estimated generation cost is **$0.212**. The [AWS Bedrock pricing page](https://aws.amazon.com/bedrock/pricing/) lists those rates; the [AWS Fargate pricing page](https://aws.amazon.com/fargate/pricing/) describes per-task resource and runtime billing. Sampled running time for the two additional tasks totaled about 2,348 task-seconds (39.1 task-minutes), estimated at **$0.076** using the existing Linux/x86 2-vCPU/8-GB rate basis. Applying the Phase 6D report’s approximate $1.5665/hour baseline to this 33-minute window gives **$0.863**. The combined rough estimate is **$1.151**, excluding CloudFront, data transfer, S3, CloudWatch, discounts, and final billing adjustments. It is an estimate, not a Cost Explorer final charge.

## 6. Restore and final state

The reviewed restore plan disabled the temporary ECS scaling policy and scalable target and updated ECS desired count from two to one. It proposed no other infrastructure actions. Apply completed successfully. The original Terraform `ignore_changes = [desired_count]` lifecycle setting was restored afterward; no lasting application or architecture change was made. `terraform fmt -check` and `terraform validate` passed, and the final full plan reports **No changes**.

Final live capture at 05:31:42 UTC showed:

- ECS desired/running/pending: **1/1/0**; task `38c7e5439e7b481f96f8bf8b5cfa65fb` healthy on task definition `:8` and the expected CPU digest.
- One healthy ALB target; CloudFront distribution `E1JRJKEFUWO6KE` `Deployed`; CloudFront `/api/health` HTTP 200.
- Protected metrics HTTP 200; zero active indexing jobs, zero active or queued application work, and scale-in protection disabled.
- No ECS scalable target or scaling policy. `enable_ecs_autoscaling=false`; SageMaker target tracking was unchanged.
- SageMaker `InService`, one current/desired replica; its autoscaling policy was unchanged.
- Redis remains running as `t4g.micro` on the pinned AMI `ami-03f70ffa1f60a3d93`. S3 artifacts remain enabled; final runtime metrics show zero S3 writes/errors during this no-indexing run. Qdrant automatic cleanup remains disabled. No Qdrant cleanup, generation deletion, or artifact deletion was performed.

## Evidence files

Raw run results are preserved separately from this report:

- [Previous throttle investigation](../server/evals/results/phase6e_throttle_investigation.json), [raw Bedrock/SageMaker metrics](../server/evals/results/phase6e_throttle_aws_metrics.json), [application log records](../server/evals/results/phase6e_throttle_application_logs.json)
- [Pre-enable live state](../server/evals/results/phase6e_retest_pre_enable.json), [reviewed policy enable plan](../server/evals/results/phase6e_retest_enable_plan.txt)
- [Experiment summary and ALB metric series](../server/evals/results/phase6e_retest_experiment.json), [stream records](../server/evals/results/phase6e_retest_streams.jsonl), [HTTP endpoint records](../server/evals/results/phase6e_retest_http_requests.jsonl), [10-second ECS/ALB/SageMaker samples plus alarm/activity snapshots](../server/evals/results/phase6e_retest_live_samples.jsonl)
- [Request distribution summary](../server/evals/results/phase6e_retest_task_request_distribution.json), [endpoint/latency/token/cost summary](../server/evals/results/phase6e_retest_request_summary.json)
- [Final live state](../server/evals/results/phase6e_retest_final_state.json), [final no-change Terraform plan](../server/evals/results/phase6e_retest_final_terraform_plan.txt)

**Overall result:** the ALB target-tracking mechanism completed two scale-outs and one policy-driven scale-in with healthy targets and successful application requests. Scale-in from two tasks to the configured minimum of one was not observed inside the experiment window; Terraform restored one task. This validates the tested AWS scaling transitions for this mixed workload only. It does not validate an autoscaling threshold for production retrieval traffic or sustained LLM throughput.
