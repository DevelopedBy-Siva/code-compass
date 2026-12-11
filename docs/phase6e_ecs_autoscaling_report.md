# Code Compass — Phase 6E ECS Autoscaling Validation

- **Date:** 2026-12-10 (America/Phoenix; UTC evidence spans 2026-12-11)
- **Region:** `us-east-2`
- **Conclusion:** **FAIL for dynamic autoscaling validation.** Low demand stayed healthy at one task. The increased-demand stage stopped at the configured error guard after five streamed `throttled` errors. ECS never scaled out, so higher-demand and reduced-demand stages did not run and policy-driven scale-in was not tested.
- **Final state:** ECS autoscaling disabled through Terraform; one healthy task remains. No manual desired-count change was made.

## 1. Starting state and policy

The service ran task definition `code-compass-prod-api:8` on immutable CPU image digest `sha256:bf22f0396dfba28de87750d13cd1c6f408fc4fa34c738262911847a1b5e132d1`, built from commit `98f10651732784725114a2ab1ea1ad6a0fc59416`. It started at one desired/running task, with one healthy ALB target. ECS autoscaling was absent before the change. Scale-in protection was disabled. SageMaker remained `InService` at one replica; Redis remained the existing `t4g.micro` instance and pinned AMI; S3 artifacts were enabled; Qdrant automatic cleanup was disabled. The initial snapshot showed no active indexing job.

Terraform was changed to the requested target tracking configuration: minimum one, maximum three, predefined `ALBRequestCountPerTarget`, target 100 requests per target per minute, 120-second scale-out cooldown, 300-second scale-in cooldown, and scale-in enabled. The resource label was derived from the existing ALB and target group. `terraform fmt -check`, `terraform validate`, and a full plan passed. The reviewed enable plan contained exactly two additions and no changes or destroys; it was applied. No ECS service or task-definition replacement was planned.

The Terraform state backup is `/private/tmp/code-compass-phase6e-preautoscaling.tfstate` (SHA-256 `f27c2386b5f094beabc34e8130177e7d5a4697dbf6b7d44d0d6fbf7918c4e696`). The policy and scalable target were present during the experiment. Their tested configuration remains in Terraform source, behind `enable_ecs_autoscaling = false` in `terraform.tfvars`.

## 2. Pinned repository and session setup

The annotated MarkupSafe `2.1.4` tag and exact commit URL had previously been verified to resolve to commit `b7cd6523579ea5a08d89799f2a64ec2c2bc45eca`. The live preflight used that exact commit URL. The first harness run stopped before paid traffic because it required the exact generation ID seen in Phase 6D; the service instead returned another existing generation for the same revision. That response had `cache_hit=true`, status `indexed`, and no job. The final read-only Qdrant audit confirmed the returned generation was ready. This mismatch and stop are preserved separately. The final audit found all five prior ready generations intact: 620 points for this revision and 56,663 points in the collection. No generation was created or deleted.

The next harness attempt used a session ID that had not been initialized; its first stream returned `session_expired`, before any generation workload. That raw result is preserved separately. The measured run then followed the repository benchmark's existing session initialization and reset flow. Session reset requests were included in actual ALB metric measurement; the offered rates below refer to streamed queries.

## 3. Workload and stop condition

The measured experiment ran from **04:21:20 to 04:26:34 UTC** (314.52 seconds), with four successful warmups and an eight-worker, 16-outstanding-request bound. It stopped automatically after five errors in the increased-demand stage. The request guard counted 347 generation attempts against the 3,500 cap. No workload was resumed after the stop.

| Stage | Offered streamed queries/min | Planned | Completed | Success / errors | Achieved successful queries/min | Result |
|---|---:|---:|---:|---:|---:|---|
| Warmup | — | 4 | 4 | 4 / 0 | — | All completed |
| Low demand | 35 | 70 | 70 | 70 / 0 | 34.74 | One healthy task throughout |
| Increased demand | 165 | 660 | 273 | 268 / 5 | 136.35 | Stopped by error guard |
| Higher demand | 275 | 1,100 | 0 | — | — | Not run |
| Reduced demand | 25 | 300 | 0 | — | — | Not run |

All five measured errors were SSE `throttled` errors returned inside HTTP 200 responses. They had no completed token counts and were marked incomplete. No HTTP 429, client cancellation, or ALB target 5xx was recorded. The 268 successful increased-stage streams had latency P50/P95 of 1,723/2,962 ms; end-to-end TTFT P50/P95 of 348/702 ms; retrieval P50/P95 of 6.09/8.66 ms. One slow successful stream reached 20.36 seconds. These results show that the workload hit a serving throttle before the planned stage could finish; they do not establish that an ECS capacity transition would have relieved it.

## 4. Metric, alarms, and capacity transitions

CloudWatch `AWS/ApplicationELB/RequestCountPerTarget` was read at one-minute resolution using the ALB and target-group dimensions. There was one target throughout, so the per-target `Sum` is the request count for that minute. These counts include both streamed-query and session-reset requests.

| UTC minute | RequestCountPerTarget Sum | Average | Interpretation |
|---|---:|---:|---|
| 04:23 | 69 | 0.972 | Low-stage minute below target 100 |
| 04:24 | 174 | 1.000 | Increased demand crossed target |
| 04:25 | 330 | 1.000 | Increased demand remained above target |
| 04:26 | 92 | 0.989 | Partial minute after the stop; below target |
| 04:27 | 0 | 0.000 | No experiment traffic |

The target tracking high alarm remained `OK`; its evaluation period was three 60-second datapoints with threshold 100. Only two full above-target datapoints were observed before throttling stopped the run; the following partial minute was 92. There was no high-alarm transition and no Application Auto Scaling activity. The low alarm had a 15-period evaluation and transitioned from `ALARM` to `OK` at 04:27:46 after observing the 174 datapoint; that transition did not produce a scale-out or scale-in action. ECS desired/running/pending stayed `1/1/0`, and the same task and single ALB target stayed healthy. Thus, policy-driven scale-out **did not pass**.

Scale-in was **not tested**: there was no scale-out to reverse and the reduced-demand stage never ran. The final one-task state is the untouched baseline capacity, not evidence of automatic scale-in. No request was interrupted by task termination because no task transition occurred.

ECS service CPU averaged at most 4.47% in the one-minute samples, with a sampled maximum of 5.12%; memory stayed about 2.44–2.47%. ALB target response-time P95 was at most 8.85 ms in the recorded stage minutes. These metrics do not explain the streamed `throttled` events. SageMaker stayed `InService` with one current/desired replica.

## 5. Work, artifacts, and costs

The run used 347 paid-generation attempts: 342 successful streams and five incomplete throttled streams. Successful responses reported 627,803 input and 119,962 output tokens. At the [AWS listed Qwen3 Coder 30B A3B on-demand rates](https://aws.amazon.com/bedrock/pricing/) ($0.1545 per million input tokens and $0.618 per million output tokens), successful-stream generation cost estimates to **$0.171**. The five throttled attempts have no token telemetry, so their possible partial generation charge is not included. The extra ECS task count was zero, so incremental Fargate task cost was zero. The temporary target-tracking resources have no usage-based charge noted here.

For a rough total experiment-window estimate, the existing baseline rates used in the Phase 6D report (SageMaker g5.xlarge, one 2-vCPU/8-GB ECS task, Redis t4g.micro, ALB, and two public IPv4 addresses) sum to about $1.5665/hour. AWS describes Fargate billing by requested CPU, memory, architecture, and runtime in its [Fargate pricing page](https://aws.amazon.com/fargate/pricing/); the [VPC pricing page](https://aws.amazon.com/vpc/pricing/) lists $0.005/hour for an in-use public IPv4 address. Over 314.52 seconds the baseline estimate is about **$0.137**. Adding successful-stream generation gives about **$0.308** total for the window, excluding CloudFront, CloudWatch, data transfer, S3, discounts, and any throttled partial tokens. AWS Cost Explorer currently reports $0.00 for 2026-12-11 with `Estimated=true` and no service entries, so it is delayed and not a finalized charge.

There was no indexing workload, index-embedding execution, new Qdrant generation, or S3 artifact publication. The protected task-local query-embedding cache reported eight hits and two misses at final sampling; that counter is not a total of generation-side embedding work. Runtime metrics show zero active indexing jobs, zero active or queued query/stream/index-submission work, scale-in protection disabled, and zero S3 artifact writes or errors. The Qdrant final audit confirms the original five generations and all 620 revision points remain.

## 6. Restore and final state

After the stop, `enable_ecs_autoscaling` was set to false. The reviewed full Terraform plan proposed only destruction of the temporary ECS target tracking policy and scalable target (two destroys; no additions, changes, or service desired-count operation). The plan was applied. `terraform fmt -check` and `terraform validate` passed, and the final full plan reports **No changes**.

Final live verification: ECS desired/running/pending `1/1/0`; task `38c7e5439e7b481f96f8bf8b5cfa65fb` is healthy on task definition `:8` and the expected immutable digest; one healthy ALB target; no ECS scalable target; CloudFront distribution `E1JRJKEFUWO6KE` is `Deployed` and `/api/health` returns HTTP 200; protected runtime metrics are idle; SageMaker is `InService` at one replica; Redis remains running on its prior instance and AMI. No manual scaling operation occurred.

**Overall result: FAIL / incomplete validation.** The low-demand one-task check passed. The configured error guard correctly stopped the experiment on five throttled streams before policy-driven scale-out. Higher demand and automatic scale-in were not tested. This short run does not validate target 100 as a production threshold, does not justify enabling the policy, and does not establish behavior for indexing or lossless scale-in.

## Raw evidence

- [Starting AWS state and dependency snapshot](../server/evals/results/phase6e_preflight.json)
- [Applied-policy Terraform plan stdout](../server/evals/results/phase6e_enable_plan_stdout.txt), [saved reviewed plan](../server/evals/results/phase6e_enable_plan.txt)
- [Measured experiment summary and embedded request records](../server/evals/results/phase6e_autoscaling_experiment.json), [request JSONL](../server/evals/results/phase6e_autoscaling_queries.jsonl), [10-second live samples](../server/evals/results/phase6e_live_samples.jsonl)
- [Initial preflight generation mismatch and zero-work stop](../server/evals/results/phase6e_initial_preflight_generation_mismatch.json)
- [Session-initialization harness failure, preserved separately](../server/evals/results/phase6e_session_setup_failure.json), [raw event](../server/evals/results/phase6e_session_setup_failure.jsonl)
- [ALB metrics, alarm history, scaling activities, and ECS samples](../server/evals/results/phase6e_aws_scaling_evidence.json)
- [Final ECS, ALB, CloudFront, protected metrics, SageMaker, Redis, and digest state](../server/evals/results/phase6e_final_state.json)
- [Final ECS autoscaling policies and targets](../server/evals/results/phase6e_final_autoscaling_state.json)
- [Final Qdrant generation audit](../server/evals/results/phase6e_qdrant_final.json)
- [Before and after Cost Explorer snapshots](../server/evals/results/phase6e_cost_before.json), [after snapshot](../server/evals/results/phase6e_cost_after.json)
- [Token and infrastructure cost estimate](../server/evals/results/phase6e_cost_estimate.json)
- [Reviewed restore plan](../server/evals/results/phase6e_disable_plan.txt), [final no-change Terraform plan](../server/evals/results/phase6e_final_terraform_plan.txt)

The initial and final plans and state backup are preserved separately from application data. No previous generation, S3 artifact, or Qdrant data was deleted or modified. Redis was not resized, flushed, or replaced; the benchmark did use normal temporary session and cache entries.
