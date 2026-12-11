# Code Compass — Final ECS Horizontal Scaling Benchmark

- **Date:** 2026-12-10 (America/Phoenix)
- **Region:** `us-east-2`
- **Conclusion:** **PASS for the focused fixed-capacity comparison.** All 1,128 streamed benchmark requests succeeded, the same pinned MarkupSafe revision and completed snapshot were reused, and the service was restored to one healthy task. Three tasks gave a measurable gain at concurrency 12/16; the result supports a cautious 1–3 task policy candidate, but the short run does not justify enabling autoscaling yet.
- **Application changes/deployment:** None. The benchmark used the already-deployed CPU image.

## 1. Deployment and source identity

At the start, local `v4`, `origin/v4`, and GitHub `refs/heads/v4` resolved to `98f10651732784725114a2ab1ea1ad6a0fc59416`. ECR tag `98f10651732784725114a2ab1ea1ad6a0fc59416` resolved to `sha256:bf22f0396dfba28de87750d13cd1c6f408fc4fa34c738262911847a1b5e132d1`. The service ran task definition `code-compass-prod-api:8`; every benchmark task resolved the same digest.

The preceding live revision check confirmed that the annotated MarkupSafe `2.1.4` tag and exact commit URL resolve to `b7cd6523579ea5a08d89799f2a64ec2c2bc45eca`, and both reopened the existing generation `47b08704-b513-4312-8b82-58070004db35` with no indexing job. The benchmark pinned the exact commit URL and used `reindex=false`. Its final Qdrant audit found the same five ready generations for that revision (620 points total), including generation `47b…`; production collection count remained 56,663 points. No generation was created or deleted.

The deployment kept ECS autoscaling absent, scale-in protection disabled, S3 index artifacts enabled, and Qdrant automatic cleanup disabled. SageMaker remained on its existing `ml.g5.xlarge` configuration and `code-compass-inference-target-tracking` policy (`SageMakerVariantInvocationsPerInstance`, target 120, scale-out 60 s, scale-in 300 s). Redis remained Redis 7.4.8 on `t4g.micro`, pinned AMI `ami-03f70ffa1f60a3d93`, 256 MiB `allkeys-lru`, with no persistence.

## 2. Method

I reused `server/evals/run_phase6b_equivalent_perf.py` without editing application or benchmark code. Each capacity ran the same sequence against `https://github.com/pallets/markupsafe/tree/b7cd6523579ea5a08d89799f2a64ec2c2bc45eca`:

- Eight unique single-turn queries with uncached retrieval and independent sessions.
- Four warmup questions, then warm cached retrieval and streaming generation at concurrency 1, 2, 4, and 8, with 16 repeated requests per client and reset sessions.
- Four turns in one representative multi-turn conversation.
- A separate cost-capped 12/16-client probe: four requests per client at each level, with the same cache warmup and multi-turn work.

The 8-client stages lasted 29–35 seconds. SageMaker replica count was polled every 10 seconds. Each runner also collected CloudWatch, Redis SSM snapshots, cache deltas, and token counts. Request IDs from runner JSON were matched to task-specific CloudWatch log streams; every standard and high-concurrency request mapped to exactly one task stream and had a matching query start and completion log.

The initial eight unique uncached queries reached every task: 4/4 requests split across the two tasks and 3/2/3 across the three tasks. Any first-touch local-index hydration is therefore included in that uncached phase, before the cached stages. For the final surviving task, protected metrics show one S3 artifact hit, 76,223 bytes downloaded, zero artifact writes/errors, one local-index cache miss, and one cached snapshot. The final generation audit confirms that hydration created no new Qdrant generation. Per-task hydration totals for tasks that were later stopped are not available, so no aggregate is inferred.

## 3. Warm cached workload results

All requests in each stage succeeded (0 errors). Latencies are milliseconds; throughput is requests/second. Retrieval values are server retrieval time, TTFT is end-to-end time to first streamed token, and generation is Bedrock generation time.

| ECS tasks | Clients | Requests | RPS | E2E P50 / P95 | Retrieval P50 / P95 | TTFT P50 / P95 | Generation P50 | Output tok/s P50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 16 | 0.542 | 1,461 / 4,396 | 3.16 / 5.70 | 376 / 420 | 1,318 | 256 |
| 1 | 2 | 32 | 1.167 | 1,531 / 1,832 | 3.07 / 6.36 | 363 / 402 | 1,357 | 257 |
| 1 | 4 | 64 | 2.248 | 1,521 / 2,007 | 3.14 / 6.70 | 356 / 382 | 1,369 | 246 |
| 1 | 8 | 128 | 3.677 | 1,851 / 2,666 | 4.92 / 7.49 | 350 / 385 | 1,441 | 238 |
| 2 | 1 | 16 | 0.614 | 1,373 / 1,827 | 6.40 / 7.16 | 337 / 377 | 1,197 | 265 |
| 2 | 2 | 32 | 1.123 | 1,524 / 1,869 | 6.25 / 7.34 | 336 / 384 | 1,242 | 264 |
| 2 | 4 | 64 | 2.170 | 1,510 / 2,241 | 5.98 / 7.17 | 337 / 380 | 1,344 | 252 |
| 2 | 8 | 128 | 3.693 | 1,688 / 2,233 | 5.41 / 8.50 | 324 / 382 | 1,523 | 229 |
| 3 | 1 | 16 | 0.634 | 1,419 / 1,870 | 6.25 / 7.54 | 318 / 381 | 1,279 | 267 |
| 3 | 2 | 32 | 1.178 | 1,445 / 1,933 | 6.39 / 7.44 | 330 / 378 | 1,270 | 257 |
| 3 | 4 | 64 | 2.203 | 1,567 / 1,962 | 6.38 / 8.48 | 327 / 353 | 1,421 | 247 |
| 3 | 8 | 128 | 4.026 | 1,707 / 2,106 | 6.03 / 9.56 | 329 / 377 | 1,514 | 232 |

The cache-hit path was active: at concurrency 8, retrieval P50/P95 stayed between 4.92/7.49 ms and 6.03/9.56 ms across 1–3 tasks, compared with roughly 705–731 ms P50 for the unique uncached retrievals. The one-task runner counters recorded 128 retrieval-cache hits and zero misses in the 8-client stage. For two and three tasks, `/api/metrics/cache` snapshots were themselves load-balanced across task-local counters; their deltas are retained in raw output but are not presented as service-wide hit counts.

| ECS tasks | Workload | Requests | Successes | Throughput | E2E P50 / P95 | Retrieval P50 / P95 | TTFT P50 / P95 | Generation P50 | Output tok/s P50 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Unique uncached single-turn | 8 | 8 | 0.359 RPS | 2,336 / 3,059 ms | 708 / 1,452 ms | 1,115 / 1,948 ms | 1,443 ms | 232 |
| 2 | Unique uncached single-turn | 8 | 8 | 0.387 RPS | 2,126 / 3,416 ms | 705 / 1,643 ms | 1,072 / 2,002 ms | 1,283 ms | 242 |
| 3 | Unique uncached single-turn | 8 | 8 | 0.390 RPS | 2,122 / 2,800 ms | 731 / 1,275 ms | 1,076 / 1,615 ms | 1,241 ms | 243 |
| 1 | Four-turn conversation | 4 | 4 | 0.391 RPS | 2,424 / 3,000 ms | 1,185 / 1,520 ms | 1,563 / 1,836 ms | 1,068 ms | 252 |
| 2 | Four-turn conversation | 4 | 4 | 0.420 RPS | 1,976 / 2,703 ms | 667 / 1,535 ms | 1,044 / 1,925 ms | 1,178 ms | 257 |
| 3 | Four-turn conversation | 4 | 4 | 0.433 RPS | 1,790 / 3,179 ms | 737 / 1,489 ms | 1,070 / 1,784 ms | 1,031 ms | 249 |

## 4. Higher-concurrency probe

Each 12/16-client stage had four requests per client. All 336 requests across the three configurations succeeded, with no rate-limit errors.

| ECS tasks | Clients | Requests | RPS | E2E P50 / P95 | Retrieval P50 / P95 | TTFT P50 / P95 | Generation P50 | Output tok/s P50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12 | 48 | 3.191 | 2,852 / 3,495 | 7.91 / 11.61 | 332 / 367 | 1,417 | 232 |
| 1 | 16 | 64 | 3.258 | 3,868 / 4,777 | 8.14 / 18.47 | 331 / 391 | 1,534 | 232 |
| 2 | 12 | 48 | 4.224 | 1,785 / 2,461 | 5.31 / 9.33 | 327 / 377 | 1,590 | 219 |
| 2 | 16 | 64 | 5.109 | 2,122 / 3,352 | 5.76 / 12.49 | 328 / 431 | 1,659 | 210 |
| 3 | 12 | 48 | 4.846 | 1,846 / 2,339 | 5.46 / 7.53 | 330 / 392 | 1,679 | 216 |
| 3 | 16 | 64 | 6.417 | 1,877 / 2,562 | 6.04 / 10.74 | 328 / 365 | 1,725 | 202 |

At concurrency 8, two tasks added only 0.4% throughput over one; three tasks added 9.5% over one and 9.0% over two. At concurrency 16, two tasks reached 1.57× one-task throughput (78% of linear scaling), and three reached 1.97× (66% of linear scaling). The observed two-to-three-task throughput was 84% of the 1.5× throughput projected by linear scaling from the two-task result. E2E P95 at concurrency 16 fell from 4.78 s (one task) to 3.35 s (two) and 2.56 s (three). Three tasks therefore provide useful headroom for sustained higher concurrency, while the smaller workload does not use two tasks efficiently.

## 5. Task routing, runtime capacity, and dependencies

Task-specific request distribution reached every registered task and was close to even in the high-concurrency stages:

| Stage | 1 task | 2 tasks | 3 tasks |
|---|---|---|---|
| Standard concurrency 8 (128 requests) | `6bd09f3a…`: 128 | `6bd09f3a…`: 67; `300a7113…`: 61 | `6bd09f3a…`: 47; `300a7113…`: 46; `38c7e543…`: 35 |
| Probe concurrency 16 (64 requests) | `38c7e543…`: 64 | `6bd09f3a…`: 33; `38c7e543…`: 31 | `6bd09f3a…`: 22; `38c7e543…`: 22; `300a7113…`: 20 |

The periodic `runtime_capacity_sample` events are sparse samples, not continuous peaks. During standard concurrency 8, sampled active streams peaked at 7 on the one-task service; samples on the two tasks peaked at 4 and 2; samples on the three tasks peaked at 1, 2, and 3. Sampled queued query/stream counts were zero. During the short concurrency-16 probe, one-task sampling captured 11 active streams, while samples on two and three tasks caught only 1 per sampled replica. These latter samples understate concurrency because each probe was shorter than the 30-second sampler interval. No active index jobs or index submission requests were observed.

The existing ECS service CloudWatch CPU averages stayed low (roughly 1–2% over the standard windows), with sampled maxima near 12% in the two- and three-task windows; memory averages were about 2.3–2.5%, with sampled maxima below 2.7%. These are service-level CloudWatch statistics, not per-task utilization. ALB target-response maxima in the standard windows were 0.59 s, 0.37 s, and 0.23 s for 1/2/3 tasks; ALB 5xx had no datapoints. Redis remained lightly used: memory was 1.92–3.14 MB of 256 MiB across snapshots, host available memory stayed around 541–550 MB, and evictions remained zero. Redis CPU was about 1% in the sparse CloudWatch samples. Redis per-operation P95 was unavailable.

SageMaker stayed `InService` at exactly one `ml.g5.xlarge` replica in all 10-second polls. Standard-run endpoint invocation totals were 38, 32, and 27 across the one-, two-, and three-task windows. GPU memory was reported near 42.1%; GPU utilization reported zero in some windows despite invocations, so that utilization metric is incomplete. Direct model-latency samples were sparse; queue-wait telemetry is not emitted by the current inference service. The benchmark therefore does not attribute a GPU scaling benefit to ECS.

Qdrant stayed green at 56,663 points against a configured 180,000-point cap; the MarkupSafe revision remained at 620 points across five ready generations. The benchmark created no S3 artifact pair. S3 remained enabled and cleanup remained disabled. Qdrant per-query latency and cluster headroom metrics were not available.

## 6. Cost and billing

Each capacity used 376 paid generation requests (256 standard plus 120 higher-concurrency), for 1,128 successful requests total. Actual Bedrock token counts sum to 2,080,041 input and 397,949 output tokens. Repriced at AWS’s published Qwen3 Coder 30B A3B rates of $0.1545 per million input tokens and $0.618 per million output tokens, estimated generation cost is **$0.567**. Extra ECS task time from CloudTrail fixed-capacity transitions was 1,225 task-seconds beyond the one-task baseline; using the benchmark’s 2-vCPU/8-GB Fargate rate of $0.1165/hour and AWS’s $0.005/hour in-use public IPv4 rate gives **$0.041**. Total estimated incremental cost is about **$0.61**, or **$0.00054 per successful request**, excluding the already-running baseline task, SageMaker, Redis, ALB, small S3/CloudFront/CloudWatch charges, and any credits or discounts. Bedrock and IPv4 list prices are documented on [AWS Bedrock pricing](https://aws.amazon.com/bedrock/pricing/), [AWS Fargate pricing](https://aws.amazon.com/fargate/pricing/), and [AWS VPC pricing](https://aws.amazon.com/vpc/pricing/).

Cost Explorer data through 2026-12-11 was marked `Estimated=true` for every day; the most recent day had no service entries. The reported daily ECS amounts therefore do not represent final billed cost. The $0.61 figure is a token-and-runtime estimate, not a finalized invoice.

## 7. ECS autoscaling recommendation

Keep ECS autoscaling **disabled** until a longer production observation confirms the threshold. For a future first policy, use existing ALB `RequestCountPerTarget` target tracking with minimum 1, maximum 3 tasks, a provisional target of **100 requests per target per minute**, 120-second scale-out cooldown, and 300-second scale-in cooldown. This target sits between the observed one-task rate near 191–221 requests/minute at concurrency 8–16 and the three-task rate near 80–128 per target/minute. The high-concurrency results support three as a practical tested maximum; service CPU alone is too low to represent streaming demand.

Treat 100/minute as a starting point, not a validated production SLO. The run was short, warm-cache focused, used one GPU replica, and did not include a realistic distribution of long-lived streams or indexing jobs. ALB request rate does not encode stream duration or queued work. The 30-second task-local counters are useful diagnostics but do not form a continuous, service-wide scaling metric. Keep CPU as an alarm/guardrail rather than the only scale trigger, and do not add custom metric infrastructure on this evidence.

## 8. Restored state and conclusion

ECS is restored to desired/running/pending `1/1/0` on task definition `:8`. The remaining task `38c7e5439e7b481f96f8bf8b5cfa65fb` and its ALB target are healthy on the expected digest. CloudFront distribution `E1JRJKEFUWO6KE` is `Deployed`; `/api/health` returns HTTP 200 `{"status":"ok"}`; protected runtime metrics show zero active index jobs and no active or queued requests. ECS autoscaling targets remain absent and scale-in protection remains disabled. SageMaker is `InService` with one replica; Redis and its AMI/configuration are unchanged. The final full Terraform plan reports **No changes**. All benchmark command sessions completed before restoration.

No application changes, new infrastructure, image publishing, GPU changes, Redis changes, Qdrant cleanup, generation/artifact deletion, retrieval-quality evaluation, or larger performance benchmark was performed.

## Raw results

- [Starting infrastructure and billing snapshot](../server/evals/results/phase6d_final_ecs_start_state.json)
- [1-task standard run](../server/evals/results/phase6d_final_tasks1_equivalent.json), [2-task standard run](../server/evals/results/phase6d_final_tasks2_equivalent.json), [3-task standard run](../server/evals/results/phase6d_final_tasks3_equivalent.json)
- [1-task 12/16 probe](../server/evals/results/phase6d_final_tasks1_highconcurrency.json), [2-task 12/16 probe](../server/evals/results/phase6d_final_tasks2_highconcurrency.json), [3-task 12/16 probe](../server/evals/results/phase6d_final_tasks3_highconcurrency.json)
- [SageMaker replica samples: 1 task](../server/evals/results/phase6d_tasks1_sagemaker_samples.json), [2 tasks](../server/evals/results/phase6d_tasks2_sagemaker_samples.json), [3 tasks](../server/evals/results/phase6d_tasks3_sagemaker_samples.json)
- [SageMaker samples: high-concurrency 1 task](../server/evals/results/phase6d_tasks1_highconcurrency_sagemaker_samples.json), [2 tasks](../server/evals/results/phase6d_tasks2_highconcurrency_sagemaker_samples.json), [3 tasks](../server/evals/results/phase6d_tasks3_highconcurrency_sagemaker_samples.json)
- [Task-specific request IDs and runtime samples](../server/evals/results/phase6d_final_task_logs.json)
- [Final infrastructure and Qdrant snapshot](../server/evals/results/phase6d_final_ecs_final_state.json)
- [Token, incremental task-runtime, and Cost Explorer estimate](../server/evals/results/phase6d_final_ecs_cost_estimate.json)
- [Final Terraform plan](../server/evals/results/phase6d_final_terraform_plan.txt)
