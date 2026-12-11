# Code Compass — Final Resource and Cost Review

**Reference point:** Latest captured live state is Phase 7, 2026-12-11 07:15:25 UTC. A new AWS API request could not connect to STS while preparing this report. Cost Explorer values below come from existing read-only snapshots and are delayed estimates, not final charges.

## Resource sizing

| Resource | Existing tested deployment | Observations and recommendation |
|---|---|---|
| ECS CPU orchestration | 1 Fargate task, 2 vCPU, 8 GiB, one Uvicorn worker; `LOCAL_INDEX_MAX_BYTES=1 GiB`; up to two concurrent hydrations and two indexing jobs. | Live short windows sampled CPU around 0.5–2% and memory about 2.3–2.5% of task capacity. Those sparse samples miss active stream peaks. Keep this configuration for the portfolio deployment. A small demo may use the same task because it is the deployed and validated baseline; smaller task sizes were not validated. |
| ECS horizontal capacity | Fixed capacity 1, 2, and 3 tasks was benchmarked. Automatic scaling later performed `1→2→3→2`; minimum scale-in to 1 was not observed. | Two and three tasks share Redis, Qdrant, one GPU replica, and Bedrock. For a higher-demand design, 1–3 tasks is the measured candidate range, but ECS autoscaling remains disabled pending reliable cross-replica indexing coordination and a calibrated metric for stream occupancy/indexing load. Do not describe the candidate as production validated. |
| Local index memory | Current ECS task allocates a 1 GiB LRU cache, up to 16 snapshots, two concurrent hydrations. | Local S3 artifact benchmarks for Django scale (42,535 chunks) traced a 207.6 MB peak per hydration vs 658.7 MB for Qdrant scroll plus rebuild; two simultaneous artifact hydrations imply roughly 415 MB of those traced peaks. Actual ECS process memory sampling is sparse. Large repositories can still pressure local memory/cache. |
| Redis | External Redis 7.4.8 on `t4g.micro` (1 GiB host), 256 MiB max memory, `allkeys-lru`, no persistence; Redis data disk 8 GiB encrypted gp3. | Observed live memory about 1.4–3.1 MB, peak 2.63 MB in earlier runs, with no evictions. Phase 5 footprint estimate: about 3.6 KB/session at ordinary history and up to about 25 KB at the configured conversation cap. Existing size fits tested demonstration use. Traffic/session growth has not been load-tested. Redis is temporary; loss clears sessions and coordination state. |
| SageMaker GPU / VRAM | One `ml.g5.xlarge` A10G, 24 GiB VRAM, serving pinned Qwen3 embedding/reranker models with concurrency 1 and queue cap 32. Target tracking remains configured for 1–2 replicas. | Live sampling reported roughly 42% GPU memory in ECS benchmark windows; GPU utilization metrics were inconsistent despite endpoint calls. Direct warmed tests showed throughput gains from a second replica, at higher cost. For a demo use one. For higher demand, 1–2 replicas are a measured option, but direct model results do not establish end-to-end application capacity. A100 configurations in local tests are not validated for this A10G. |
| Qdrant | Qdrant Cloud collection was green at 56,678 points after Phase 7; configured guard 180,000 points. Cleanup disabled; multiple ready generations retained. | The configured guard is an application warning/limit, not provider capacity evidence. Earlier audit estimated 4.5–5 KB RAM per point for the tested in-memory vector/HNSW layout, but provider cluster RAM/CPU/storage headroom was not available. Keep current collection and monitor provider capacity; long-term generation retention needs a policy. No cleanup was performed. |
| S3 artifacts | Private bucket, `ccidx-v1`, immutable bundle/manifest pairs, checksums, 30-day lifecycle. Enabled in live deployment. | Tested compressed artifacts range from about 0.02 MB (59 chunks) to 13.32 MB (42,535 chunks) in local measurements. Phase 7 wrote 12,616 bytes for two fixture generations. No total production-bucket inventory or long-term usage projection is available. |
| Bedrock | `qwen.qwen3-coder-30b-a3b-v1:0` in `us-east-2`, ConverseStream. | Token costs are small per short demonstration workload, but service request quotas limited sustained stream traffic during one ECS test. No quota headroom or sustained generation capacity was established. |

## Recommended operating profiles

| Profile | Suggested resources | Evidence status |
|---|---|---|
| Small demonstration | One 2-vCPU/8-GiB ECS task, Redis `t4g.micro`, one `ml.g5.xlarge`, existing Qdrant collection, S3 artifact hydration. Keep ECS autoscaling disabled. Use an already-indexed repository. | These are the live tested baseline settings. Small task reductions are untested. |
| Existing tested deployment | Same as the Phase 7 captured state: one ECS task; Redis 256 MiB LRU/no persistence; one SageMaker GPU; Qdrant configured guard 180,000; 1 GiB local index cache; S3 artifacts on. | Captured live configuration; Phase 7 final health and indexing evidence. |
| Higher-demand conceptual deployment | ECS 2–3 tasks for concurrent request capacity; SageMaker 2 replicas if embedding/reranking queueing is the measured bottleneck; retain 8 GiB/task and explicitly budget each task’s local index cache. Add operational monitoring for active streams/index work, Bedrock throttles, Qdrant growth, and Redis evictions before enabling automatic scaling. | Conceptual recommendation from fixed-capacity and direct GPU experiments. The combined profile was not tested, and current cross-replica indexing limitations and Bedrock quotas remain. |

## Cost estimates

### Approximate live baseline hourly rate

The preserved estimate is **about $1.5665/hour** before Bedrock tokens and unitemized services. This is a calculated list-price estimate, not a bill:

| Component | Approximate hourly estimate |
|---|---:|
| SageMaker `ml.g5.xlarge`, 1 replica | $1.4080 |
| ECS Fargate, 2 vCPU / 8 GiB, 1 task | $0.1165 |
| Redis `t4g.micro` | $0.0095 |
| Application Load Balancer | $0.0225 |
| Two in-use public IPv4 addresses | $0.0100 |
| **Approximate baseline** | **$1.5665** |

The estimate excludes CloudFront requests/transfer, CloudWatch, ECR/S3 storage and requests, Qdrant Cloud, taxes, discounts/credits, and final billing adjustments. Deployment documentation lists Vercel Hobby and the current Qdrant plan as $0 project cost; these external plan terms were not rechecked for this report.

### Marginal and token-based cost

- One additional 2-vCPU/8-GiB Fargate task is about **$0.1165/hour**, plus about **$0.005/hour** for its public IPv4 address: approximately **$0.1215/hour**. Phase 6D used these rates to estimate 1,225 extra task-equivalent seconds at about **$0.041**.
- One additional `ml.g5.xlarge` replica is approximately **$1.408/hour** at the saved rate basis. This excludes any scaling startup/warm-up effects.
- Recorded Bedrock Qwen3 Coder rates: **$0.1545 per million input tokens** and **$0.618 per million output tokens**. Estimate: `(input_tokens × 0.1545 + output_tokens × 0.618) / 1,000,000`. A 1,000-input/300-output-token response is about $0.00034 at those rates.
- Phase 7’s three generation queries used 2,991 input and 694 output tokens, estimated at **$0.0009**. Existing ECS and SageMaker capacity was already running; these are marginal generation costs, not total service costs.

### Recorded experiment windows

| Window | Recorded estimate | Basis and exclusions |
|---|---:|---|
| Phase 4 direct GPU autoscaling, 33m03s, 3,633 inference requests | $1.3146 infrastructure; $0 Bedrock | Reported experiment window estimate; no inference errors. `phase4_sagemaker_autoscaling_report.md`. |
| Phase 6C two-task validation | ~$0.26 incremental | About $0.036 Bedrock plus ~$0.22 extra Fargate/public IPv4 and other estimates; shared baseline excluded. `phase6c_ecs_horizontal_scaling_report.md`. |
| Phase 6D fixed-capacity ECS comparison | ~$0.61 incremental | $0.567 estimated Bedrock plus $0.041 extra task runtime. Excludes baseline ECS/SageMaker/Redis/ALB and small traffic/storage charges. `phase6d_final_ecs_cost_estimate.json`. |
| Phase 6E successful ECS autoscaling retest, 33m03s | ~$1.151 total window estimate | ~$0.212 generation + ~$0.076 extra task runtime + ~$0.863 baseline estimate. Excludes unitemized services and final billing; 426 streams succeeded. `phase6e_retest_request_summary.json` and `phase6e_retest_experiment.json`. |
| Phase 7 incremental fixture | ~$0.0009 incremental generation | No additional ECS task or SageMaker replica; excludes shared baseline, S3 requests/storage and transfer. `phase7_cost_estimate.json`. |

These are separate windows with different scopes. They must not be summed into a cumulative deployment bill. Phase 4 and Phase 6E also include baseline infrastructure time; Phase 6D reports incremental comparison cost.

### Billing snapshots and cost controls

Existing Cost Explorer snapshots through 2026-12-11 were marked `Estimated=true` for every returned day. In the Phase 6E snapshot, cumulative daily service groupings netted to approximately $0 after a negative AWS Data Transfer credit/adjustment, while ECS showed about $0.016 for Dec 10. The Dec 11 result had no service groups and $0 reported. These values are delayed estimates and are not actual billed charges. A fresh read-only AWS request failed to connect to `sts.us-east-2.amazonaws.com`, so no newer billing result could be obtained. Do not interpret the near-zero net snapshot as the cost of the live resources.

The dominant recurring estimate is SageMaker, about 90% of the listed $1.5665/hour baseline. Keeping the deployment temporary and tearing it down after demonstrations is appropriate for this portfolio because the GPU endpoint accrues the largest hourly cost even when the application is idle. The teardown steps are in [deployment.md](deployment.md); no teardown was run for this review.

## Cost and resource evidence

[Phase 5 sizing/hydration results](phase5_report.md) · [Phase 6D infrastructure and cost snapshot](../server/evals/results/phase6d_final_ecs_start_state.json) · [Phase 6D cost estimate](../server/evals/results/phase6d_final_ecs_cost_estimate.json) · [Phase 6E before/after Cost Explorer and estimate](../server/evals/results/phase6e_cost_before.json), [after](../server/evals/results/phase6e_cost_after.json), [experiment cost](../server/evals/results/phase6e_cost_estimate.json) · [Phase 7 final state](../server/evals/results/phase7_final_state.json), [Phase 7 cost estimate](../server/evals/results/phase7_cost_estimate.json).
