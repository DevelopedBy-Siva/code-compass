# Code Compass — Final Engineering Review

**Evidence cutoff:** 2026-12-11. The latest live application and infrastructure validation is Phase 7, captured at 07:15:25 UTC. AWS APIs were unreachable for a fresh read-only check during report preparation, so current state below refers to that captured evidence. Application and infrastructure are frozen.

## Executive summary

The portfolio deployment provides repository indexing and cited code answers through a streaming web application. The final deployed configuration uses one 2-vCPU/8-GiB ECS Fargate task, an external temporary Redis cache, Qdrant Cloud as the durable vector and snapshot store, optional S3 lexical-index artifacts (enabled), one SageMaker `ml.g5.xlarge` for embeddings and reranking, and Bedrock for streaming generation. The Phase 7 add/modify/delete fixture passed full indexing, incremental indexing, snapshot reuse, and cited answers for both revisions.

Performance evidence supports retrieval-quality parity and substantial retrieval, hydration, and direct GPU improvements in their tested workloads. Fixed-capacity ECS results show a throughput benefit from three tasks at concurrency 16. Automatic ECS scaling has demonstrated two scale-outs and one scale-in, from three tasks to two; scale-in to one was not observed. ECS autoscaling is currently disabled. These results do not establish sustained production throughput: Bedrock throttling constrained one experiment, and ALB request counts do not measure stream occupancy or indexing load.

## Final reference architecture

```text
Browser
  → React application on Vercel Hobby (cle1)
  → Vercel server-side API proxy (shared secret; streams SSE without buffering)
  → CloudFront HTTPS distribution (caching disabled; private VPC origin)
  → Internal ALB in private subnets
  → ECS Fargate CPU orchestration (1 task; 2 vCPU, 8 GiB; FastAPI, 1 worker)
      ├─ Redis on isolated EC2 t4g.micro: temporary sessions, conversation history,
      │  retrieval/query-embedding caches, job metadata and indexing ownership
      ├─ Qdrant Cloud: authoritative vectors and immutable ready repository generations
      ├─ S3: private, immutable prebuilt lexical-index artifacts (ccidx-v1)
      ├─ SageMaker ml.g5.xlarge: Qwen3 embedding and reranking inference
      └─ Bedrock Converse/ConverseStream: answer generation
```

Terraform defines networking, IAM, secrets, CloudFront/VPC origin, ALB, ECS, Redis, SageMaker, S3, CloudWatch, and scaling policies. ECR stores immutable CPU and inference images; GitHub Actions builds and publishes them through the protected deployment workflow. The latest captured deployment used ECS task definition `:8`, SageMaker at one replica, Redis persistence disabled, Qdrant cleanup disabled, and no ECS scalable target or policy. SageMaker target tracking remains configured for one to two replicas. Vercel Hobby and the connected Qdrant service are external to the AWS Terraform stack. See [architecture](architecture.md), [deployment](deployment.md), and [Phase 7 live validation](phase7_live_incremental_indexing_report.md).

The architecture document also describes `local` and `http` inference modes and an ECS Redis sidecar for local development or rollback. Those are optional configurations; production currently uses `INFERENCE_MODE=sagemaker` and external Redis. Two- and three-task ECS deployments, and a two-replica SageMaker endpoint, were tested temporarily and are not the final deployed capacity.

## Correctness and data flows

### Indexing and snapshot reuse

The API resolves a repository branch or commit to a source SHA and checks for a compatible ready Qdrant generation. If one exists, it reuses that snapshot. Otherwise it schedules a bounded indexing job. A full or incremental build parses source files, embeds chunks through SageMaker, and writes points to a new, not-ready Qdrant generation. Incremental indexing compares file revisions and chunk hashes, copies compatible vectors from prior generations, and embeds changed/new chunks. Deleted paths are omitted. Where compatible, a compressed `ccidx-v1` artifact is written to private S3 with a manifest and checksum.

The new Qdrant generation is activated only after completeness and source-revision checks; failed staging preserves the previous ready generation. Prior generations are retained, and automatic cleanup remains disabled. Redis leases and job records coordinate work temporarily, while Qdrant remains authoritative after task or cache loss. Redis is nonpersistent and can evict reconstructible data.

### Cold hydration and query execution

When a task lacks a local snapshot, it hydrates the lexical and path indexes from a validated S3 artifact when available; otherwise it scrolls Qdrant and builds local indexes. Each task keeps bounded in-memory chunk, BM25, and path indexes, with LRU eviction protecting indexes pinned by active queries. A result-cache hit in Redis bypasses embedding, vector search, BM25, path scoring, and reranking. On a miss, query embedding, Qdrant dense search, and local lexical/path retrieval run concurrently; reciprocal-rank fusion and SageMaker reranking choose context for Bedrock.

### Streaming and cross-replica state

The API forwards Bedrock streaming output as SSE through the CloudFront, ALB, ECS, and Vercel proxy chain. The browser shows provisional deltas; final sources and citations are reconciled on completion. Cancelled or failed partial answers are not stored as completed conversation turns. Redis holds temporary conversation history, so a request routed to another task can continue the session. Qdrant snapshots and S3 artifacts can be reconstructed or hydrated on a replacement task.

Local distributed-process tests covered session continuity, duplicate request IDs, failure recovery, cache loss, artifact validation, concurrent cold hydration, and other scenarios. Live multi-task tests exposed indexing race conditions in earlier revisions. The corrected revision passed a focused same-commit reuse race, but task attribution for the joiner was inferred from round-robin routing in that run. Phase 7 validated incremental correctness on a single task, not cross-replica indexing ownership.

## Validated portfolio claims

| Claim | Result and scope | Supporting evidence |
|---|---|---|
| Retrieval quality preserved through reranking optimization | On the pinned 120-question corpus, Hit@1/5/8=`0.6083/0.8250/0.8917`; MRR@8=`0.7024` baseline and batch-4; batch-8 MRR@8=`0.7022`. One query moved from relevant rank 7 to 8. | [Performance report](performance.md); `phase3_retrieval_quality_2x.json`, `phase_e_retrieval_quality_20261210T075723Z.json` |
| Reranking optimization reduced latency and memory | Same A100/corpus: P50/P95/P99 `2.097/3.971/5.463 s` to `0.680/1.281/1.554 s`; peak reserved memory `38.06` to `7.94 GB`. Local A100 result; not an A10G guarantee. | [Performance report](performance.md); `phase3_verification_2x.json` |
| S3 artifacts shortened cold hydration | Local HTTP emulator, Django-scale 42,535 chunks: `29.85 s` Qdrant hydration vs `0.719 s` S3 artifact load (`41.5x`); peak traced RAM `658.74` vs `207.58 MB`. Live ECS S3 hydration also passed, but local speedup is not a live AWS comparison. | [Phase 5 report](phase5_report.md); `phase5_performance_and_parity.json`; [Phase 6B report](phase6b_live_deployment_report.md); `phase6b_hydration_and_replacement.json` |
| Incremental indexing reused embeddings live | Phase 7 fixture: 4 of 8 target-generation chunks reused, 4 embedded; added/modified/deleted paths reflected correctly; both revisions reopened with no job and cited the correct files. No updated-commit rebuild comparison. | [Phase 7 report](phase7_live_incremental_indexing_report.md); `phase7_incremental_index.json`, `phase7_generation_s3_audit.json`, `phase7_snapshot_reuse_queries.json` |
| One to three ECS tasks improved the fixed-capacity high-concurrency workload | MarkupSafe, warm cached streams: concurrency 16 throughput `3.258`, `5.109`, `6.417 req/s` at 1/2/3 tasks; P95 end-to-end latency `4.777`, `3.352`, `2.562 s`; 1,128/1,128 requests succeeded across the benchmark. Short run with one SageMaker replica. | [Final ECS benchmark](phase6d_final_ecs_benchmark.md); `phase6d_final_tasks{1,2,3}_highconcurrency.json` |
| ECS target tracking performed observed transitions | Mixed live workload: scale-outs `1→2→3`, then one scale-in `3→2`; all 426 streams succeeded. `2→1` was not observed; Terraform restored one task. | [Autoscaling retest](phase6e_ecs_autoscaling_retest.md); `phase6e_retest_experiment.json`, `phase6e_retest_live_samples.jsonl` |
| Streaming, citations, and conversation continuity work live | Phase 6B passed streaming, citation, multi-turn, cancellation, reset, and replacement checks; Phase 7 returned cited answers for both fixture revisions. | [Phase 6B report](phase6b_live_deployment_report.md); `phase6b_functional.json`, `phase6b_hydration_and_replacement.json`; Phase 7 query results |

## Known limitations

- Bedrock request quotas and throttling constrain sustained answer generation. One earlier ECS scaling attempt stopped after five incomplete throttled streams.
- ALB request-count scaling does not directly measure active stream occupancy, request duration, or indexing work. ECS CPU stayed low while requests waited on external inference and generation.
- ECS autoscaling is disabled. Two scale-outs and `3→2` scale-in were observed; automatic scale-in from two to one remains unverified.
- Redis is temporary and nonpersistent. Cache eviction or restart loses sessions and coordination records; Qdrant remains authoritative for indexed snapshots.
- Exactly-once indexing is not guaranteed during coordination outages. Local simulations pass deduplication cases, but live races exposed timing failures in earlier revisions.
- Cross-replica attribution in the focused successful indexing race was partly inferred from ALB round-robin behavior; the joiner lacked a dedicated application log record.
- Qdrant collection generation retention and long-term capacity need an operational policy. Cleanup is disabled. The configured 180,000-point guard is not a provider capacity measurement.
- Large-repository hydration can pressure the per-task local index cache. Current ECS limit is 1 GiB and two concurrent hydrations; Django-scale local traces used about 208 MB per hydration with S3 artifacts.
- Phase 7 used a very small fixture (7 initial and 8 updated chunks). It does not establish large-repository incremental behavior or a full-rebuild speedup for the updated commit.
- Public application access is protected by the server-side proxy secret but is not equivalent to production end-user authentication.
- Qdrant service headroom and per-query capacity telemetry were unavailable; sampled ECS, Redis, and SageMaker metrics do not represent continuous peaks.
- The Phase 6C live duplicate-index race and the Phase 6D pre-reservation race failure remain part of the historical evidence. Later focused passes do not establish exactly-once behavior under all concurrent or failure conditions.

## Evidence index

The report set preserves historical measurements and raw outputs. See [final benchmark summary](final_benchmark_summary.md) for workload-by-workload comparisons, [resource and cost review](final_resource_and_cost_review.md) for sizing and costs, and [demonstration checklist](demo_recording_checklist.md) for a practical walkthrough.
