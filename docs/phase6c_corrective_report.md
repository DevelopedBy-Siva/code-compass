# Code Compass — Phase 6C Corrective Engineering Report

- **Date**: 2026-12-10 (America/Phoenix)
- **Scope**: Local corrective code, tests, local CPU-image validation, and read-only Terraform validation/plan before Phase 6D.
- **Production changes**: None. No Terraform apply, ECS scaling, image push, Redis mutation, or production Qdrant write/delete was performed.
- **Terraform result**: Full plan reported `No changes. Your infrastructure matches the configuration`.
- **Backend result**: `154 passed, 17 warnings, 23 subtests passed` in 60.21 seconds.

## 1. Phase 6C race and root cause

The two concurrent MarkupSafe requests in Phase 6C did not reach one atomic job-creation decision. Each API replica created a fresh job ID and wrote the repository's current job record before an indexing worker acquired its Redis lease. A second replica arriving during that gap could see a queued record with no worker heartbeat/lease, classify it as abandoned, and replace it with a different job ID. The first worker then proceeded independently; the old lease acquisition was not a reservation for the API request itself. Both requests embedded all 124 chunks and published separate ready generations.

That ordering left the worker lease too late to deduplicate job submission. A lease alone also cannot make a replica that has already scheduled work join the winning job. This explains the two completed jobs, two embeddings, and two generations observed in Phase 6C.

## 2. Atomic reservation and worker coordination

Job identity now includes canonical repository key, resolved source revision, embedding/index configuration signature, and the `reindex` flag. The configuration signature records embedding model ID and revision, vector dimension, retrieval instruction, parser/chunking version, and index schema version.

`RedisCache.reserve_indexing_job` uses a Lua script so Redis makes the owner/joiner decision atomically. The first caller installs the reservation and shared job record. Concurrent equivalent calls join that job ID, and their session hashes are merged into the shared job. Only the reservation owner submits an indexing worker. A queued reservation is visible before worker startup; the reservation expires after 90 seconds if abandoned and is refreshed during active job updates. Terminal job records keep the normal configured job TTL.

Worker coordination uses a lease scope derived from the same repository/revision/configuration/reindex identity. A worker that cannot acquire the healthy Redis lease exits instead of embedding. Before publication, the worker checks that it still owns the lease, which fences a stale worker when Redis is healthy. Job-status polling for a job owned by another process reads the shared Redis record instead of returning an out-of-date local copy.

Equivalent concurrent explicit reindex requests join one another. A later explicit reindex after the prior job is terminal can reserve a new job and generation. A normal request for an already-ready compatible snapshot still reuses that snapshot without embedding.

### Redis outage behavior

For compatibility with the existing degraded mode, a Redis outage permits local job execution; the service cannot claim exactly-once embedding while its coordination store is unavailable. If Redis is reachable and reports a missing or superseded lease, publication is blocked. If Redis itself is unreachable at the publication check, the worker logs the outage and continues, so duplicate at-least-once work remains possible in that failure mode. Qdrant generations are immutable and retained, so this behavior can leave extra complete generations; it does not justify deleting prior generations automatically.

## 3. Verification

The complete backend suite passed after the final source changes. It includes the real-Redis 7.4.8 process test and two-independent-API-process HTTP test, using isolated test Redis/Qdrant/inference services:

- Simultaneous 2-process and 8-process reservation races produced exactly one owner and one shared job ID; all participating session hashes were retained.
- Separate repository, source revision, and index configuration identities reserved independently. An abandoned one-second reservation expired and a later caller became owner.
- Two independent API processes submitted the same repository revision concurrently. They returned one job ID, made one embedding batch, and created one ready generation. A normal repeat reused the ready snapshot without new embedding. Two simultaneous explicit reindex requests then shared a new job ID, made one additional embedding batch, and left two ready generations total.
- Existing interruption, stale-worker/lease-fencing, cache, incremental-index, Redis-outage, job/session-isolation, and security tests also passed.

Full suite command, run from `server/`:

```text
/private/tmp/cc-phase6c-py311-venv/bin/python -m pytest -q
154 passed, 17 warnings, 23 subtests passed in 60.21s
```

The isolated real Redis test uses `redis:7.4.8-alpine`; it was run successfully in the final full suite. The reported warnings were existing Qdrant compatibility, Tree-sitter deprecation, and local-Qdrant payload-index warnings.

## 4. ECS task protection and capacity signals

ECS task-protection acquire/release calls now use at most three attempts, bounded delays, and a maximum 15-minute protection expiry. Failures are logged with the operation and task context and counted in runtime metrics. Missing task-agent configuration is also visible when protection is enabled. The live service remains configured with scale-in protection disabled; this change does not enable it or alter the live service.

Task identity is read once from the ECS task metadata endpoint during process startup. The existing protected `/api/metrics/cache` payload now includes task identity, active indexing jobs, and scale-in-protection counters. A periodic structured `runtime_capacity_sample` log (30-second default, 10-second minimum) includes task identity plus active and queued query requests, active streams, and active index-submission requests. These samples use the existing application log group. No AWS API call was added to the query hot path.

A 50,000-iteration local microbenchmark measured the capacity counter acquire/release path at **1.45 µs per operation**, versus **0.69 µs** for the semaphore alone, an added **0.75 µs**. This measures only the instrumentation wrapper, not end-to-end query latency. The counters now expose the occupancy signals needed to calibrate later scaling thresholds; they do not select or enable an autoscaling policy.

## 5. Redis AMI drift correction

The live Redis EC2 instance was read as `i-0b16c3dc0234fb3c2`, using AMI `ami-03f70ffa1f60a3d93`. The Terraform configuration had selected the latest matching SSM AMI dynamically, which caused an unrelated replacement proposal when that data source moved. The Redis instance now takes an explicit validated `redis_ami_id`; the local Terraform variables pin it to the deployed AMI. The variable is marked sensitive to avoid Terraform showing a value-only update due to a sensitivity annotation.

`terraform fmt -check -recursive`, `terraform validate`, and a fresh full `terraform plan -input=false -no-color` all succeeded. The full plan had no changes, including no Redis replacement. No apply was run.

## 6. CPU image validation

The local `code-compass-cpu:phase6c-corrective` image was rebuilt from the final source. The image passed imports for the server and required runtime dependencies, `pip check` (`No broken requirements found`), and `scripts/test-cpu-container.sh` hygiene and smoke checks. The build was local only; it was not pushed or published. Docker reported the expected emulation warning because the image targets `linux/amd64` on an `arm64` host.

## 7. Files changed

- `server/src/redis_cache.py`: atomic reservation and shared job-state updates.
- `server/src/rag_system.py`: revision/config scoped jobs and leases, reservation owner scheduling, cross-process status polling, task protection logs/counters, and task identity.
- `server/server_app.py`: active/queued request and stream counters and periodic task capacity samples.
- `server/tests/test_redis_748_phase6a.py`: real Redis process/API concurrency, reuse, reindex, identity, and abandonment coverage.
- `server/tests/test_security_and_integration.py`: runtime metrics and capacity counter coverage.
- `infra/terraform/redis.tf`, `infra/terraform/variables.tf`: explicit deployed AMI pin.
- `scripts/test-cpu-container.sh`: portable handling of an empty optional Redis environment-argument array.

The existing Phase 6B/6C reports and raw results were preserved. The previously modified `server/evals/run_aws_baseline_benchmark.py` was also preserved and is outside this corrective change.

## 8. Phase 6D retest gate

Before the next authorized multi-task exercise, deploy this code through the normal reviewed path while keeping the service at one task, ECS autoscaling off, and scale-in protection disabled. Verify health and the protected metrics payload, then run two simultaneous indexing submissions from independent sessions for the same pinned repository revision. Confirm both callers see the same job ID, exactly one embedding execution and artifact publication occur, and Qdrant has exactly one newly ready generation for that run. Poll job status through both sessions, preserve the Phase 6C generations, and only then conduct a separately authorized fixed two-task comparison.

If Redis coordination is unavailable, this retest cannot demonstrate exactly-once work; the outcome must be interpreted using the explicit at-least-once outage behavior above. The Phase 6C baseline should continue to be used for performance comparisons, since this corrective phase did not rerun the 120-question retrieval evaluation.
