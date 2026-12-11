# Code Compass — Indexing Lifecycle Refactor

- **Date**: 2026-12-10 (America/Phoenix)
- **Scope**: Local indexing lifecycle and Git revision correctness refactor.
- **Production state**: Not changed. No production Redis, Qdrant, S3, AWS, ECS, SageMaker, Terraform, or container registry operation was performed.
- **Implementation status**: Requested local validation is complete in the `cc` Conda environment with Docker Desktop. All Redis 7.4.8 tests, the deterministic independent-process race, the full backend suite, CPU image checks, and CPU smoke passed. No implementation changes were needed during validation; regression fixtures now cover both joined-session queries, legacy-key reuse, ownership renewal, deterministic annotated tags, and explicit default-branch setup.

## 1. Confirmed root causes

The Phase 6C and Phase 6D reports describe distinct failures. The phase 5 design used a process-local worker map and a separate Redis lease; the first live failure showed that this did not deduplicate equivalent work. The phase 6C reservation then deduplicated job IDs, but did not replace the prior lifecycle writers.

The phase 6D raw result confirms that both requests received job `5cf54f75-3357-4f98-bd81-7b8963b15437`, yet one session was marked failed while the other was still indexing. The existing `create_or_reset_repository` wrote a queued job record before `submit_indexing_job` called `reserve_indexing_job`. The joiner inspected that unowned record and called `_record_job_state(..., status="interrupted")` because it could not see a matching local worker, heartbeat, or lease. That write raced with the owner's later reservation and worker updates. The completed job with zero embedded chunks and no generation was therefore an inconsistent outcome, not a successful indexing result.

The previous Redis representation also copied mutable job status to repository-key, job-ID, and reservation keys. Worker coordination separately used a reservation key, a lease key, heartbeat timestamps, process IDs, and local worker dictionaries. These independent authorities could disagree.

Git resolution had a parallel identity problem. Explicit annotated tags were read using the `refs/tags/<tag>` object ID, while a checkout uses the peeled commit. The indexing key and snapshot lookup could therefore use a tag object while the index metadata used the actual commit. Clone also resolved a branch again, leaving a branch-movement window between request identity and worker checkout.

## 2. Previous lifecycle

```mermaid
sequenceDiagram
    participant API
    participant Session as Session and local repository state
    participant Redis as Multiple job, reservation, and lease keys
    participant Worker as Replica-local worker map
    participant Qdrant
    API->>Session: create/reset and publish queued job
    Session->>Redis: write repository and job status
    API->>Redis: reserve equivalent job
    Redis-->>API: owner or joiner
    API->>Worker: owner schedules worker
    Worker->>Redis: acquire separate lease and mirror progress
    Note over API,Redis: A joiner can classify pre-reservation queued state as abandoned
    Worker->>Qdrant: publish generation
```

## 3. Final lifecycle

```mermaid
sequenceDiagram
    participant API
    participant Qdrant
    participant Redis as One job record plus identity-to-ID key
    participant Session as Session reference
    participant Worker as Owner replica
    API->>Qdrant: resolve compatible completed snapshot
    alt Compatible snapshot exists
        Qdrant-->>API: verified generation and commit
        API->>Session: persist completed snapshot reference
    else Indexing required
        API->>Redis: atomic create-or-join(identity, owner token, queued)
        Redis-->>API: owner or existing job
        API->>Session: persist job ID reference
        alt Owner
            API->>Worker: schedule one local worker
            Worker->>Redis: token-checked start, progress, renew, terminal update
            Worker->>Qdrant: stage, verify, and publish immutable generation
            Worker->>Redis: complete with verified generation ID
        else Joiner
            API-->>API: return shared job; schedule no worker
        end
    end
    API->>Redis: read-only status polling
```

## 4. Authoritative job and ownership protocol

`RedisCache.create_or_join_indexing_job` now uses one Lua operation under healthy Redis. Its identity is the canonical repository key, exact resolved source commit, index configuration signature, and existing `reindex_requested` intent. The configuration signature retains the embedding model ID and revision, vector dimension, retrieval instruction, parser/chunking version, and index schema version.

The script writes one mutable JSON record at `job:id:<job_id>`. The identity key stores only the selected job ID; it carries no job status. The record contains the job ID, repository key, source and target commit, configuration signature, owner token, status, progress, session hashes, ownership expiry, timestamps, completed generation and error details as they become available. Session hashes are merged atomically for joiners. There is no status mirror by repository key and no reservation-status mirror.

Creation sets the owner token, expiry, and queued state in the same Redis operation. Only the returned owner schedules a worker. An active record joins only while its owner expiry is valid. An expired record can be replaced atomically with a new job ID and owner token. The old job record remains pollable until normal TTL expiry, but its owner can no longer mutate it.

Worker start, progress, renewal, completion, failure, and interruption use `mutate_owned_indexing_job`. Its Lua script checks both job ID and owner token, verifies that the job is still active and that ownership has not expired using Redis `TIME`, and only then writes. Progress and heartbeat updates renew the same ownership expiry. There is no second worker lease.

Repository and job status reads now observe Redis. They do not infer failure from local worker dictionaries, local process identity, or absent leases. Session records reference a job ID, or a completed snapshot, and are overlaid with the authoritative job result on reads. A pre-reservation session allocation is `preparing` and has no job ID; externally visible `queued` status is only published after atomic ownership exists.

## 5. Completion, snapshots, and retry behavior

Normal requests reuse a compatible Qdrant snapshot. When a job completes while another request is between Qdrant lookup and Redis reservation, the Redis protocol can return the terminal result for reuse; the caller verifies that the exact generation still exists in Qdrant and matches source revision and configuration before accepting it. If the Redis result is orphaned, a new attempt is reserved.

The worker verifies the checked-out commit, stages a unique Qdrant generation, and preserves existing completeness checks and immutable generation publication. Before writing `completed`, it verifies the published generation ID, source commit, index configuration signature, and chunk count from Qdrant. A function returning without that verified result cannot produce successful job status.

Sessions joining an active job store the same job ID and resolve the same completed generation on later reads. S3 publication remains optional; its existing error handling keeps a valid Qdrant generation usable and allows hydration fallback. Destructive automatic generation cleanup remains disabled. Explicit reindex remains a separate identity intent, but chunk and embedding reuse from a compatible prior generation is retained.

## 6. Git revision normalization and storage identity

`RepoFetcher.resolve_remote_revision` now resolves explicit references without cloning. Branches use their remote ref SHA; lightweight tags use the tag ref SHA; annotated tags use the peeled `^{}` commit SHA; default branches use the commit advertised for `HEAD`; commit URLs retain the exact SHA. An unresolved reference is rejected at the API repository boundary rather than assigned an unstable branch-only job identity.

The worker fetches and checks out the resolved SHA, then verifies `git rev-parse HEAD` against it before indexing. A branch movement after resolution cannot change the commit represented by the job.

The repository storage key is canonicalized to `github:<owner>/<repo>`, stable across revisions. The job identity separately includes the exact commit. Qdrant generation payload, S3 artifact key and manifest, incremental indexing, and retrieval-cache identity continue to carry or key by the commit and generation. This stable repository key preserves incremental history across commits and makes annotated-tag and commit URLs for the same commit converge. Existing snapshots written with the older `@<commit>` and `@<reference-label>` repository keys are checked as transition fallbacks; newly published generations use the stable key.

## 7. Code replaced, consolidated, and removed

### Replaced or consolidated

- `create_or_reset_repository` now resolves the commit and compatible snapshot, allocates a session reference, and leaves job ownership to one submission path. It no longer creates a queued shared job.
- `submit_indexing_job` now calls the atomic create-or-join operation and schedules only the owner. Local active-job state is execution bookkeeping, not shared status authority.
- `_record_job_state` now performs owner-token-checked updates. `get_job_status` and `_sync_session_from_redis` read by job ID only.
- `_index_repository` now starts, renews, and completes using the authoritative owner token. It no longer acquires or checks an independent lease.
- `RepoFetcher` now supports exact expected-commit checkout, and the worker passes the commit resolved at request time.

### Removed

- Pre-reservation queued job publication in `create_or_reset_repository`.
- Remote-dead-worker detection based on replica-local maps, process IDs, heartbeat timestamps, and missing reservation or lease data (`_is_remote_job_active`).
- Redis job status mirrors keyed by repository, job ID, and reservation identity.
- The old reservation API and reservation key helper.
- The separate Redis lease acquisition, renewal, release, and owner lookup API and lease key.
- Duplicate worker heartbeat/lease status writes and lease release during shutdown.
- Unused local process-instance ownership identity.

No fallback flag keeps the old job lifecycle active. Session state, local futures, task scale-in protection, Qdrant generations, S3 artifacts, temporary sessions, and performance-cache behavior remain in their existing roles.

## 8. Deterministic regression coverage added or updated

- The Redis 7.4.8 integration test pauses the owner after atomic reservation and before executor submission using an `APP_ENV=test` filesystem gate. It submits through a second API process, polls repository and job status while queued, checks that owner token, status, and `updated_at` are unchanged by polling, then releases the owner and verifies one embedding execution, one ready Qdrant generation, and one S3 artifact pair. Both sessions then query through their respective API processes and the completed events resolve the same generation.
- That integration fixture indexes through an annotated tag, then reopens the same revision through its commit SHA URL and checks that the completed generation is reused without another embedding pass.
- Real Redis 7.4.8 owner tests cover create/join, wrong-token mutation rejection, expiration recovery, and rejection of an old owner's terminal update. Renewal mutations while queued and while indexing advance the authoritative expiration with the current owner token.
- A legacy snapshot regression seeds a complete generation under `github:example/sample-repo@main`, then verifies a canonical-key request reuses that exact generation without another embedding pass. Existing revision-isolation, incremental reuse, and manifest fallback tests also pass.
- Local Git fixtures cover default and explicit branch references, lightweight and annotated tags, commit URLs, tag/commit SHA equivalence, and movement of a branch after resolution followed by checkout of the original pinned commit.
- The Git pinning suite passes with global Git configuration disabled; fixture author/committer identity is supplied explicitly for commits and annotated tags.
- Linux reproduction identified the prior CI failure: the bare test remote was initialized with Git's Linux default `HEAD` at `refs/heads/master`, then only `main` was pushed. Because `master` remained unborn, `git ls-remote --symref <remote> HEAD` returned no commit SHA. The URL with no explicit branch (`https://github.com/example/project`) therefore resolved to `None`; explicit `main`, lightweight tag, annotated tag, and commit SHA references resolved correctly. This was a fixture setup defect, not a production resolver defect. The fixture now points bare `HEAD` at `refs/heads/main` after pushing, and the assertion reports each ref URL alongside its resolved SHA.
- Existing direct `index_repository` callers now pass through the same reservation path before execution. Existing cross-replica, incremental, outage, S3, immutable-generation, and session tests remain in place with assertions updated for the new lifecycle.

The exact reservation-to-worker-start race ran against real Redis 7.4.8 through two independent API processes. No test in the Redis integration class was skipped.

## 9. Validation results

| Check | Result |
| --- | --- |
| Python compile check (`server/src`, `server/server_app.py`, `server/tests`) | Passed in `cc` |
| Full backend test suite (`server/tests`) | Passed: 156 passed, 23 subtests passed; no failures or skips; 17 warnings |
| CI-equivalent `python -m unittest discover -s tests -v` with global Git config disabled | Passed: 156 tests, `OK` |
| Real Redis 7.4.8 integration suite | Passed: 4 passed, 0 skipped |
| Git revision pinning suite in Linux Docker with global Git config disabled | Passed: 3 passed; default-branch fixture reproduced before the fix and passed after explicit remote `HEAD` setup |
| Deterministic two-process pause-and-join race | Passed: queued polling did not mutate authoritative job fields; one embedding execution, one ready Qdrant generation, two S3 objects; both sessions queried the same generation |
| Ownership expiration, stale-owner fencing, and renewal | Passed against real Redis 7.4.8; expiry recovery and stale mutation rejection passed, and queued/indexing renewal advanced expiry |
| Canonical repository key, commit isolation, incremental reuse, legacy snapshot | Passed: revision/config/repository identities remain isolated; incremental reuse tests passed; legacy-key snapshot was reused without re-embedding |
| Frontend tests | Not applicable; frontend behavior and API response shape were not changed |
| CPU production image build | Passed with `SERVICE=cpu`, `scripts/build.sh`, `linux/amd64`; local image `code-compass-cpu:phase6d-validation`, ID `sha256:9ea24f36204583300648c585cbc0bfedb45298c10433ffa2f622233aa4ec193f` |
| CPU container runtime imports and dependencies | Passed: server and indexing module imports passed; `pip check` reported no broken requirements |
| Deployment contract tests | Passed: 20 passed |
| Existing CPU container smoke test | Passed: image hygiene, health, auth, and graceful shutdown. Docker used amd64 emulation on the arm64 host and printed the expected platform warning |
| Terraform format/validate | Not applicable; no infrastructure files changed |
| Production checks or deployment | Not performed, as required |

The full suite used `/opt/homebrew/Caskroom/miniconda/base/envs/cc/bin/python`. The real Redis integration suite exercised Redis 7.4.8 Lua behavior; the CPU image was built locally and not published. The image targets `linux/amd64` and ran on Docker Desktop's `arm64` host through emulation. No AWS, production Redis/Qdrant/S3, Terraform apply, or registry operation occurred.

## 10. Limitations

- Redis eviction, restart, or unavailability can still permit duplicate computation. Coordination is at-least-once, not exactly-once. Immutable generation IDs continue to isolate concurrent or stale publication.
- Ownership expires after 90 seconds unless the owner renews it through progress or worker activity. Recovery begins only when a later submission observes expiration; no recovery service or queue was added.
- A worker whose ownership expires may finish some local computation. It cannot update the newer authoritative job. Its unique Qdrant generation cannot overwrite another worker's generation, and automatic destructive cleanup stays disabled.
- The CPU smoke run used mocked Qdrant and inference services, as defined by the existing smoke script; it verifies container packaging, startup, health, auth, and shutdown rather than repository indexing against live services.

## 11. Minimal deployment and live two-task retest procedure

This report authorizes no deployment. After code review and local validation:

1. Build and publish through the repository's normal reviewed release path. Keep ECS at one task and autoscaling disabled during deployment.
2. Verify the deployed immutable image digest, task health, ALB target health, `/api/health`, and protected capacity metrics. Confirm there is no queued or active job.
3. Scale the service to exactly two healthy tasks only for the indexing retest. Use two independent sessions and submit the same annotated tag and commit URL (or same exact commit) concurrently with explicit reindex intent.
4. Confirm both submissions return one job ID; task logs show one owner and one joiner; both sessions poll queued/running without changing job state; one worker performs indexing; Qdrant has one new complete generation; and one S3 bundle/manifest pair appears when artifact storage is healthy.
5. Poll from each session until both resolve the same generation, then query through each session and confirm sources reference that generation. If any gate fails, stop without a performance benchmark or three-task run.
6. Restore the service to one healthy task with autoscaling disabled. Preserve prior generations and artifacts.

## 12. Implementation summary

The refactor adds one atomic create-or-join job operation, one owner-fenced mutation operation, exact Git SHA checkout, legacy snapshot-key lookup, and deterministic race/reference regression coverage. It removes the independent reservation and worker-lease coordination and the process-local abandoned-job decision path.

**Net change:** 8 implementation/test files modified, plus this report, with 846 added and 937 removed lines in the code/test diff before the final test-fixture portability adjustment. Validation added focused ownership, pause-and-join query, and legacy-key regression assertions; the key implementation reduction is from multiple mutable job authorities to one authoritative Redis record.
