# Code Compass — Phase 7 Live Incremental Indexing Validation

- **Date:** 2026-12-11 (America/Phoenix; AWS records in UTC)
- **Region:** `us-east-2`
- **Conclusion:** **PASS.** The deployed application performed a full index for the fixture’s initial commit, then selected incremental indexing for its changed branch with `reindex=false`. It reused four compatible chunk embeddings, embedded four changed or added chunks, retained the first immutable generation, and published a valid second Qdrant/S3 snapshot. Both pinned commits reopened without creating a job and returned cited answers from the corresponding source revision.
- **Scope:** A small disposable public fixture only. Application code, architecture, ECS capacity, autoscaling, model, Redis, and Qdrant cleanup settings were not changed.

## 1. Starting infrastructure state

The read-only preflight confirmed:

- ECS task definition `code-compass-prod-api:8`; desired/running/pending `1/1/0`; task `38c7e5439e7b481f96f8bf8b5cfa65fb` healthy on CPU digest `sha256:bf22f0396dfba28de87750d13cd1c6f408fc4fa34c738262911847a1b5e132d1`.
- No ECS scalable target or policy; autoscaling disabled.
- ALB had one healthy target; CloudFront was `Deployed` and `/api/health` returned HTTP 200.
- Protected runtime metrics showed zero active indexing jobs and zero active or queued application work.
- SageMaker was `InService` at one replica with its existing `SageMakerVariantInvocationsPerInstance` policy at target 120.
- Redis was running as `t4g.micro` on pinned AMI `ami-03f70ffa1f60a3d93`.
- S3 index artifacts were enabled; Terraform configuration kept Qdrant automatic cleanup disabled.
- Qdrant collection `code_compass_qwen3_embedding_0_6b_last_token_cache_v2` was green at 56,663 points before indexing, with the existing 180,000-point configured cap. The fixture had no existing points or S3 artifacts.

## 2. Fixture and controlled changes

A new empty public repository, [DevelopedBy-Siva/code-compass-phase7-incremental-fixture-20261211](https://github.com/DevelopedBy-Siva/code-compass-phase7-incremental-fixture-20261211), was created for this validation. The existing [fixture script](../server/evals/fixtures/create_incremental_fixture.sh) generated both commits in an isolated directory under `/private/tmp`; the main Code Compass repository was not used to create indexing changes.

| Revision | Commit | Contents/change |
|---|---|---|
| Initial | `55c383fce716049ee8886fef70e0cecf89623ef6` | `README.md`, `app/auth.py`, `app/legacy_helper.py`, `app/storage.py` |
| Updated | `c6a3c1067bfb809e0ba28e08a9d124de97043a41` | Modified `app/auth.py` to use `hmac.compare_digest`; added `app/rate_limit.py` with `SlidingLimiter(max_requests=60)`; deleted `app/legacy_helper.py`; `README.md` and `app/storage.py` unchanged |

The supplied fixture supports the add/modify/delete case; its script does not include a rename, so no rename was introduced. The pushed `main` branch tip matched the updated commit SHA.

## 3. Initial full indexing

The exact initial commit URL was submitted with `reindex=false`. The application selected `indexing_mode=full`, returned HTTP 200, and completed job `9613b661-65d4-4f4b-aa50-78a9157085e7` on task `38c7e5439e7b481f96f8bf8b5cfa65fb`.

- Source revision: `55c383fce716049ee8886fef70e0cecf89623ef6`
- Files discovered/processed: **4**
- Chunks discovered and embedded: **7 / 7**
- Files reused/deleted: **0 / 0**; chunks reused: **0**
- Worker timing from task logs: embedding **0.09 s**, total indexing **0.78 s**
- API submission-to-terminal wall time, including request/poll overhead: **1.51 s**
- Qdrant generation: `e9144c84-e836-47f0-9254-169b717e6bc7`, `cache_ready=true`, **7 points**
- S3: one bundle and one manifest. The manifest identifies the same commit, generation, and 7 chunks; SHA-256 of the downloaded bundle matched the manifest.

A live cited query asked where `verify_api_token` is implemented and how it checks tokens. It returned HTTP 200 and cited `app/auth.py:1-3`; the answer matched the initial commit’s `bool(provided) and provided == expected` implementation.

## 4. Incremental update

After pushing the updated commit, the live `main` branch URL was submitted with `reindex=false`. The API resolved the exact second SHA, returned `indexing_mode=incremental`, and completed job `4aeac47b-3b36-4c27-9db8-0cd93dc8443f` on the single healthy task.

- Source and target revision: `c6a3c1067bfb809e0ba28e08a9d124de97043a41`
- Files reused: **2** (`README.md`, `app/storage.py`)
- Files parsed: **2** (`app/auth.py`, `app/rate_limit.py`)
- Files deleted: **1** (`app/legacy_helper.py`)
- Final file and chunk counts: **4 files, 8 chunks**
- Chunks reused: **4**; chunks newly embedded: **4**
- Embedding reuse: **4/8 = 50%** of the new generation’s chunks. The other four chunks were embedded.
- Worker timing from task logs: embedding **0.08 s**, total indexing **1.23 s**
- API submission-to-terminal wall time, including request/poll overhead: **2.82 s**
- New generation: `bb106a8c-cae7-4e18-8806-ec8fc564e532`, `cache_ready=true`, **8 points**
- S3: one new bundle and manifest for the second commit and generation. Its bundle SHA-256 matched the manifest. Both the initial and updated artifact pairs remain present.

The worker’s `chunks_reused=4` is corroborated by four points whose content hashes and vectors are identical across generations: the README chunk, two storage chunks, and the unchanged `auth.py` module overview. The changed auth implementation and added rate limiter account for the four newly embedded chunks. The new generation contains `app/auth.py`, `app/rate_limit.py`, `app/storage.py`, and `README.md`; it contains zero points for `app/legacy_helper.py` and zero `legacy_checksum` text.

This is a measured reduction of four chunk embeddings, or 50% of the second generation’s 8 chunks, compared with embedding every chunk in that generation. The full initial commit and incremental second commit are different workloads. The logged durations are reported as measured and do **not** establish an incremental speedup over a full rebuild of the second commit; no such rebuild comparison was run.

## 5. Snapshot reuse and cited queries

Both commits were reopened in separate sessions with `reindex=false` after the incremental update:

| Pinned source | Returned state | Job | Generation |
|---|---|---|---|
| Initial `55c383f…` | `indexed`, `cache_hit=true`, `indexing_mode=reused`, exact initial source SHA | None | `e9144c84-e836-47f0-9254-169b717e6bc7` |
| Updated `c6a3c10…` | `indexed`, `cache_hit=true`, `indexing_mode=reused`, exact updated source SHA | None | `bb106a8c-cae7-4e18-8806-ec8fc564e532` |

The pinned initial-commit query cited `app/auth.py` and described the exact string comparison. The updated-commit query cited `app/auth.py:4-8` for `hmac.compare_digest` and `app/rate_limit.py:1-5` for the default cap of 60. The returned query payloads include the matching `source_revision` and generation IDs. The deleted `legacy_helper.py` is absent from the updated generation; the initial generation and its artifact pair remain intact.

Qdrant increased from 56,663 to **56,678** points, a delta of 15 matching the two fixture generations (7 + 8). No previous generations were deleted. S3 contains exactly four fixture objects: two bundle/manifest pairs, with both checksums verified. No unrelated repository was submitted or intentionally changed.

## 6. Costs and limitations

The three cited generation queries used 2,991 input and 694 output tokens. At the listed [Amazon Bedrock Qwen3 Coder 30B A3B rates](https://aws.amazon.com/bedrock/pricing/) ($0.1545 per million input tokens and $0.618 per million output tokens), estimated generation cost is **$0.0009**. No additional ECS task or SageMaker replica was started; embedding calls used the existing SageMaker endpoint. S3 received four small objects totaling 12,616 bytes. S3 request/storage, shared Redis/SageMaker/ECS baseline time, data transfer, discounts, and final billing adjustments are not itemized.

This focused fixture has only 7 initial and 8 updated chunks. It demonstrates measurable reuse and correctness for the tested add/modify/delete case, but it does not estimate behavior for large repositories, establish full-rebuild time for the updated commit, or evaluate retrieval quality beyond the cited correctness questions.

## 7. Final infrastructure state

Final read-only verification at 07:15:25 UTC confirmed ECS desired/running/pending `1/1/0` on task definition `:8` and the expected digest; one healthy ALB target; CloudFront `Deployed` with `/api/health` HTTP 200; protected metrics HTTP 200 with zero active jobs and zero active/queued work; no ECS autoscaling target or policy; SageMaker `InService` with one replica and its existing policy; Redis running unchanged as `t4g.micro` on the pinned AMI; S3 artifacts enabled; and Qdrant cleanup disabled. The Qdrant collection remained green with both fixture generations ready. No infrastructure changes were made during Phase 7.

## Raw evidence

- [Live infrastructure preflight](../server/evals/results/phase7_preflight.json), [pre-index Qdrant capacity and point count](../server/evals/results/phase7_qdrant_pre_index.json)
- [Fixture repository and commit history](../server/evals/results/phase7_fixture_git.json)
- [Initial submission, job lifecycle, and cited query](../server/evals/results/phase7_initial_index.json), [initial task logs](../server/evals/results/phase7_initial_task_logs.json), [initial Qdrant/S3 audit](../server/evals/results/phase7_initial_index_audit.json), [initial manifest](../server/evals/results/phase7_initial_manifest.json)
- [Incremental submission and job lifecycle](../server/evals/results/phase7_incremental_index.json), [both-generation Qdrant/vector/S3 audit and worker logs](../server/evals/results/phase7_generation_s3_audit.json), [incremental manifest](../server/evals/results/phase7_incremental_manifest.json)
- [Pinned revision reopen and query records](../server/evals/results/phase7_snapshot_reuse_queries.json), [final infrastructure state](../server/evals/results/phase7_final_state.json), [cost estimate](../server/evals/results/phase7_cost_estimate.json)
