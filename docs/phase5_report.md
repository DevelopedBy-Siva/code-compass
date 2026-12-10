# Code Compass — Phase 5 Report: Stateless ECS, Temporary Redis Sessions, and S3 Lexical Index Artifacts

**Status**: Local implementation, multi-replica distributed tests, failure-injection tests, performance/parity benchmarks, UI updates, and Terraform preparation **complete**. No live AWS changes (`terraform apply` / `destroy`), container image publishes, SageMaker modifications, or production Qdrant writes were performed.

---

## 1. Application State Inventory

| State Element | Store / Location | Key / Naming Pattern | TTL / Retention | Bounds / Limits | Authoritative Owner |
| --- | --- | --- | --- | --- | --- |
| Temporary session metadata (`repos`, `active_repo_id`, timestamps) | Redis (`t4g.micro`, 256 MB, `allkeys-lru`) | `{prefix}:sess:{sha256(session_id)}` | Sliding `3600s`, hard cap `86400s` | Bounded repo map per session (`<=1MB` Redis value limit) | Redis (`WATCH`/`MULTI`/`EXEC` CAS) |
| Temporary conversation history & dedup IDs | Redis | `{prefix}:conv:{sha256(session_id)}:{repo_id}` | Sliding `3600s`, hard cap `86400s` | Latest `10` completed turns, max `24,000` chars, last `32` `request_id`s | Redis (`WATCH`/`MULTI`/`EXEC` CAS) |
| Indexing job state (by repo & direct job polling) | Redis | `{prefix}:job:{repo_hash}` & `{prefix}:job:id:{job_id}` | `3600s` (`REDIS_JOB_TTL_SECONDS`) | Single active job per repo key; `<=1MB` | Redis (updated by active worker) |
| Distributed single-repo indexing lease | Redis | `{prefix}:lease:{repo_hash}` | `180s` renewed atomically by Lua | Ownership fenced by UUID owner token | Redis (`SET NX EX` + Lua renew/release) |
| Shared sliding-window rate limits | Redis + local fallback | `{prefix}:rl:{bucket}:{client_or_session}:{window}` | `130s` (2 windows + 10s) | Atomic Lua sliding counter; local `/3` divisor during Redis outage | Redis + per-task semaphores |
| Ephemeral performance caches (`qemb`, `ret`, `repometa`, `repoepoch`) | Redis | `{prefix}:qemb:*`, `ret:*`, `repometa:*`, `repoepoch:*` | `86400s` / `1800s` / `3600s` | `1,048,576 B` max entry; generation-scoped keys; fail-open | Redis (reconstructible) |
| Completed repository snapshots & vectors | Qdrant Cloud | `code_compass_*` collection (`uuid5(NAMESPACE_URL, "{repo}:{gen}:{idx}:{chunk_hash}")`) | Latest `2` ready generations per repo | `900,000` collection points soft guard (`QDRANT_MAX_COLLECTION_POINTS`) | Qdrant Cloud (authoritative) |
| Prebuilt CPU lexical index artifacts (`ccidx-v1`) | S3 (optional, private) | `{prefix}/{repo_hash}/{commit}/{gen}/ccidx-v1/{cfg_sig}/(bundle.zip\|manifest.json)` | Lifecycle `30d`, abort multipart `1d` | Max `128 MiB` compressed (`S3_MAX_ARTIFACT_BYTES`), `512 MiB` uncompressed | S3 (`If-None-Match: *` immutable) |
| Local hydrated BM25, path index, chunk maps | ECS task memory (`LocalIndexRegistry`) | Tuple `(repository_key, cache_generation)` | LRU eviction while unpinned | `2 GiB` (`LOCAL_INDEX_MAX_BYTES`), `16` snapshots (`LOCAL_INDEX_MAX_REPOS`), `2` concurrent hydrations | ECS process RAM (ephemeral, singleflight) |
| Git bare/work checkout clones & active job futures | ECS ephemeral disk / RAM | `REPO_CACHE_DIR` | Cleared/reset on task restart | Bounded by `MAX_REPO_FILES=25000`, `MAX_REPO_TOTAL_BYTES=250MB`, `MAX_CONCURRENT_INDEX_JOBS=2` | ECS task (retryable if interrupted) |
| Browser session identifier & active UI state | Browser `localStorage` | `code_compass_session_id` (and active URL/repo view) | Until cleared or explicit recovery | 256-bit hex (`crypto.getRandomValues`, 64 hex chars) | Vercel / React client |

---

## 2. Final Architecture and Data Ownership

- **Vercel Frontend (`ui/`)**: Issues 256-bit cryptographically random session tokens via `crypto.getRandomValues`, passes `X-Session-Id` through `ui/api/proxy.js` (which injects `X-Proxy-Secret` and pipes SSE without buffering), attaches per-query `request_id`, renders **New Chat** (`POST /api/session/reset`), restores history (`GET /api/session/history`), and detects `404 session_expired` to prompt explicit repository reconnection.
- **Stateless ECS Replicas (`server/server_app.py`, `server/src/rag_system.py`)**: Keep only pinned/LRU ephemeral `LocalRepoSnapshot` entries and active streaming connections in memory. Every query/index/poll/reset/history request can hit any ECS replica without ALB sticky sessions.
- **Redis EC2 (`t4g.micro`, 256 MB, `no persistence`, `allkeys-lru`)**: Stores **only temporary session metadata, temporary bounded conversation turns, shared job status/leases, shared sliding rate limits, and fail-open query/retrieval caches**. Never stores source code, vectors, or permanent logs.
- **Qdrant Cloud**: Single source of truth for completed immutable repository snapshots scoped by `repository_key`, `branch`, `source_revision` (commit SHA), `index_config_signature`, and `cache_generation`.
- **Amazon S3 Artifact Bucket (Optional)**: Stores reconstructible CPU-side lexical retrieval structures (`ccidx-v1`) keyed by immutable generation and commit SHA so cold or newly scaled ECS tasks hydrate in milliseconds without scrolling Qdrant or re-tokenizing chunks. Remains outside the warm-query critical path and outside correctness dependencies.

**Execution Flow on Query**:
1. Enforce atomic shared Redis rate limit (or conservative `limit // 3` local cap on Redis outage) + per-replica `_QUERY_SEMAPHORE(16)`.
2. Sync session state & active repository snapshot `(repository_key, source_revision, cache_generation)` from Redis (`sess:` + `conv:`); fail explicitly (`404 session_expired` / `503 session_store_unavailable`) if missing/unreachable.
3. Check Redis shared retrieval cache (`ret:`); verify citation completeness (`_is_usable_cached_retrieval`) — if complete, skip local hydration completely.
4. On retrieval cache miss, pin `(repository_key, cache_generation)` in `LocalIndexRegistry`; on local miss, acquire singleflight per-snapshot lock + global hydration `BoundedSemaphore(2)`: attempt validated `S3IndexArtifactStore.load_artifact(...)`, falling back transparently to `QdrantVectorStore.get_repository_chunks(...)` + CPU tokenization/BM25/path build if S3 is disabled, missing, corrupt, or incompatible.
5. Run hybrid search (`FastBM25Index` + Qdrant dense search + `_RepoPathIndex`) -> SageMaker Qwen3-Reranker -> Bedrock streaming generation.
6. Only upon finalized non-cancelled completion, atomically CAS-append `{request_id, user, assistant}` into Redis `conv:` (no per-token Redis writes).

---

## 3. Redis Temporary Session Implementation

Implemented in [redis_cache.py](file:///Users/sivasanker/Code/code-compass/server/src/redis_cache.py) and [server_app.py](file:///Users/sivasanker/Code/code-compass/server/server_app.py):
- **Namespaces**: `{prefix}:sess:`, `conv:`, `job:`, `job:id:`, `rl:`, `lease:`, `qemb:`, `ret:`, `repometa:`, `repoepoch:`.
- **TTLs & Bounds**:
  - Sliding inactivity TTL: `REDIS_SESSION_TTL_SECONDS=3600`.
  - Absolute lifetime cap: `REDIS_SESSION_MAX_LIFETIME_SECONDS=86400` (`_effective_session_ttl` clamps `EX` to remaining `hard_expires_at - now`).
  - History budget: max `10` turns (`CONVERSATION_MAX_TURNS=10`) and `24,000` chars (`CONVERSATION_MAX_CHARS=24000`).
- **Concurrency & Idempotency**: `mutate_session` and `_mutate_json_cas` use Redis `WATCH`/`MULTI`/`EXEC` with up to 12 exponential backoff retries and `request_id` deduplication (`processed_request_ids`) so parallel queries or duplicate client retries neither corrupt nor duplicate turns.
- **Explicit Separation of Semantics**: Performance caches (`qemb:`, `ret:`) remain fail-open; session/conversation state explicitly raises `RedisUnavailableError` -> HTTP `503 session_store_unavailable` or SSE error code `session_store_unavailable`, while Redis eviction returns HTTP `404` / SSE `session_expired`.
- **Privacy**: Removed raw question/rewrite strings from application logs ([server_app.py](file:///Users/sivasanker/Code/code-compass/server/server_app.py), [rag_system.py](file:///Users/sivasanker/Code/code-compass/server/src/rag_system.py)); verified with canary strings in distributed logs.

---

## 4. Safe Snapshot Publication Protocol

Implemented in [vector_store.py](file:///Users/sivasanker/Code/code-compass/server/src/vector_store.py) and [rag_system.py](file:///Users/sivasanker/Code/code-compass/server/src/rag_system.py):
1. Resolve remote branch head to exact commit SHA (`source_revision`) via `RepoFetcher.resolve_remote_revision`.
2. Reuse an existing compatible ready snapshot (`source_revision` + `index_config_signature`) if present without re-indexing.
3. Acquire best-effort Redis indexing lease (`SET NX EX 180`), renewed periodically via Lua (`_LUA_RENEW_LEASE`) and released via ownership-checked Lua (`_LUA_RELEASE_LEASE`); if lease fails due to Redis outage or stale worker, generation isolation still preserves Qdrant integrity.
4. Compute unchanged chunk embeddings from the previous ready generation via `get_vectors_by_ids`; embed only changed chunks.
5. Stage new chunks into Qdrant using deterministic generation-scoped IDs (`uuid5(NAMESPACE_URL, f"{repository_key}:{cache_generation}:{idx}:{chunk_hash}")`) with `active=False` and `status="staging"`.
6. Verify staged count (`count(exact=True)`) matches `expected_count` **before** promoting payload fields (`active=True`, `status="ready"`), then re-verify ready count post-promotion. Failures refuse activation, leaving prior snapshots untouched.
7. Prune older generations ONLY beyond `retain_previous_generations = qdrant_retain_generations - 1` (`default retain_generations = 2`) and NEVER delete any generation listed in `protected_generations` (actively referenced by live Redis/local sessions). Warn explicitly if `QDRANT_MAX_COLLECTION_POINTS` (`900,000`) threshold is approached.

---

## 5. S3 Artifact Format (`ccidx-v1`) and Serialization Implementation

Implemented in [artifact_store.py](file:///Users/sivasanker/Code/code-compass/server/src/artifact_store.py), [hybrid_search.py](file:///Users/sivasanker/Code/code-compass/server/src/hybrid_search.py), and [path_index.py](file:///Users/sivasanker/Code/code-compass/server/src/path_index.py):
- **Archive Structure (`bundle.zip`, `ZIP_DEFLATED`, `compresslevel=3`)**:
  - `doc_norm.npy`, `idf.npy`, `indptr.npy`, `doc_ids.npy`, `tfs.npy`: NumPy CSR representation of `FastBM25Index`, serialized and deserialized strictly with `np.save(..., allow_pickle=False)` and `np.load(..., allow_pickle=False)`.
  - `bm25_meta.json`: `k1`, `b`, `epsilon`, `corpus_size`, `avgdl`.
  - `vocab.json`: Ordered token vocabulary aligned with CSR `indptr` rows.
  - `path_index.json`: Precomputed compact arrays for `_RepoPathIndex` (`files` tuples + `chunk_file_path_lower`, symbol/signature/text flags).
  - `chunks.json`: Columnar chunk store (`id`, `file_path`, `language`, `symbol_name`, `symbol_type`, `line_start`, `line_end`, `signature`, `content`, `searchable_text`, `file_hash`, `chunk_hash`, `metadata_json`) eliminating repeated dict key overhead before deflate.
- **No Sensitive/Prohibited Content**: No embedding vectors, no credentials, no Redis sessions, no conversations.
- **Two-Phase Immutable Publication**:
  1. Write `bundle.zip` via `PutObject(..., IfNoneMatch="*")`.
  2. Write `manifest.json` LAST via `PutObject(..., IfNoneMatch="*")` recording `format_version`, `retrieval_config_signature`, `repository_key`, `branch`, `source_revision`, `cache_generation`, `index_config_signature`, `chunking_config_version`, `embedding_model_id`, `embedding_model_revision`, `chunk_count`, `vocab_size`, `bundle_sha256`, and compressed/uncompressed byte sizes.
- **Reader Verification & Fallback**: Readers fetch `manifest.json` first (so incomplete `bundle.zip` uploads are invisible), validate exact identity/config compatibility, enforce compressed (`128 MiB`) and uncompressed (`512 MiB`) size bounds, verify full SHA-256 of `bundle.zip`, require exact ZIP entry set matching, load `.npy` without pickle, and fail open to Qdrant hydration on any error or tamper.

---

## 6. Cold Hydration Profiling Report

Measured via [benchmark_hydration_and_artifacts.py](file:///Users/sivasanker/Code/code-compass/server/evals/benchmark_hydration_and_artifacts.py) (saved in [phase5_hydration_and_artifacts.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase5_hydration_and_artifacts.json)) and [run_phase5_benchmarks.py](file:///Users/sivasanker/Code/code-compass/server/evals/run_phase5_benchmarks.py) (saved in [phase5_performance_and_parity.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase5_performance_and_parity.json)). *(Phase E client-side WAN Qdrant Cloud measurements from [phase_e_retrieval_quality_20261210T075723Z.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase_e_retrieval_quality_20261210T075723Z.json) are included for reference and explicitly distinguished from local HTTP emulator runs.)*

| Repository / Scale | Chunks | Phase E WAN Qdrant Total (ms) | Local HTTP Qdrant Scroll (ms) | Path Index (ms) | Tokenize (ms) | BM25 Build (ms) | Local HTTP Hydration Total (ms) | Peak Traced RAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MarkupSafe** (real extracted AST) | 59 | — | 107.80 | 1.60 | 11.99 | 10.91 | 132.30 | 1.12 |
| **Documenso scale** | 13,878 | 12,716.67 | 2,079.82 | 414.12 | 3,944.67 | 1,007.69 | 7,446.30 | 218.82 |
| **FastAPI scale** | 19,375 | 11,133.92 | 3,387.76 | 540.72 | 5,430.74 | 800.00 | 10,159.22 | 304.89 |
| **Django scale** | 42,535 | 27,248.30 | 13,614.22 | 1,245.48 | 12,129.86 | 2,861.01 | 29,850.57 | 658.74 |

**Key Bottleneck Finding**: Source-code tokenization (`~41–54%` of local hydration time), paginated Qdrant scroll/decoding (`~28–46%`), and Python BM25 posting dict assembly (`~10–14%`) dominate cold startup and allocate high peak memory (`658.74 MB` traced on Django-scale) because tokenization builds millions of ephemeral Python string/dict postings before settling.

---

## 7. Artifact Loading and Serialization Benchmarks

### Format Prototype Comparison (Django-scale: 42,535 chunks, 15,805 vocab, 2,253,711 postings)

From [phase5_hydration_and_artifacts.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase5_hydration_and_artifacts.json):

| Format | Uncompressed (MB) | Compressed (MB) | Ratio | Serialize (ms) | Deserialize (ms) | Peak RAM (MB) | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `json_gzip_6` | 106.185 | 14.120 | 7.52x | 1,677.47 | 2,750.80 | 496.36 | Rejected (4.5x slower deserialize, 2.5x RAM) |
| `bundle_npz_zlib3` (`ccidx-v1`) | 95.017 | 13.319 | 7.13x | 769.92 | 721.59 | 194.15 | **Selected** (smallest safe bundle, fast decode, low RAM) |
| `bundle_npz_zlib1` | 95.017 | 13.612 | 6.98x | 588.46 | 619.27 | 194.32 | Viable alternative (-0.29 MB tradeoff) |
| `bundle_npz_stored_zlib3` | 95.017 | 27.964 | 3.40x | 617.85 | 712.76 | 194.09 | Rejected (2.1x larger S3 transfer) |

### End-to-End Local HTTP S3 `ccidx-v1` vs Local HTTP Qdrant Cold Load

From [phase5_performance_and_parity.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase5_performance_and_parity.json) (localhost HTTP S3 & HTTP Qdrant emulators; excludes real AWS WAN/VPC RTT):

| Repo Scale | Chunks | HTTP Qdrant Hydration (ms) | HTTP S3 Cold Load (ms) | Cold-Load Speedup | Peak RAM Reduction | Artifact Compressed (MB) | Publish Overhead (`serialize + upload` ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MarkupSafe** | 59 | 132.30 | 10.87 | **12.17x** | 2.44x (1.12 -> 0.46 MB) | 0.0228 | 5.78 ms (`1.99 + 3.69`) |
| **Documenso scale** | 13,878 | 7,446.30 | 232.43 | **32.04x** | 2.99x (218.82 -> 73.25 MB) | 4.3925 | 278.04 ms (`259.20 + 14.62`) |
| **FastAPI scale** | 19,375 | 10,159.22 | 456.56 | **22.25x** | 3.37x (304.89 -> 90.45 MB) | 6.1442 | 388.32 ms (`363.71 + 18.53`) |
| **Django scale** | 42,535 | 29,850.57 | 719.25 | **41.50x** | 3.17x (658.74 -> 207.58 MB) | 13.3189 | 853.36 ms (`802.91 + 36.57`) |

All repo sizes comfortably beat the `2–3 second` and `>= 3x` cold-load improvement targets locally (`0.011s–0.719s`, `12.17x–41.50x`). Note that live AWS ECS-to-S3 loading in `us-east-2` will add S3 GET network RTT (~15–80 ms depending on payload size and S3 Gateway endpoint) while Qdrant Cloud WAN pagination over us-east-2 -> us-east-1 previously measured `11.1s–27.2s` in Phase E.

---

## 8 & 9. Multi-Replica Distributed & Failure-Injection Test Results

Executed via [test_distributed_phase5.py](file:///Users/sivasanker/Code/code-compass/server/tests/test_distributed_phase5.py) launching independent `uvicorn` OS subprocesses (`replica-a`, `replica-b`, `replica-c`, `replica-d`, `replica-rla`, `replica-rlb`) backed by pure-Python localhost TCP RESP2 Redis, HTTP Qdrant REST, HTTP S3 REST/XML, HTTP Inference, and local `git` bare/work repositories.

- **Distributed Suite Result**: `8/8` test groups **PASSED** (`147 passed, 23 subtests passed` in full backend suite `pytest -v`).
- **Scenario Coverage Matrix (all 28 Section 11 scenarios)**:
  - `#1, #2, #3` Cross-replica Q&A + conversation continuity (`A -> B`): **PASS** (`history_present=True`, 4 messages synced via Redis)
  - `#4` Session expiration & `New Chat` reset (`POST /api/session/reset`): **PASS** (clears `conv:`, keeps Qdrant index queryable)
  - `#5` Redis key eviction & full Redis restart: **PASS** (explicit `404 session_expired` + clean reconnect recovery)
  - `#6` Concurrent session updates across `A` and `B`: **PASS** (all 4 concurrent turns serialized cleanly via CAS)
  - `#7` Duplicate `request_id` retries: **PASS** (idempotent `processed_request_ids` prevents duplicate turns)
  - `#8, #9` Index on `A`, poll job + query from `B`: **PASS**
  - `#10, #11` Concurrent same-repo (`A` + `B`) and independent-repo indexing: **PASS**
  - `#12, #13` Interrupted indexing & stale worker lease fencing: **PASS** (Lua token check protects active lease; exited PID jobs recovered)
  - `#14, #15` Failed generation publication & previous snapshot preservation: **PASS** (injected Qdrant write failure on new commit keeps prior generation intact & queryable on `B`)
  - `#16` Incremental indexing & unchanged embedding reuse: **PASS** (single-file commit re-embedded only changed chunks, `<= 2` vectors)
  - `#17` S3 artifact creation & cross-replica loading: **PASS** (`B` loads via `S3 GET` without full Qdrant chunk scroll)
  - `#18, #19` Artifact tamper/checksum/compatibility/pickle rejection & Qdrant fallback: **PASS** (`corrupted bundle.zip` + wrong generation/config rejected cleanly, `allow_pickle=False` rejects object arrays, falls back to Qdrant)
  - `#20` Concurrent cold hydration deduplication: **PASS** (4 simultaneous queries on cold `replica-d` deduplicated to single fallback load)
  - `#21` Bounded `LocalIndexRegistry` LRU eviction & active pin protection: **PASS** (pinned snapshot immune to eviction while unpinned LRU evicted)
  - `#22` Replica termination & reconstruction (`replica-c`): **PASS**
  - `#23` Mid-stream SSE cancellation: **PASS** (partial output NOT committed to Redis)
  - `#24, #27` Redis outage, shared cross-replica rate limits & outage local fallback (`limit // 3`): **PASS** (`503 session_store_unavailable` + `429` enforced)
  - `#25` Qdrant outage: **PASS** (explicit failure without state corruption)
  - `#26` S3 outage: **PASS** (indexing & querying continue cleanly via Qdrant)
  - `#28` Graceful `SIGTERM` shutdown: **PASS** (replica exits cleanly with exit code `0`, drains streams, releases leases)

---

## 10. Performance Regression Report

Measured locally via [run_phase5_benchmarks.py](file:///Users/sivasanker/Code/code-compass/server/evals/run_phase5_benchmarks.py) (`N=60`–`500` samples over localhost emulators):

| Metric | Target | Measured Result | Delta / Status |
| --- | --- | --- | --- |
| Warm-cache retrieval latency (`answer_question` repeated hit) | `P50 < 10 ms` | **P50 `1.238 ms`**, P95 `1.380 ms` | **PASS** (localhost) |
| Redis session lookup (`get_session`) | `P95 < 5 ms` | P50 `0.093 ms`, **P95 `0.166 ms`** | **PASS** (adds ~`0.3–0.8 ms` AWS VPC RTT in prod -> stays well under 5 ms) |
| BM25 CSR vs original query latency (`Django` 42,535 chunks) | No material regression | Orig P50 `2.402 ms` / P95 `2.440 ms` -> CSR P50 `2.488 ms` / P95 `2.523 ms` | **PASS** (`+0.086 ms` P50, exact `0.0` score diff) |
| Warm uncached retrieval latency (baseline vs Phase 5) | `P50 regression <= 5%` | `8.894 ms` -> `9.111 ms` (P95 `10.184` -> `9.762 ms`) | **PASS** (`+0.217 ms`, **`+2.44%`**) |
| Warm streaming TTFT (baseline vs Phase 5, mocked Bedrock) | `P50 regression <= 5%` | `9.557 ms` -> `9.756 ms` (P95 `10.499` -> `10.640 ms`) | **PASS** (`+0.199 ms`, **`+2.08%`**) |
| Full indexing with S3 overhead (120-file / ~360-chunk repo) | Bounded overhead | Off `376.19 ms` vs On `373.76 ms` (Django publish `853.36 ms`) | **PASS** (<1s even for 42k chunks) |
| Incremental indexing with S3 (120-file repo, 2 modified files) | Clean completion | `435.47 ms` | **PASS** |

*Note*: Live AWS P95 numbers must be re-verified after single-task Phase 6 deployment because localhost TCP emulators exclude AWS VPC Redis RTT (~0.5 ms), Qdrant Cloud WAN RTT, S3 GET RTT, SageMaker GPU RTT, and Bedrock TTFT.

---

## 11. Retrieval Quality Verification

1. **Exact Numerical BM25 Parity (160 queries across 4 repo scales)**:
   - Across `markupsafe`, `documenso_scale`, `fastapi_scale`, and `django_scale` (`40` queries each), CSR BM25 reconstructed from `ccidx-v1` achieved **`max_score_abs_diff = 0.0`** and **`top10_exact_match_rate = 1.0` (100%)**.
2. **End-to-End 120-Query Multi-Module Retrieval Parity (Baseline vs Cold S3-Hydrated Phase 5)**:
   - Baseline (`S3=off`): `Hit@1 = 0.625`, `Hit@5 = 1.0`, `Hit@8 = 1.0`, `MRR@8 = 0.8083`.
   - Phase 5 (`S3=on`, cold replica hydrated from S3): `Hit@1 = 0.625`, `Hit@5 = 1.0`, `Hit@8 = 1.0`, `MRR@8 = 0.8083`, **`exact_top8_rank_agreement = 1.0` (100%)**.
3. **Pinned Live AWS 120-Question Reference Baseline (Preserved Unchanged)**:
   - [phase_e_retrieval_quality_20261210T075723Z.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase_e_retrieval_quality_20261210T075723Z.json): `hybrid_rerank` `Hit@1 = 0.6083`, `Hit@5 = 0.8250`, `Hit@8 = 0.8917`, `MRR@8 = 0.7024`. Because CSR BM25 scores and `_RepoPathIndex` arrays match `0.0` delta and all vectors/reranking in Qdrant + SageMaker are untouched, Phase 5 introduces zero numerical drift.

---

## 12. Memory and Storage Utilization Analysis

### EC2 `t4g.micro` Redis (`maxmemory = 256 MiB`, `allkeys-lru`, baseline overhead `~1.17 MiB`)
- Measured per-session footprint ([phase5_performance_and_parity.json](file:///Users/sivasanker/Code/code-compass/server/evals/results/phase5_performance_and_parity.json)):
  - `sess:` metadata (`311 B`) + 10-turn `conv:` (`3,339 B`) = **`3,650 B` (~3.6 KB)**; worst-case capped `24,000`-char conversation + metadata = **`~25 KB`**.
  - Even at worst-case `25 KB`/session, **1,000 simultaneous active sessions consume ~25 MB (<10% of 256 MB)**, leaving >220 MB for `ret:`, `qemb:`, `job:`, and `rl:` keys. `allkeys-lru` naturally evicts older performance caches while sliding/hard TTLs bound session lifetimes cleanly.

### ECS Fargate Task Memory (`8 GiB` RAM, `LocalIndexRegistry`)
- `LOCAL_INDEX_MAX_BYTES = 2,147,483,648` (`2 GiB`), `LOCAL_INDEX_MAX_REPOS = 16`, `MAX_CONCURRENT_HYDRATIONS = 2`.
- Using `ccidx-v1` instead of Qdrant+re-tokenization reduces cold-hydration traced peak spike on Django (`42,535` chunks) from `658.74 MB` -> `207.58 MB` (**3.17x lower**). Two concurrent large-repo hydrations consume ~`415 MB` spike vs `1.32 GB` previously, comfortably fitting inside 8 GB Fargate memory even under 2-way concurrency.

### Qdrant & S3 Storage
- **Qdrant (`retain_previous_generations = 2`)**: Keeps latest 2 ready generations per repo (~`2x` chunk footprint per repo temporarily during updates, with `protected_generations` shielding active queries); guarded by `QDRANT_MAX_COLLECTION_POINTS = 900,000`.
- **S3 (`ccidx-v1`)**: `0.023 MB` (MarkupSafe), `4.39 MB` (Documenso-scale), `6.14 MB` (FastAPI-scale), `13.32 MB` (Django-scale). At `30`-day lifecycle expiration and `~$0.023/GB-month`, 100 large repo generations consume ~1.3 GB (`~$0.03/month`).

---

## 13. Terraform Plan Summaries & Scaling Readiness

**Modified / Added Terraform Files**:
- Added [s3_artifacts.tf](file:///Users/sivasanker/Code/code-compass/infra/terraform/s3_artifacts.tf):
  - `aws_s3_bucket.index_artifacts[0]` (when `var.enable_s3_index_artifacts = true`, `code-compass-${var.environment}-index-artifacts-${local.account_id}`, `force_destroy = var.s3_artifact_force_destroy`)
  - `aws_s3_bucket_public_access_block.index_artifacts[0]` (all 4 blocks `true`)
  - `aws_s3_bucket_ownership_controls.index_artifacts[0]` (`BucketOwnerEnforced`)
  - `aws_s3_bucket_server_side_encryption_configuration.index_artifacts[0]` (`AES256` + bucket key)
  - `aws_s3_bucket_policy.index_artifacts[0]` (denies `aws:SecureTransport == "false"`)
  - `aws_s3_bucket_lifecycle_configuration.index_artifacts[0]` (aborts incomplete multipart uploads in `1` day; expires `${s3_index_prefix}/` objects after `30` days)
  - Optional `$0` `aws_vpc_endpoint.s3[0]` (`Gateway` endpoint attached to VPC route tables when `var.enable_s3_vpc_endpoint = true`, incurring `$0` NAT Gateway cost)
- Updated [iam.tf](file:///Users/sivasanker/Code/code-compass/infra/terraform/iam.tf):
  - `aws_iam_role_policy.ecs_task_s3_artifacts` (`count = var.enable_s3_index_artifacts ? 1 : 0`): least-privilege `s3:GetObject`, `s3:PutObject` scoped to `${bucket_arn}/${var.s3_index_prefix}/*` and `s3:ListBucket` conditioned on `s3:prefix`.
  - `aws_iam_role_policy.ecs_task_scale_in_protection` (`count = var.enable_ecs_scale_in_protection ? 1 : 0`): cluster-scoped `ecs:UpdateTaskProtection` / `ecs:GetTaskProtection`.
- Updated [ecs.tf](file:///Users/sivasanker/Code/code-compass/infra/terraform/ecs.tf), [variables.tf](file:///Users/sivasanker/Code/code-compass/infra/terraform/variables.tf), [outputs.tf](file:///Users/sivasanker/Code/code-compass/infra/terraform/outputs.tf), [terraform.tfvars.example](file:///Users/sivasanker/Code/code-compass/infra/terraform/terraform.tfvars.example):
  - Added Phase 5 env vars (`S3_INDEX_ARTIFACTS_ENABLED`, `S3_INDEX_BUCKET`, `S3_INDEX_PREFIX`, `QDRANT_RETAIN_GENERATIONS`, `ECS_SCALE_IN_PROTECTION_ENABLED`, `LOCAL_INDEX_MAX_BYTES`, `MAX_CONCURRENT_HYDRATIONS`).
  - Preserved default single-task deployment (`ecs_desired_count = 1`, `ecs_min_capacity = 1`, `ecs_max_capacity = 3`, `enable_ecs_multi_replica = false`, `enable_ecs_autoscaling = false`) and `ignore_changes = [desired_count]` so future ECS auto scaling retains count ownership without plan drift.
  - Preserved all SageMaker and Redis EC2 resources unchanged.

**Validation Status**:
- `terraform fmt -check -recursive infra/terraform`: **PASSED** (exit `0`).
- `terraform -chdir=infra/terraform validate`: **PASSED** (`Success! The configuration is valid.`).
- No `terraform apply` or `terraform destroy` was executed.

**Future ECS Scaling Metric Evaluation (Min 1, Max 3)**:
- **CPU utilization**: Weak sole signal for Code Compass because tasks block mostly on SageMaker/Bedrock I/O (`~2–5s` wait) while holding open SSE connections and only burst CPU during cold hydration.
- **Memory utilization**: Essential safety guardrail (especially `>75%`), since holding multiple large `LocalRepoSnapshot` indexes plus hydration spikes drives task RAM.
- **ALB `RequestCountPerTarget` & active SSE concurrency**: Best primary scaling signals alongside memory utilization, because streaming SSE concurrency and Qdrant/S3/SageMaker fan-out scale linearly with concurrent active requests rather than sustained CPU burn.

---

## 14. Security and Cost Analysis

### Security Controls Verified
1. **No Untrusted Deserialization**: `.npy` arrays use `allow_pickle=False`; test explicitly injected a pickled `dtype=object` NumPy payload and verified `ValueError` rejection.
2. **Integrity & Compatibility**: Two-phase S3 write hides partial bundles; `manifest.json` checks SHA-256, repository/commit/generation identity, config signature, and compressed/uncompressed bounds before loading.
3. **High-Entropy Session Isolation**: UI generates 256-bit `crypto.getRandomValues` hex session IDs; Redis stores `sha256(session_id)` keys (`sess:`, `conv:`) with bounded 1-hour sliding / 24-hour max TTLs and no persistence/S3/Qdrant/log exposure.
4. **Proxy Auth vs End-User Auth Limitation**: Vercel proxy authenticates the proxy hop (`X-Proxy-Secret`) rather than individual users. Cross-session isolation relies on unguessable 256-bit client session tokens; global rate limits (`RATE_LIMIT_GLOBAL_*`), per-session rate limits (`RATE_LIMIT_QUERY_PER_MINUTE`, `RATE_LIMIT_INDEX_PER_MINUTE`), local outage rate limits (`limit // 3`), and local concurrency semaphores (`16` query, `8` index) bound shared resource abuse.
5. **Private S3 Bucket**: Public access blocked, SSE-S3 AES256 enabled, TLS-only bucket policy enforced, and IAM scoped strictly to `${s3_index_prefix}/*` without `s3:DeleteObject` on the ECS runtime role.

### Cost Impact
- **Additional Fixed Infrastructure Cost**: **$0.00/month** (no NAT Gateway, no extra EC2, no new DB, optional `$0` S3 Gateway VPC Endpoint).
- **Variable S3 Cost**: `<$0.05/month` at typical indexed volume (`1–2 GB` across active repos with 30-day expiry).
- **Future Multi-Task ECS Cost (when enabled in Phase 6)**: Only scales ECS Fargate compute (`2 vCPU / 8 GB`) from `1` task (`~$0.097/hr`) up to `2–3` tasks (`~$0.19–$0.29/hr`) during load experiments.

---

## 15. Exact Migration, Deployment, and Rollback Instructions

*(Execute ONLY in Phase 6 after approving changes — do NOT run now.)*

### Stage 1: Single-Task Phase 5 Verification (`desired_count = 1`, `enable_ecs_multi_replica = false`)
1. Build and push the updated CPU Docker image to ECR (`infra/scripts` / GitHub Actions workflow) and update `cpu_image_uri` in `infra/terraform/terraform.tfvars`.
2. Enable S3 artifact bucket in `terraform.tfvars`:
   ```hcl
   enable_s3_index_artifacts      = true
   enable_s3_vpc_endpoint         = false # optional true if ECS uses private routes; both are $0 with public IGW
   enable_ecs_scale_in_protection = false
   ```
3. Inspect and apply Terraform plan: `terraform -chdir=infra/terraform plan` -> `terraform apply`.
4. Verify single ECS task starts, connects to EC2 Redis, Qdrant Cloud, and S3 bucket (`GET /api/health` -> `200`, index a repo, confirm `bundle.zip` + `manifest.json` appear under `index-artifacts/`), and run single-task smoke/benchmark scripts.

### Stage 2: Controlled 2-Task & 3-Task Validation (`enable_ecs_autoscaling = false`)
1. Set `enable_ecs_multi_replica = true`, `ecs_desired_count = 2` (then `3`), `enable_ecs_scale_in_protection = true` -> `terraform apply`.
2. Run cross-replica session continuity, cold S3 load latency, and concurrent indexing tests across live ECS tasks behind internal ALB.

### Stage 3: Enable ECS Auto Scaling (`min = 1`, `max = 3`)
1. Set `enable_ecs_autoscaling = true`, configure target tracking based on Stage 2 telemetry (`ALB RequestCountPerTarget` + memory threshold), and verify scale-out/scale-in preserves active indexing jobs cleanly.

### Rollback Procedure
- **Instant Feature-Flag Rollback (zero infra teardown)**: Set `S3_INDEX_ARTIFACTS_ENABLED=false` (or `enable_s3_index_artifacts = false`) and `ecs_desired_count = 1`, `enable_ecs_multi_replica = false`, `enable_ecs_autoscaling = false`; redeploy prior Phase 4 CPU image digest. Qdrant snapshots remain backward-compatible.
- **Bucket Teardown**: Because `aws_s3_bucket.index_artifacts` uses `force_destroy = true` and S3 holds only reconstructible artifacts, disabling `enable_s3_index_artifacts = false` + `terraform apply` cleanly removes the bucket without data loss.

---

## 16. Remaining Limitations and Blockers

1. **Local Emulator vs Live AWS Gap**: Multi-replica tests and benchmarks ran on macOS against pure-Python localhost TCP/HTTP emulators + mocked Bedrock; live AWS VPC Redis RTT, real S3 GET latency, Qdrant Cloud WAN pagination, real SageMaker A10G inference, and Bedrock TTFT must be verified in live single-task Phase 6.
2. **No End-User Authentication**: Public Vercel proxy delegates unauthenticated browser sessions using 256-bit `X-Session-Id` tokens; per-user quotas or tenant ACLs would require introducing real user authentication (intentionally out of scope here).
3. **Redis `t4g.micro` Single-Node Volatile Tradeoff**: Keeping no AOF/RDB persistence and `allkeys-lru` means a Redis restart or severe eviction expires active temporary sessions (`404 session_expired`) and clears shared rate-limit windows; mitigated via explicit UI reconnect recovery and local `/3` outage rate-limiting + concurrency semaphores.
4. **Interrupted SSE Streams**: Per architecture, mid-stream replica termination does not transparently resume in-flight token generation; partial streams are discarded from Redis history and retried explicitly by the client.
5. **Terraform `plan` Not Run Live**: Offline validation (`terraform fmt -check`, `terraform validate`, and `test_deployment_contract.py`) passed completely; `terraform plan` against live AWS state remains deferred to Phase 6 approval.
