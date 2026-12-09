# Performance

## Controlled retrieval result

The pinned 120-query evaluation uses 40 questions each for Documenso, FastAPI, and Django, immutable repository commits, and the read-only Qdrant evaluation collection (`code_compass_v1_baseline`, 75,788 points). The evaluation-set SHA-256 is `1d01790a0fc3e6041e71dba159db6c95d24a05717954da4ab031deae97587b33`.

On an NVIDIA A100-SXM4-80GB GPU:

| Configuration | Hit@1 / Hit@5 / Hit@8 | MRR@8 | Retrieval P50 / P95 / P99 | Peak GPU Alloc / Reserved |
|---|---|---:|---:|---:|
| Baseline (`full_logits`, batch 4) | 0.6083 / 0.8250 / 0.8917 | 0.7024 | 2.097 / 3.971 / 5.463 s | 4.17 / 38.06 GB |
| Baseline (`last_token_logits`, batch 4) | 0.6083 / 0.8250 / 0.8917 | 0.7024 | 1.761 / 3.427 / 4.396 s | 2.78 / 10.84 GB |
| Optimized retrieval + `last_token_logits`, batch 4 | 0.6083 / 0.8250 / 0.8917 | 0.7024 | 0.892 / 2.460 / 2.957 s | 2.78 / 10.80 GB |
| Optimized retrieval + length-sorted `last_token_logits`, batch 8 (16k token budget) | 0.6083 / 0.8250 / 0.8917 | 0.7022 | 0.680 / 1.281 / 1.554 s | 3.17 / 7.94 GB |
| Final V2 re-check (candidate config, post-V2 integration) | 0.6083 / 0.8250 / 0.8917 | 0.7022 | 0.690 / 1.312 / 1.554 s | 6.02 / 7.94 GB (5.604 / 7.393 GiB) |

Compared to the `full_logits` batch-4 baseline on the same A100 and Qdrant corpus:

- Retrieval P50 dropped from **2.097 s to 0.680 s (-67.6%)**, P95 from **3.971 s to 1.281 s (-67.7%)**, and P99 from **5.463 s to 1.554 s (-71.6%)**.
- Peak reserved CUDA memory dropped from **38.06 GB to 7.94 GB (-79.1%)** because `last_token_logits` avoids materializing `[batch, seq_len, 151936]` logits tensors and length-sorted token-budgeted batching eliminates extreme padding rectangles.
- Hit@1, Hit@5, and Hit@8 remained unchanged (`0.6083 / 0.8250 / 0.8917`) with zero lost ground-truth hits; one query (`documenso-auth-package`) shifted first relevant rank from 7 to 8 (`MRR@8` `0.7024 -> 0.7022`, delta `-0.0002`).

Production defaults in `config.py` and `deploy.sh` remain `RERANKER_LOGITS_MODE=full_logits` and `RAG_RERANK_BATCH_SIZE=4` as a safe rollback baseline until the candidate configuration (`last_token_logits`, `RAG_RERANK_BATCH_SIZE=8`, `RAG_RERANK_MAX_BATCH_TOKENS=16384`, `QWEN_EMBEDDING_BATCH_SIZE=16`) is validated on the target production GPU (`ml.g5.xlarge` A10G 24 GB). A100 measurements do not establish A10G capacity or latency.

## Key bottlenecks identified and fixed

1. **Qdrant cache hydration scroll pagination**: `QdrantVectorStore.get_repository_chunks` scrolled with `limit=64` (1,185 sequential HTTP calls across 75,788 points). Increasing the scroll page size to `max(upsert_batch_size, 512)` reduced hydration across all three pinned repositories from **87.51 s to 24.44 s (3.58x faster)**.
2. **BM25 scoring and full-corpus Python sort**: `BM25Okapi.get_scores` performed millions of Python dict lookups followed by sorting all corpus chunks. Replacing it with `FastBM25Index` (NumPy inverted posting arrays + `np.partition` tie-preserving top-k selection) reduced BM25 scoring+sort from **473.2 ms mean (1,696 ms max) to 1.8 ms mean (3.2 ms max)** with exact numerical and ranking parity.
3. **Path/intent corpus scan and parallel retrieval overlap**: Precomputing `_RepoPathIndex` (unique file-path grouping, lowered strings, and static flags) and delaying chunk dict copying until after deduplication cut path/intent scoring from **438.7 ms to 184.6 ms mean**, and overlapping BM25 + path/intent scoring with Qdrant Cloud `query_points` I/O (~252 ms) hid almost all lexical CPU latency.
4. **Reranking and embedding GPU batching**: Length-sorted, token-budgeted batching (`16,384` max tokens) + `last_token_logits` cut reranking P50 from **736.3 ms to 407.1 ms** and P95 from **2,447.6 ms to 1,079.9 ms**. Removing unconditional per-batch `torch.cuda.synchronize()` calls outside active profiling in `EmbeddingGenerator` eliminated unnecessary pipeline stalls.
5. **Repository indexing streaming & scanning**: `RepoFetcher.iter_source_files` now prunes `IGNORED_DIRS` via `os.walk`, parsing progress updates are throttled, and `_index_repository` streams embedding and Qdrant upserts in 256-chunk length-sorted windows instead of materializing full-repo embedding matrices. End-to-end indexing of `fastapi/fastapi@0124309` (2,842 files, 19,375 chunks) over separated CPU/GPU HTTP processes completed in **146.33 s (132.41 chunks/s)**.

## Separated CPU/GPU concurrency (A100, `GPU_MAX_CONCURRENT_REQUESTS=1`)

Running `inference_app:app` and `server_app:app` as separate native Python processes over `INFERENCE_MODE=http` with the bounded priority gate (`GPU_MAX_QUEUED_REQUESTS=32`, `GPU_QUEUE_WAIT_SECONDS=15.0`) and client 503 retries achieved **0% error rate** across 1, 2, 4, and 8 concurrent clients:

- `embed_text`: 34.6–36.5 req/s; P50 `27.7 ms` (1 client) to `214.5 ms` (8 clients).
- `embed_batch` (8 chunks): 25.7–26.8 batches/s (~214 chunks/s); P50 `38.2 ms` (1 client) to `295.3 ms` (8 clients).
- `score_relevance_batch` (16 docs): 15.3–16.8 batches/s (~268 candidates/s); P50 `60.4 ms` (1 client) to `472.0 ms` (8 clients).
- Mixed continuous `embed_batch` indexing + concurrent interactive queries: 0 interactive errors, interactive P50 `179.3 ms`, P95 `205.5 ms` (interactive requests preempt queued `embed_batch` work).

## Final A100 split-process integration validation (V2, no Redis server on Sol)

Ran `inference_app:app` and `server_app:app` as separate localhost processes (`INFERENCE_MODE=http` with `INFERENCE_SHARED_SECRET`, candidate batch settings, isolated Qdrant Cloud test collection, mocked Bedrock generation; no approved native Redis binary/module is installed on ASU Sol so live Redis caching/invalidation remains blocked there and was validated separately on Docker Redis):

- **Controlled repository (6 files / 12 chunks)**: async indexing ack `195.08 ms`; unchanged reopen `131.49 ms` (`cache_hit=true`, `indexing_mode=reused`); incremental update (1 modified, 1 added, 1 deleted) completed in `1,140.49 ms` (ack `128.78 ms`, `8` chunks reused, `4` embedded, `files_deleted=1`, obsolete chunks removed); failed update preserved prior valid index (`preserved_prior_index=true`).
- **Real GitHub repository (`pallets/click@08b803cf`, 151 files / 1,846 chunks)**: async ack `621.17 ms`, full indexing `26.329 s` (`70.11 chunks/s`), unchanged reopen `895.54 ms`, single uncached query (mocked generation) `1,074.11 ms`.
- **HTTP concurrency (mocked generation)**: 4 clients x 4 queries on `pallets/click` achieved `1.98 req/s`, P50 `1,966.2 ms`, P95 `2,984.7 ms`, `0%` errors; concurrent `pallets/click` reindex (`24.898 s`) + 8 queries achieved `0%` errors with query P50 `271.0 ms` and P95 `509.0 ms`.
- **FastAPI retrieval-only concurrency (`run_performance_benchmark.py`, 40 queries, 18,905 chunks, uncached)**:
  - 1 client (40 reqs): `1.206 req/s`, P50 `836.0 ms`, P95 `1,410.9 ms`, P99 `1,884.2 ms`, `0%` errors.
  - 2 clients (80 reqs): `1.391 req/s`, P50 `1,456.5 ms`, P95 `2,697.0 ms`, P99 `3,007.5 ms`, `0%` errors.
  - 4 clients (160 reqs): `1.637 req/s`, P50 `2,484.6 ms`, P95 `4,270.4 ms`, P99 `5,538.9 ms`, `0%` errors.
- **Process memory & GPU usage**: `server_app` peak RSS `299,268 kB` (`292.3 MiB`); `inference_app` peak RSS `3,648,196 kB` (`3,562.7 MiB`); `nvidia-smi` GPU usage `2,714 MiB` idle, `5,796 MiB` after mixed integration, `6,799 MiB` during FastAPI concurrency.
- **Unreachable-Redis fail-open check**: with `REDIS_URL=redis://127.0.0.1:19999/0`, repo reopen and `/api/query` returned HTTP `200` while `/api/metrics/cache` recorded connection errors.

## Local V2 measurements (Apple Silicon M1 Pro 16 GB, Docker Redis)

The measurements below validate Redis caching and commit-aware incremental indexing locally on an M1 Pro (16 GB unified memory) against localhost Docker Redis (`127.0.0.1:6379`) and in-memory Qdrant. They are **not** A100 or production GPU benchmarks.

### 1. Real Apple Silicon MPS inference (`Qwen/Qwen3-Embedding-0.6B` + `Qwen/Qwen3-Reranker-0.6B`, 20 files / 60 chunks)

| Operation / State | Measured Latency | Notes |
|---|---:|---|
| Full indexing (60 chunks) | 10,541.3 ms | 60 chunks embedded, 0 reused |
| Incremental indexing (10% / 2 files changed) | 1,047.1 ms (**10.07x faster**) | 2 chunks embedded, 58/60 chunks (96.7%) reused |
| Unchanged repository reopen | 51.2 ms | `cache_hit=true`, 0 embeddings generated |
| Retrieval (uncached, 5 queries) | P50 10,413.4 ms / Mean 10,829.9 ms | Full MPS query embedding + Qdrant + BM25 + MPS rerank |
| Retrieval (query embedding cached only) | P50 9,708.3 ms / Mean 10,048.1 ms | Retrieval cache missed due to multiplier change; embedding reused |
| Retrieval (result cache hit) | P50 4.67 ms / Mean 5.08 ms | 196.7 req/s, 0% errors |

Peak process RSS during the MPS run: **2,227.7 MB**.

### 2. Mocked-inference controlled repository (100 files / 300 chunks, real Git + Docker Redis)

| Metric | Measured Result | Notes |
|---|---:|---|
| Unchanged reopen latency | 50.9 ms | `cache_hit=true`, 0 embeddings generated |
| Full vs incremental (1% / 5% / 10% modified) | 274.5 ms vs 336.8 / 365.7 / 403.3 ms | Embedded 1 / 5 / 10 chunks; reused 299 / 295 / 290 vectors (Qdrant `:memory:` round-trips dominate when inference is mocked) |
| Retrieval uncached vs result-cached (20 queries) | P50 40.9 ms -> **2.61 ms** | P95 50.8 ms -> **3.33 ms**, 368.9 req/s, 0% errors |
| Redis `get` latency (60 ops) | P50 0.69 ms / P95 1.00 ms / Mean 0.73 ms | 0% errors |
| Redis `set` latency (40 ops) | P50 1.18 ms / P95 1.58 ms / Mean 1.17 ms | 0% errors |

Peak process RSS during the mocked 100-file run: **360.3 MB**.

## Reproduction

The pinned runner defaults to read-only comparison and refuses to use the production collection.

```bash
# Read-only pinned 120-query validation against Qdrant eval collection
python server/evals/run_phase2c_retrieval_validation.py \
  --run \
  --corpus-manifest server/evals/fixtures/phase2c_corpus_manifest.json \
  --output server/evals/results/phase2c_retrieval_results.json

# Read-only per-stage retrieval profiling against the same corpus
python server/evals/run_phase3a_retrieval_profile.py \
  --corpus-manifest server/evals/fixtures/phase2c_corpus_manifest.json \
  --sample-size 12

# Reusable latency and in-process concurrency harness
python server/evals/run_performance_benchmark.py \
  --mode retrieval --query-set 120 --warmup 1 --iterations 1 \
  --clients 1,2,4,8 --cache-state warm \
  --output server/evals/results/retrieval-concurrency.json
```

Historical Phase 1/2A/2B/3A-cprofile reports and raw artifacts are preserved in Git commit `0f4b2fa` and external evidence archives (`31b833beda2347a14b0b99c18eeac220e45b38e3800640a1284d3bb78511cfd1`, `20b7ae99161dd4b2b8b394addd48667d4d6e79783b2f022de94e4b651fe84769`).
