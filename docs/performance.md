# Performance

## Controlled retrieval result

The pinned Phase 2C run used 120 queries (40 each for Documenso, FastAPI, and Django), immutable repository commits, and the same index and retrieval settings for every variant. The evaluation-set SHA-256 is `1d01790a0fc3e6041e71dba159db6c95d24a05717954da4ab031deae97587b33`. The application-default baseline was `full_logits` with reranker batch size 4.

| Variant | Hit@1 / Hit@5 / Hit@8 | MRR@8 | Before: retrieval P50 / P95 / P99 | After: retrieval P50 / P95 / P99 |
|---|---|---:|---:|---:|
| Production default: `full_logits`, batch 4 | 0.6083 / 0.8250 / 0.8917 | 0.7024 | 12.111 / 28.150 / 42.922 s | 2.075 / 4.647 / 6.913 s |
| Experimental: `last_token_logits`, batch 4 | 0.6083 / 0.8250 / 0.8917 | 0.7024 | 11.531 / 29.211 / 43.599 s | 1.911 / 3.941 / 4.769 s |

The post-change run completed all 120 queries for all four configurations with zero errors. On the same A100, corpus, Qdrant collection/generation, and warm-cache policy, the production-default P50 fell 82.9% and P95 fell 83.5%. For every configuration and query, rankings, selected evidence, candidate-score IDs, and candidate-score values were identical to the archived pre-change run. Quality remained Hit@1/5/8 `0.6083/0.8250/0.8917` and MRR@8 `0.7024`.

The `last_token_logits` candidate remains experimental despite matching this corpus: a separate maximum-length reranker case exceeded the unchanged strict score tolerance, and the target production GPU has not been validated. Production defaults remain `full_logits`, batch size 4.

## Measured bottleneck

Phase 3A first profiled 36 stratified queries against the pinned corpus using the candidate batch-4 configuration, before the path-scoring change. Path/intent corpus scoring was the largest measured cost: 9.93 s P50, accounting for about 92% of wall time on the three slowest queries. The path scorer recalculated query-derived features for thousands of chunks. BM25 scoring and sorting was 434 ms P50; Qdrant request time was 357 ms; query embedding was 27 ms; reranking was 626 ms.

On the exact same 36 query IDs, the path-scoring stage fell from 9.932 s to 300 ms P50 (97.0%); its P95 fell from 41.817 s to 1.637 s (96.1%). Total retrieval P50 for this stratified sample fell from 12.469 s to 1.958 s (84.3%). Query intent, code terms, path fragments, and path hints are now computed once per request and reused during candidate scoring. A focused regression test verifies unchanged path scores and one computation per feature. An isolated 1,200-candidate microbenchmark measured P50 of 462.8 ms before and 10.3 ms after, with identical path scores; this synthetic result is not an end-to-end retrieval claim. The separate pinned 120-query comparison also confirms an end-to-end reduction with unchanged quality. These stage measurements describe a 36-query stratified sample, not the full-query population or a production SLO. Reducing the corpus scan or changing candidate limits remains a separate recall-sensitive change and is not justified by current evidence.

## Reranker experiments and limits

The isolated last-token-logits experiment reduced long/32 reranker P50 by 19.4% on an A100, but its 8,192-token single-candidate relevance score differed by `0.0017234087`, exceeding the unchanged `0.0001` tolerance. Batch sizes 8 and 16 also produced score/ranking differences and no measured retrieval-quality gain. These microbenchmarks do not establish end-to-end benefit or target-GPU capacity.

The original phase reports, raw JSON, profiler traces, source patches, and intermediate snapshots are retained in a local external evidence archive (SHA-256: `31b833beda2347a14b0b99c18eeac220e45b38e3800640a1284d3bb78511cfd1`). Post-optimization 120-query results and same-sample per-query stage profiles are retained outside the repository in `code-compass-path-optimization-evidence-2026-12-08.tar.gz` (SHA-256: `20b7ae99161dd4b2b8b394addd48667d4d6e79783b2f022de94e4b651fe84769`). The checked-in `server/evals/fixtures/phase2c_corpus_manifest.json` and `phase2c_corpus_pins.json` retain the immutable corpus provenance. The measurements were taken from Git revision `db7128e00e127579845e7ba0be46931d95365d6b` with a dirty worktree; consult the archived manifests and patches when interpreting historical claims.

## Reproduction

The pinned runner defaults to read-only comparison and refuses to use the production collection. Preparing or changing an evaluation index requires the explicit `--authorize-eval-collection-write` flag and an isolated evaluation collection.

```bash
# Compare the configured isolated corpus; makes read-only Qdrant queries.
python server/evals/run_phase2c_retrieval_validation.py \
  --run \
  --corpus-manifest server/evals/fixtures/phase2c_corpus_manifest.json \
  --output server/evals/results/phase2c_retrieval_results.json

# Profile retrieval stages against the same verified corpus.
python server/evals/run_phase3a_retrieval_profile.py \
  --corpus-manifest server/evals/fixtures/phase2c_corpus_manifest.json \
  --sample-size 12

# Run the reusable latency/concurrency harness (warm cached repositories).
python server/evals/run_performance_benchmark.py \
  --mode retrieval --query-set 120 --warmup 1 --iterations 1 \
  --clients 1,2,4,8 --cache-state warm \
  --output server/evals/results/retrieval-concurrency.json
```

The generic harness follows the evaluation dataset's configured repository URLs; use the pinned Phase 2C runner for quality comparisons. Warm runs do not flush operating-system, model, or Qdrant caches. The generic concurrency harness uses in-process threads and is not an HTTP load test.
