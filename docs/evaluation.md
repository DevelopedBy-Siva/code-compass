# Evaluation

## Pinned retrieval corpus

`server/evals/sample_eval_set.json` contains 120 hand-written repository questions: 40 each for Documenso, FastAPI, and Django. Its SHA-256 is `1d01790a0fc3e6041e71dba159db6c95d24a05717954da4ab031deae97587b33`. The commit pins and verified expected-path counts are in [`server/evals/phase2c_corpus_pins.json`](../server/evals/phase2c_corpus_pins.json):

| Repository | Commit | Expected paths |
|---|---|---:|
| Documenso | `17e302a100de3316c796c695c25382371cd573c2` | 34 |
| FastAPI | `0124309edd2a59c8413716739e267c4f4e6e2d14` | 39 |
| Django | `81cf005f834a2c3fecadd11797749894838f2570` | 47 |

The corpus manifest in [`server/evals/fixtures/phase2c_corpus_manifest.json`](../server/evals/fixtures/phase2c_corpus_manifest.json) records the verified source revisions, cache generations, Qdrant collection, and chunk counts. Do not substitute branch-head indexes when comparing retrieval quality.

## Metrics and measured results

Relevance is binary: an indexed path is relevant when it matches an expected file exactly or is under an expected directory. Hit@1/5/8 reports whether a relevant result appears in that prefix. MRR@8 is the reciprocal rank of the first relevant result within eight, or zero when no relevant result appears there.

The controlled Phase 2C results were:

| Variant | Hit@1 | Hit@5 | Hit@8 | MRR@8 |
|---|---:|---:|---:|---:|
| `full_logits`, batch 4 (baseline) | 0.6083 | 0.8250 | 0.8917 | 0.7024 |
| `last_token_logits`, batch 4 (candidate) | 0.6083 | 0.8250 | 0.8917 | 0.7024 |

The batch-4 candidate also matched the baseline's observed rankings, selected evidence, and shared reranker scores in this run. It remains experimental because a separate 8,192-token numerical-parity case exceeded the strict score tolerance and the target GPU has not been validated. Batch sizes 8 and 16 changed rankings/evidence in some cases. The later path-feature optimization retained exact per-query rankings, selected evidence, and candidate scores across all variants; see [performance results and limitations](performance.md).

Earlier README figures (Hit@1 0.708, Hit@5 0.883, Hit@8 0.925, MRR@8 0.78) came from an evaluation without pinned repository commits and are not directly comparable to the controlled run. They are not used as the current baseline.

## Reproduce the pinned comparison

Configure `QDRANT_URL` and credentials in the local environment without printing them. `QDRANT_EVAL_COLLECTION` must identify an isolated evaluation collection distinct from `QDRANT_COLLECTION`.

The read-only comparison uses the existing verified collection and manifest:

```bash
python server/evals/run_phase2c_retrieval_validation.py \
  --run \
  --corpus-manifest server/evals/fixtures/phase2c_corpus_manifest.json \
  --output server/evals/results/phase2c_retrieval_results.json
```

Indexing or replacing evaluation data is a separate operation that requires explicit authorization and must target only the isolated evaluation collection:

```bash
python server/evals/run_phase2c_retrieval_validation.py \
  --prepare-corpus \
  --authorize-eval-collection-write \
  --corpus-manifest server/evals/fixtures/phase2c_corpus_manifest.json
```

The runner verifies the evaluation-set hash, commit pins, expected source paths, cache generations, and collection separation. It does not call Bedrock during retrieval-only comparisons. A result containing query errors is not a valid quality comparison.

## Answer quality and general performance

Answer-quality indicators are separate from retrieval metrics. The optional `server/evals/run_rag_eval.py` reports citation presence, expected-source retrieval, a keyword groundedness proxy, latency, and optional model-judged faithfulness. The judge shares the generation model family, so it is a regression signal rather than an independent evaluation.

Use `server/evals/run_performance_benchmark.py` for warm/cold retrieval, embedding, reranking, indexing, mock generation, and in-process concurrency measurements. Cold/indexing and mixed workloads require `--allow-indexing`; real Bedrock generation additionally requires the explicit `--allow-paid-bedrock` flag. The generic runner uses configured repository URLs, so it is not a replacement for the pinned Phase 2C quality comparison. Its thread-based concurrency is not an HTTP or production load test.

All reported aggregate values are computed from query-level rankings or request-level measurements; they are not hard-coded scoring outputs. Do not remove difficult or clarification-only queries to improve metrics.
