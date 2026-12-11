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

The controlled A100 Phase 2C baseline and optimized V2 results are:

| Variant | Hit@1 | Hit@5 | Hit@8 | MRR@8 |
|---|---:|---:|---:|---:|
| `full_logits`, batch 4 (baseline) | 0.6083 | 0.8250 | 0.8917 | 0.7024 |
| `last_token_logits`, batch 4 | 0.6083 | 0.8250 | 0.8917 | 0.7024 |
| `last_token_logits`, batch 8 (length-sorted, 16k budget) | 0.6083 | 0.8250 | 0.8917 | 0.7022 |

`last_token_logits` batch 4 matched the baseline's rankings, selected evidence, and Hit@K across all 120 queries while reducing peak reserved GPU memory from 38.06 GB to 10.84 GB. Adding length-sorted token-budgeted batching at batch size 8 preserved Hit@1/5/8 (`0.6083 / 0.8250 / 0.8917`), cut retrieval P50 to 0.680 s and P95 to 1.281 s, further reduced peak reserved GPU memory to 7.94 GB, and shifted one query (`documenso-auth-package`) from rank 7 to 8. See [performance results and limitations](performance.md). Historical Phase 1/2A/2B microbenchmark scripts are archived in Git history (`0f4b2fa`).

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

## Natural-language reliability set

[`server/evals/natural_language_answer_quality.json`](../server/evals/natural_language_answer_quality.json) contains 40 cases across pinned HTTPX 0.28.1, itsdangerous 2.2.0, FastAPI, and Django sources. It separates 32 development cases from 8 held-out cases and records expected facts and source paths. The FastAPI and Django revisions match the existing Phase 2C corpus pins; HTTPX uses the 0.28.1 release commit; itsdangerous uses the 2.2.0 release tag.

Run each split separately against the existing isolated evaluation indexes. The runner records query planning, dense/BM25/path/fused/reranked/final source ranks, the exact generation context and prompt, citations, snippets, and latency. Full contexts and prompts may contain repository source; keep result files local. The optional faithfulness judge is disabled by default to avoid an extra model call per answer.

```bash
conda activate cc
CODEBASE_RAG_EVAL_SET=server/evals/natural_language_answer_quality.json \
CODEBASE_RAG_EVAL_SPLIT=development \
CODEBASE_RAG_ENABLE_FAITHFULNESS=0 \
CODEBASE_RAG_RAG_EVAL_OUTPUT=/private/tmp/code-compass-answer-quality-development.json \
python server/evals/run_rag_eval.py

CODEBASE_RAG_EVAL_SET=server/evals/natural_language_answer_quality.json \
CODEBASE_RAG_EVAL_SPLIT=held_out \
CODEBASE_RAG_ENABLE_FAITHFULNESS=0 \
CODEBASE_RAG_RAG_EVAL_OUTPUT=/private/tmp/code-compass-answer-quality-held-out.json \
python server/evals/run_rag_eval.py
```

`must_include_any`, route correctness, and citation-to-expected-path matching are diagnostic proxies. Review `expected_facts` and `human_review` against the cited source context to score correctness, completeness, groundedness, and claim-level citation accuracy. Do not treat retrieval Hit@K, lexical indicators, or the proxy groundedness score as answer accuracy. Compare before/after latency only with the same pinned revisions, cache state, model versions, and hardware.

The 2026-12-11 answer-quality baseline, manual scores, annotation defect and correction, available performance data, and known answer failures are documented in [Natural Language Answer Quality Baseline](natural_language_answer_quality_baseline.md). All eight original held-out questions have been exposed. An unrun eight-case reserve is frozen in `server/evals/natural_language_answer_quality_independent_holdout_v2.json`; do not tune a candidate against it.

The candidate answer-experience changes, frozen acceptance criteria, validation status, and Terraform/GitHub deployment blocker are recorded in [Natural Answer Experience Candidate](natural_answer_experience_candidate.md). Its quality and retrieval evaluations remain pending until an authorized evaluation environment with the existing pinned snapshots is available.
