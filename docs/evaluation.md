# Evaluation

## Pinned retrieval corpus

`server/evals/sample_eval_set.json` contains 120 hand-written repository questions: 40 each for HTTPX, FastAPI, and Django. Its SHA-256 is `2ecbea2371a99d3034ed9d9ffa0168914f6c7a497afdf829cacdbb373486eb30`. The commit pins and verified expected-path counts are in [`server/evals/phase2c_corpus_pins.json`](../server/evals/phase2c_corpus_pins.json):

| Repository | Commit | Expected paths |
|---|---|---:|
| HTTPX | `26d48e0634e6ee9cdc0533996db289ce4b430177` | 20 |
| FastAPI | `0124309edd2a59c8413716739e267c4f4e6e2d14` | 39 |
| Django | `81cf005f834a2c3fecadd11797749894838f2570` | 47 |

The corpus manifest in [`server/evals/fixtures/phase2c_corpus_manifest.json`](../server/evals/fixtures/phase2c_corpus_manifest.json) records the verified source revisions, cache generations, Qdrant collection, and chunk counts. Do not substitute branch-head indexes when comparing retrieval quality.

## Metrics and measured results

Relevance is binary: an indexed path is relevant when it matches an expected file exactly or is under an expected directory. Hit@1/5/8 reports whether a relevant result appears in that prefix. MRR@8 is the reciprocal rank of the first relevant result within eight, or zero when no relevant result appears there.

The current 120-query evaluation (`HTTPX`, `FastAPI`, `Django` using SageMaker `Qwen/Qwen3-Embedding-0.6B` and `Qwen/Qwen3-Reranker-0.6B`, saved in [`server/evals/results/retrieval_quality_20261212.json`](../server/evals/results/retrieval_quality_20261212.json)) measured:

| Retrieval mode | Hit@1 | Hit@5 | Hit@8 | MRR@8 |
|---|---:|---:|---:|---:|
| Vector only | 0.5667 | 0.8083 | 0.8750 | 0.6728 |
| Hybrid + reranking | 0.7083 | 0.9833 | 0.9833 | 0.8096 |

Per-repository Hybrid + rerank results: Django `0.6750 / 0.9750 / 0.9750 / 0.7904` and FastAPI `0.5500 / 0.9750 / 0.9750 / 0.7029` (combined `0.6125` Hit@1, `0.9750` Hit@5, `0.7467` MRR@8 on the 80 unchanged queries from `code_compass_v1_baseline`), and HTTPX `0.9000 / 1.0000 / 1.0000 / 0.9354` (smaller ~23-file package with symbol-specific queries from `code_compass_qwen3_embedding_0_6b_last_token_cache_v2`). Note: HTTPX replaced Documenso in this set, so the 120-query `0.7083` Hit@1 is not directly comparable to the historical `0.6083` Documenso run.

Historical controlled A100 Phase 2C baseline and optimized V2 parity results (on the earlier Documenso, FastAPI, and Django corpus):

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

Answer-quality indicators are separate from retrieval metrics. The optional `server/evals/run_rag_eval.py` reports citation presence, expected-source retrieval, a keyword groundedness proxy, latency, optional legacy faithfulness, and an independent GPT-5.6 Terra structured judge on Amazon Bedrock. The judge runs only after generation and requires the exact generation context; it is disabled by default.

Use `server/evals/run_performance_benchmark.py` for warm/cold retrieval, embedding, reranking, indexing, mock generation, and in-process concurrency measurements. Cold/indexing and mixed workloads require `--allow-indexing`; real Bedrock generation additionally requires the explicit `--allow-paid-bedrock` flag. The generic runner uses configured repository URLs, so it is not a replacement for the pinned Phase 2C quality comparison. Its thread-based concurrency is not an HTTP or production load test.

All reported aggregate values are computed from query-level rankings or request-level measurements; they are not hard-coded scoring outputs. Do not remove difficult or clarification-only queries to improve metrics.

## Natural-language reliability set

[`server/evals/natural_language_answer_quality.json`](../server/evals/natural_language_answer_quality.json) contains 40 cases across pinned HTTPX 0.28.1, itsdangerous 2.2.0, FastAPI, and Django sources. It separates 32 development cases from 8 exposed held-out cases and records expected facts and line-level evidence. The FastAPI and Django revisions match the existing Phase 2C corpus pins; HTTPX uses the 0.28.1 release commit; itsdangerous uses the 2.2.0 release tag. V2 is also exposed. Use [`natural_language_answer_quality_independent_holdout_v3.json`](../server/evals/natural_language_answer_quality_independent_holdout_v3.json) as the fresh eight-case held-out set.

Run each split separately against the existing isolated evaluation indexes. The runner records query planning, dense/BM25/path/fused/reranked/final source ranks, the exact generation context and prompt, citations, snippets, and latency. Full contexts and prompts may contain repository source; keep result files local. Both judge options are disabled by default.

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

Set `CODEBASE_RAG_ENABLE_LLM_JUDGE=1` to score each answer with GPT-5.6 Terra through Bedrock. The judge receives question/history, expected facts with evidence, exact generation context, answer, and citations; canonical `ground_truth` prose is not sent. Use `CODEBASE_RAG_JUDGE_MODEL` and `CODEBASE_RAG_JUDGE_REGION` to select the inference profile and region. Full four-metric judging requires exact context. For saved deployed responses without it, `judge_answer(..., score_faithfulness=False)` scores correctness, completeness, and relevance while setting faithfulness to null. Never substitute returned source snippets. The current account lacks an active foundation-model agreement for GPT-5.6 Terra, so the follow-up run is blocked pending model access.

The `cc` environment uses boto3 1.44.23 for Bedrock Converse `outputConfig` JSON Schema support. The evaluator checks for that SDK capability before sending a request. No project dependency or deployed application dependency was changed.

The 40-case evaluation with `Qwen3-Coder-30B-A3B` generation and automated Bedrock `openai.gpt-oss-120b-1:0` structured judging (`39` answerable with exact generation context, `1` clarification case) scored **0.8708** correctness, **0.9003** faithfulness, **0.8581** completeness, **0.9379** relevance, **0.8413** citation accuracy, **0.9531** coherence/naturalness, **1.0000** conversation chaining, and **1.0000** appropriate clarification (`0` unnecessary clarifications). Because the 8-case `held_out` split inside `natural_language_answer_quality.json` (`7` answerable, previously exposed during development) had `1.0000` faithfulness even alongside a `0.0` correctness failure (`django-followup-request-path`), split-level figures are omitted from the headline summary; [`natural_language_answer_quality_independent_holdout_v3.json`](../server/evals/natural_language_answer_quality_independent_holdout_v3.json) remains reserved as an unexposed holdout.

`must_include_any`, route correctness, and citation-to-expected-path matching are diagnostic proxies. Review `expected_facts` and `human_review` against the cited source context to score correctness, completeness, groundedness, and claim-level citation accuracy. Do not treat retrieval Hit@K, lexical indicators, or the proxy groundedness score as answer accuracy. Compare before/after latency only with the same pinned revisions, cache state, model versions, and hardware.

The [Natural Language Answer Quality Baseline](natural_language_answer_quality_baseline.md) documents the 2026-12-11 manual baseline and the 2026-12-12 deployed capture. The dataset source audit and current splits are summarized in [Answer-quality dataset source audit](answer_quality_dataset_review.md). All original and v2 held-out questions have been exposed. The eight-case v3 set was generated once against the current deployment and must not be used for tuning.

The candidate answer-experience changes, frozen acceptance criteria, validation status, and Terraform/GitHub deployment blocker are recorded in [Natural Answer Experience Candidate](natural_answer_experience_candidate.md). Its quality and retrieval evaluations remain pending until an authorized evaluation environment with the existing pinned snapshots is available.

## Protected live evaluation capture

The query API can return exact per-request instrumentation for evaluation. Capture is disabled unless both `EVALUATION_CAPTURE_ENABLED=true` and a separate `EVALUATION_CAPTURE_TOKEN` are configured on the application task. The endpoint still requires the existing `X-Proxy-Secret` and `X-Session-Id`; authorized server-side evaluation callers opt in by sending `X-Evaluation-Token` with the configured token. A supplied but invalid token receives `403`. Ordinary requests do not receive capture data. Do not expose the evaluation token to browser clients or include it in logs.

The JSON response from `POST /api/query` includes `evaluation_capture` when authorized. For `POST /api/query/stream`, read it from the terminal `done` event. The payload includes the normalized history and rewrite, repository source revision and index generation, candidate and selected chunk identities/spans/text, final trimmed context and source line spans, exact Bedrock system/user messages and inference configuration, response usage/latency, generated answer, and final citations. Conversation rewrite calls are recorded when one is actually made. Captures can include conversation content and repository source; store them as restricted evaluation artifacts.

Example for a protected server-side caller (supply these variables from its secret store):

```sh
curl -sS "$CODE_COMPASS_URL/api/query" \
  -H "Content-Type: application/json" \
  -H "X-Session-Id: $CODE_COMPASS_SESSION_ID" \
  -H "X-Proxy-Secret: $PROXY_SHARED_SECRET" \
  -H "X-Evaluation-Token: $EVALUATION_CAPTURE_TOKEN" \
  -d '{"repo_id":1,"question":"How does authentication work?"}'
```

The new code must be built and deployed through the normal release process before the current deployed application supports this capture. This change does not enable capture or alter infrastructure by itself.
