# Natural Language Answer Quality Baseline

**Frozen:** 2026-12-11  
**Rubric:** `answer-quality-v1`  
**Application baseline:** deployed `fad0b07f47afced581ba660f416342efb80bfa5b`; the local annotation-only correction is uncommitted and was used for the additional FastAPI and Django answers.  
**Evaluation model:** `qwen.qwen3-coder-30b-a3b-v1:0`  
**Retrieval models:** `Qwen/Qwen3-Embedding-0.6B` and `Qwen/Qwen3-Reranker-0.6B`

## Annotation defect and correction

`GenerationContextBuilder.build_display_snippet()` called `_build_annotations()` while preparing source snippets for answers. The return annotation rule substituted `ast.Constant()` for a bare `return`, then passed that empty AST node to `ast.unparse()`. Python raises `AttributeError` because the constant has no `value`. Since snippet preparation is part of the application's answer path, this defect can interrupt a live answer when a selected source snippet contains a bare return; it is not limited to the evaluation command.

The minimal correction inspects `ast.Name` and `ast.Attribute` nodes directly. It handles bare `return`, `return None`, and ordinary return expressions, avoids interpreting comments and string literal contents as executable identifiers, and keeps original source line offsets. Invalid or incomplete Python still produces no annotations. Optional annotation generation is guarded so a failure returns the source snippet without annotations.

Focused tests cover bare and explicit `None` returns, a response return with its original line number, string-literal false positives, invalid syntax, and annotation failure isolation. No application behavior outside optional source annotations was intentionally changed. The source call path is `CodebaseRAGSystem._prepare_generation_prompt()` → `GenerationContextBuilder.build()` → display snippet creation.

## Dataset and freeze

The original dataset, [`server/evals/natural_language_answer_quality.json`](../server/evals/natural_language_answer_quality.json), retains its original 40 case IDs and 32/8 split. Each case records essential facts, supporting source paths with inclusive line ranges, expected depth, flexible presentation guidance, known incorrect interpretations, and whether an answer or clarification is expected. Repository revisions are full commit hashes. itsdangerous 2.2.0 is pinned to `096c8d42545d3b68ea21a4f890fb2b2d8979c0bd` rather than a movable tag.

The set covers repository overviews, API usage, default values, conditional behavior, sync/async and request execution flows, exceptions, security and integrity, follow-ups, and genuine ambiguity. The rubric accepts equivalent explanations and supporting source files; it does not require exact wording.

All eight original held-out cases were exposed during prior planner or answer-evaluation work. The four live-answered cases were `httpx-redirect-default`, `httpx-async-followup`, `itsdangerous-time-followup`, and `itsdangerous-ambiguous`. The other exposed cases were `fastapi-dependency-overrides`, `fastapi-yield-dependencies`, `django-session-middleware`, and `django-followup-request-path`; these appeared in prior planner evaluation or dataset development. They are not blind cases. To establish a fresh reserve before the next candidate, [`server/evals/natural_language_answer_quality_independent_holdout_v2.json`](../server/evals/natural_language_answer_quality_independent_holdout_v2.json) contains ten source-checked questions across the four repositories, including two conversational follow-ups. It is frozen and has not been run against a candidate. Its SHA-256 is `1b3dc2514dc1e3e928cc661eca76e2506f4250ec968ac47dc48f925a24cdf086`. Do not use those questions to tune a candidate.

## Scoring rubric

Each answerable case receives a manual correctness score: **2** means all essential facts are correct without material inaccuracies; **1** means the core explanation is right but misses meaningful detail or includes a non-critical error; **0** means it is wrong, materially contradicts the source, or is an unnecessary clarification. The normalized score is total points divided by twice the number of answerable cases. The genuinely ambiguous case is assessed separately for appropriate clarification.

Completeness is correctly explained expected facts divided by all expected facts. Conversation understanding records repository selection, follow-up resolution, and clarification behavior. Groundedness is classified per answer by comparing substantive claims with pinned source excerpts and the actual selected generation context. Presentation receives 0–2 for relevance, depth, structure, and evidence presentation.

The existing evaluator does not atomize every sentence into individual claims. Citation review therefore records whether essential expected fact units are supported by cited evidence and summarizes semantic citation quality case by case. These are manual evidence-unit measures, not exhaustive claim-to-citation precision over every prose claim. Citation path matching and citation presence remain separate automated proxies. No LLM judge was enabled; its model agreement was not measured.

## Evaluation results

The 20 HTTPX and itsdangerous answers were collected through the deployed application, with a fresh conversation per case, against cached pinned snapshots. The remaining 20 FastAPI and Django answers were collected locally after the annotation correction, with fresh sessions for independent questions and declared history for the follow-up. No repository was reindexed. These two halves have different answer collection provenance and are reported separately where timing or configuration matters.

| Manual measure | Development (32) | Held out (7 answerable; 1 clarification) |
|---|---:|---:|
| Fully correct | 20/32 (62.5%) | 5/7 (71.4%) |
| Partially correct | 10/32 (31.3%) | 1/7 (14.3%) |
| Incorrect | 2/32 (6.3%) | 1/7 (14.3%) |
| Normalized correctness | 50/64 (78.1%) | 11/14 (78.6%) |
| Expected fact coverage | 73/92 (79.3%) | 16/19 (84.2%) |
| Presentation score | 225/256 (87.9%) | 45/56 (80.4%) |

The fact coverage totals include only answerable cases. The original held-out set contains one intentionally ambiguous itsdangerous question; it received the expected clarification. Across all 39 answerable questions there were **0 unnecessary clarifications**. Repository context was selected correctly for all 40 cases. Two of the three history-dependent cases were answered correctly; the Django WSGI follow-up was not.

Groundedness classifications were: development, 20 supported, 6 partially supported, 2 mixed, 2 supported with omissions, 1 contradicted, and 1 that answered a different question; held out, 3 supported, 1 supported with omissions, 1 supported by indirect test/tutorial sources, 1 partially supported, and 1 that answered a different question. Fact-level citation coverage was 69/92 in development and 15/19 held out. Citation precision was reviewed case by case, but an exhaustive claim-to-citation precision ratio is unavailable because the existing evaluator does not segment every substantive prose claim. The semantic review found that an answer can be correct while its retrieval context or citations remain weak.

| Automated diagnostic (not semantic answer quality) | Live HTTPX/itsdangerous, dev | Local FastAPI/Django, dev | Live HTTPX/itsdangerous, held out | Local FastAPI/Django, held out |
|---|---:|---:|---:|---:|
| Expected source retrieved | 15/16 | 16/16 | 3/4 | 2/4 |
| Citation present | 16/16 | 16/16 | 3/4 | 4/4 |
| Mean citation path match | 65.3% | 68.0% | 47.2% | 25.0% |
| Unnecessary clarification | 0/16 | 0/16 | 0/4 | 0/4 |

The ambiguity case is not included in those four local held-out cases. The original 20-case live run's development proxy metrics improved against the old deployment: unnecessary clarification 5/16 to 0/16, expected-source retrieval 11/16 to 15/16, citation presence 11/16 to 16/16, required-keyword case rate 9/16 to 15/16, and mean citation path match 55.8% to 65.3%. On four held-out live answers, expected-source retrieval, citation presence, and required-keyword rate remained 3/4; mean citation path match moved from 55.6% to 47.2%. Keyword, path, and citation-count changes do not establish semantic correctness.

## Manual findings

Correct examples include the HTTPX default `HTTPTransport`, the five-second client timeout, HTTPX response status exceptions, itsdangerous signature verification and timestamp expiry, Django path converters, QuerySet laziness, and Django session middleware.

Material or incomplete answers include:

- `fastapi-lifespan` answered about FastAPI's telemetry wrapper instead of the application's lifespan context manager.
- `django-purpose` described `default_urlconf.html` as Django's default landing page and missed the repository overview.
- `django-followup-request-path` described the development server's `WSGIRequestHandler` instead of Django's `WSGIHandler` and `ASGIHandler`.
- `django-request-response` put URL resolution before middleware and left out important handler steps.
- `httpx-overview` retrieved contribution and policy documents instead of the README/client/transport sources; claims about retries and pooling were not supported by the selected context.
- `httpx-sync-get-flow` selected the correct synchronous transport but omitted request-building and auth/redirect stages.
- `httpx-authorization-upgrade` did not state the complete preservation condition: same hostname, HTTP effective port 80, and HTTPS effective port 443.
- `itsdangerous-url-safe` implied all URL-safe signed values contain timestamps; only the timed serializer does.
- Held-out `fastapi-yield-dependencies` had a broadly correct cleanup idea but misidentified the stack owner and oversimplified cleanup scope. `fastapi-dependency-overrides` was correct but cited tests/tutorials instead of implementation source.

## Retrieval baseline

The 120-question pinned retrieval evaluation was preserved and not rerun because the annotation fix runs after retrieval. Its configuration-matched comparison remains:

| Metric | Previous | Current | Change |
|---|---:|---:|---:|
| Hit@1 | 60.83% | 63.33% | +2.50 points |
| Hit@5 | 82.50% | 90.00% | +7.50 points |
| Hit@8 | 89.17% | 95.00% | +5.83 points |
| MRR@8 | 0.7024 | 0.7457 | +0.0433 |

All three existing Documenso, FastAPI, and Django repository snapshots were cache hits; `reindexed: false`. No repository regressed at the per-repository level in that run. These ranking metrics do not measure which snippets were passed to generation.

## Performance and cost

For the 19 live matched cases that generated an answer, mean retrieval latency was **966 ms**, model TTFT **393 ms**, server end-to-end TTFT **1,363 ms**, and server total latency **1,898 ms**. Usage was **44,400 input** and **3,954 output tokens**. At the recorded Bedrock rate, this generation portion was approximately **US$0.0093**. The expected clarification took 5 ms server-side and about 365 ms client-side; it had no model-token usage.

For the 16 locally collected FastAPI/Django development cases, mean total evaluation latency was **5,211 ms** and P95 **7,814 ms**. For the four local held-out cases, mean was **4,577 ms** and P95 **6,148 ms**. The local utility did not record retrieval-only latency, TTFT, or token usage, so these numbers are not comparable to the live split and cost cannot be estimated for those 20 requests. The live service costs for Qdrant and SageMaker were already running and cannot be attributed to this evaluation.

## Validation and reproducibility

The focused annotation, evaluation metric, dataset, and RAG evaluation tests passed **32/32**. The full backend suite passed **184 tests**, with no failures or skips. Tests and local answer collection ran in the existing temporary Python 3.11 environment because the `cc` conda environment uses Python 3.13 and lacks the backend dependencies needed by the suite. The validated environment and its extra CPU test dependencies are outside the repository; no project dependency files were changed. The full run needed local socket and temporary Git access. Warnings from local Redis/Qdrant test doubles and intentionally exercised failure paths did not fail tests.

To validate datasets and run the two original splits against the existing evaluation collection:

```bash
source /private/tmp/code-compass-eval-venv/bin/activate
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

Set `CODEBASE_RAG_REINDEX=0` to require cached snapshots. Do not set it to reindex for a comparison. Keep Qdrant, AWS, and repository credentials in the local environment; never place them in result files. The recorded commands used one request at a time, `code_compass_v1_baseline`, embedding/reranker batches 16/8, and the model above. The local complete-case artifacts include exact prompts, generation contexts, retrieval traces, answers, citations, and latency. Live raw artifacts also include SSE source events and citations. Large and source-bearing result files are outside Git:

- `/private/tmp/code-compass-live-answer-evaluation-current-matched.json`
- `/private/tmp/code-compass-live-answer-evaluation.json` (previous deployment comparison)
- `/private/tmp/code-compass-answer-quality-fastapi-django-development.json`
- `/private/tmp/code-compass-answer-quality-fastapi-django-held-out.json`
- `/private/tmp/code-compass-natural-language-human-review.json`
- `/private/tmp/code-compass-live-pinned-retrieval-current-matched-config.json`

These baseline source-bearing artifacts and the pre-candidate baseline patch were copied to the durable private checkpoint `/Users/sivasanker/.codex/evaluation-archive/code-compass-baseline-2026-12-11`; use that archive rather than relying on `/private/tmp` for long-term review. Candidate artifacts must use a separate subdirectory and remain outside Git.

The existing equivalent retrieval baseline is `server/evals/results/phase_e_retrieval_quality_20261210T075723Z.json`.

## Frozen deployed answer-quality capture — 2026-12-12

I implemented the GPT-5.6 Terra structured judge through Amazon Bedrock and integrated it as an opt-in post-generation stage in `server/evals/run_rag_eval.py`. The judge prompt defines 0–1 correctness, faithfulness, completeness, and relevance scores; per-fact completeness is 0/0.5/1. Clarification cases are scored separately. The judge receives the question/history, source-verified facts and evidence, actual generation context, answer, and citations. It does not receive canonical `ground_truth` prose. The judge refuses to run when actual generation context is missing.

The current deployed application does not expose the exact `GenerationContextBuilder` output or generation prompt through its API. The stream response returns citations and selected source snippets, which are not the context actually sent to the model. I therefore captured deployed answers and their API metrics, but did not run GPT judging or substitute reconstructed context. Correctness, faithfulness, completeness, relevance, ambiguous-case scores, and agreement with prior manual evaluations are **not available** for this capture. The old manual review scores refer to different historical outputs and are not comparable.

The capture used the currently deployed ECS task definition `code-compass-prod-api:10`, image digest `sha256:f0c70a949844c0cfb9cf4c2f57eef3dae6903da1e191459adf0ef069ad21e6c3`, application commit `b368e8b60e4cef87b3bd2ebabe5bbe345ede6f4c`, and generation model `qwen.qwen3-coder-30b-a3b-v1:0`. It generated 16 development answers and eight fresh held-out answers via the actual CloudFront application API. The exact pinned HTTPX and itsdangerous Qdrant generations were verified ready and both API index requests were cache hits. No reindexing, rebuild, or deployment occurred. FastAPI and Django were excluded because their exact commits were absent from the active production vector collection.

| Split | Questions answered | Mean server total | Mean retrieval | Mean end-to-end TTFT | Input / output tokens |
|---|---:|---:|---:|---:|---:|
| Development | 16/16 | 2,378 ms | 1,178 ms | 1,589 ms | 38,310 / 5,044 |
| Fresh held-out v3 | 8/8 | 2,479 ms | 1,371 ms | 1,770 ms | 19,792 / 2,575 |
| Combined | 24/24 | 2,412 ms | 1,242 ms | 1,649 ms | 58,102 / 7,619 |

All 24 records had at least one expected source in retrieved sources and at least one expected source in citations. These are source-path overlap checks only. They do not establish factual accuracy or citation support for every claim. GPT-5.6 judge calls: **0**; judge cost: **$0**. Generation cost is approximately **$0.0133** at the published Qwen3 Coder 30B A3B rate of $0.15/M input and $0.60/M output tokens; this is a list-price estimate, not the billed AWS amount. The API returned token usage but not billed cost, and AWS billing was not queried. Per-question latency and token counts are in the raw artifact. [Published Bedrock Qwen model pricing](https://www.modeleol.com/pricing/qwen).

The v3 answers include some useful observed examples and one evidence-backed semantic defect. `httpx-send-stream-control-v3` correctly describes the `stream=False` read branch and response close/re-raise behavior. `itsdangerous-unsafe-load-result-v3` says the method “does not verify the signature before attempting to load the payload,” but the pinned source first calls `self.loads()` and only falls back to payload decoding after `BadSignature` (`src/itsdangerous/serializer.py:382-395`). That claim is contradicted by source. This manual spot check is not an LLM score or a full manual evaluation. Other generated answers and citations are preserved verbatim for review.

Artifacts:

- Raw answers, sources, citations, usage, latencies, expected facts appended after generation, deployment metadata, and missing-context marker: [`answer_quality_frozen_baseline_20261212_raw.json`](../server/evals/results/answer_quality_frozen_baseline_20261212_raw.json), SHA-256 `5b07ad6ade1b8cfbcdee96f13db13eec6f2e54597db75f77435b3f720f08417f`.
- Per-question, split, repository, and category summary (judge score fields remain null): [`answer_quality_frozen_baseline_20261212_summary.json`](../server/evals/results/answer_quality_frozen_baseline_20261212_summary.json).
- Versioned judge system prompt and JSON schema snapshot: [`answer_quality_judge_prompt_template_v1.txt`](../server/evals/results/answer_quality_judge_prompt_template_v1.txt). The template was not sent to Bedrock in this baseline because actual generation context was unavailable.
- Fresh eight-question held-out dataset: [`natural_language_answer_quality_independent_holdout_v3.json`](../server/evals/natural_language_answer_quality_independent_holdout_v3.json). The earlier v2 reserve was exposed in prior candidate/local evaluation artifacts and remains historical only.

GPT-5.6 Terra is available as the Bedrock geographic inference profile `us.openai.gpt-5.6-terra`. Its Bedrock Converse structured-output request uses `outputConfig.textFormat` with a JSON Schema plus `additionalModelRequestFields.text.format.strict=true`; the frozen implementation uses that shape. [AWS GPT-5.6 Terra model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-56-terra.html).

### Follow-up judge attempt

The 24 frozen answers were not regenerated. The judge now supports scoring correctness, completeness, and relevance when exact generation context is absent; it forces faithfulness to `null` and tells the judge not to infer it from citations or retrieved snippets. A read-only CloudWatch search found no `generation_context`, `user_prompt`, or `system_prompt` entries. The deployed stream handler logs only repository ID, question length, and history count; its exact context remains in an in-memory trace that the API does not return. Existing local traces and task-definition-9 outputs do not match these task-definition-10 answers and were not reused.

The first GPT-5.6 Terra Converse request was rejected with `AccessDeniedException` (“not available for this account”). The system-defined US inference profile is active and regional availability/entitlement/authorization are present, but `GetFoundationModelAvailability` returns `agreementAvailability=NOT_AVAILABLE`. The evaluator then stopped before making further requests and saved all 24 judge inputs without answers in [`answer_quality_frozen_baseline_20261212_judgements.json`](../server/evals/results/answer_quality_frozen_baseline_20261212_judgements.json). Judge scores and judge/manual agreement remain unavailable; successful judge invocations: **0**, judge cost: **$0**. AWS documentation says `NOT_AVAILABLE` means model access does not exist and access setup requires a foundation model agreement; using a third-party model also accepts its EULA ([AWS model access](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html)). No agreement or account setting was changed.

An independent seven-answer source audit is saved in [`answer_quality_frozen_baseline_20261212_manual_audit.json`](../server/evals/results/answer_quality_frozen_baseline_20261212_manual_audit.json). Its manual sample means are correctness **0.8214**, completeness **0.7405**, relevance **1.0**; these are not judge scores. It found an incorrect HTTPX context-manager lifecycle detail, a false “no verification first” claim in `loads_unsafe`, a wrong HTTPX request execution edge, and a confidentiality overclaim in the itsdangerous overview. The original GPT-5.6 Terra comparison remained unavailable because of the model agreement gate; a subsequent GPT-OSS 20B run and its paired manual comparison are recorded below.

### GPT-OSS 20B judge run

I evaluated the **same 24 frozen answers** with Amazon Bedrock `openai.gpt-oss-20b-1:0` in `us-east-2`. Correctness averaged **0.9033**, completeness **0.8424**, and relevance **0.9646**. Completeness is calculated from the mean of per-fact 0/0.5/1 coverage, rather than trusting the model's inconsistent aggregate. Faithfulness is **unavailable** because the exact generation context was not retained by the deployed API. The 16 development cases and eight held-out v3 cases remain separate in the result artifact: development scores were **0.9000 / 0.8156 / 0.9500** and held-out scores were **0.9100 / 0.8958 / 0.9938** (correctness / completeness / relevance).

The comparison against seven manually reviewed cases shows limited judge reliability: exact matches were 2/7 for correctness, 3/7 for completeness, and 5/7 for relevance; mean absolute errors were 0.1529, 0.1952, and 0.0357. Source verification found that the judge missed a false confidentiality claim, a false explanation of `loads_unsafe`, and omitted non-expiry fallback behavior. Treat these judge scores as exploratory rather than authoritative. The final 24-case pass cost approximately **$0.008059** at published Bedrock token rates and averaged **3,114.7 ms** per judged answer. Details, per-question and category scores, explanations, prompts, token usage, and known retry overhead are in the [GPT-OSS result report](../server/evals/results/answer_quality_frozen_baseline_20261212_gpt_oss_20b_report.md) and [judgment JSON](../server/evals/results/answer_quality_frozen_baseline_20261212_judgements_gpt_oss_20b_v3.json).

## Interview summary

I froze 40 natural-language questions against exact repository commits, kept the 32/8 development/held-out split, and recorded essential facts and source evidence instead of grading exact wording. A Python AST edge case in optional source annotations caused answer preparation to fail on bare returns; I replaced the unsafe unparsing path and made annotations non-blocking. I ran the 32 development and eight held-out cases, preserving the 20 live answers and collecting the remaining 20 against cached snapshots locally. Manual review found a 62.5% fully correct development rate and a 71.4% fully correct rate across the seven answerable original held-out cases, while fact coverage was 79.3% and 84.2%. The main defects were wrong-subsystem answers and missing implementation conditions, despite strong retrieval metrics. All original held-out cases were already exposed, so at the time I froze a separate eight-question reserve for the next evaluation. The subsequent source audit expanded that reserve to ten cases and added line-level evidence. The backend suite passed 184/184. The 120-question retrieval scores remain Hit@1 63.33%, Hit@5 90.00%, Hit@8 95.00%, MRR@8 0.7457. No application feature changes, reindexing, image publication, or deployment were made.
