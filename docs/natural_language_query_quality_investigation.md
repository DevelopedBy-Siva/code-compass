# Natural Language Query and Answer Reliability Review

## Scope and validation environment

This review implements focused fixes for conversation planning, intent and answer-mode selection, source descriptions, code annotations, and bounded helper context. It does not change embeddings, reranker models, chunk sizing, infrastructure, streaming, or deployment configuration.

The active `cc` interpreter is `/opt/homebrew/Caskroom/miniconda/base/envs/cc/bin/python` (Python 3.11.18). It has the application dependencies needed to import `src.rag_system`, including boto3 1.40.58. The earlier missing-boto3 result came from shell PATH ordering selecting the user-level Python instead of the Conda interpreter. The environment matches the repository's Python 3.11 CI target; no packages were installed or upgraded.

Before editing, the committed planner was called through `answer_question(..., debug_retrieval=True)` for the three reported self-contained questions using queued repositories. Each returned a clarification before retrieval. This reproduces the application path without requiring Qdrant or Bedrock.

## Confirmed causes and corrections

### Conversation planning

The planner treated `it` and `its` as ambiguous regardless of sentence role and treated initial `this` as an unresolved reference. It also did not receive the active repository. These rules made explicit questions clarify before retrieval.

The planner now receives the selected repository, normalizes repository references such as “this library”, “this project”, and “this codebase”, and no longer treats pronouns or possessives alone as ambiguity. With an active repository, standalone “How does it work?” and “What does it do?” resolve to a repository overview. Genuine ellipses, unresolved locations, and unidentified component pairs can still clarify. Existing history rewriting remains in place; no additional LLM call was added. Repository-switch and reset tests cover isolation.

### Intent, retrieval, and answer mode

The HTTPX synchronous-flow question was classified as setup because it said “build”, and the lifecycle detector required both “request” and “response”. The old request-flow query expansion also injected FastAPI-specific terms including ASGI, routers, endpoints, and dependencies into generic HTTP client questions. Source selection then staged any `asgi` symbol as an entry point and prioritized that stage, which could elevate `ASGITransport` while filtering out the ordinary `HTTPTransport` path. This is a confirmed code-level selection bias that explains the reported ASGI choice; the historic live candidate ranks were not retained, so the exact rank that produced that answer cannot be recovered.

The `build`-means-setup rule and request-plus-response requirement have been removed. Process wording now detects request construction and dispatch without requiring “response”; explicit sync/async wording still constrains source ranking. Generic HTTP transport hints replaced framework-specific expansion, and stage-based answer-source selection was removed. Answers use a question-appropriate format instead of a forced architecture walkthrough.

The redirect explanation depends on same-file helper conditions. `_redirect_headers` calls `_same_origin` and `_is_https_redirect`; the latter calls `_port_or_default`. The checked-in HTTPX 0.28.1 source confirms Authorization is retained on the same-host HTTP-to-HTTPS upgrade only when the effective ports are 80 and 443. A bounded AST call-name lookup now adds up to three same-file helpers (at most two hops) from the existing source catalog, within the current source budget. No graph store or iterative repository-wide retrieval was added.

### Related-file descriptions and annotations

Previously, generic symbol-name stages could label a serializer as converting an endpoint return value into a response payload. Related-file descriptions now use available symbol type/signature metadata and omit a description when the source does not establish one. The UI renders the added metadata and leaves unsupported descriptions blank.

Python annotations now come from parsed executable AST nodes with the original snippet line offset applied. Comments, docstrings, and string literals cannot trigger control-flow annotations. Unsupported languages and invalid Python syntax produce no annotations; verified executable control flow retains them. No repository-wide reparsing or dependency was introduced.

## Regression and evaluation results

The focused conversation, generation-context, and evaluation-set tests passed: **42/42**. The evaluation-metric tests passed separately: **8/8**. The full backend suite passed: **175 tests, 0 failures, 62.786 seconds**. The first sandboxed full-suite attempt could not bind local integration-test sockets or perform temporary Git operations; the run completed successfully after the local test permissions were granted. The UI production build completed successfully (`npm run build`); its existing Browserslist database is old, but compilation succeeded.

The new evaluation set contains **40 cases** across pinned HTTPX 0.28.1, itsdangerous 2.2.0, FastAPI, and Django revisions; **32 development** and **8 held-out** cases. Dataset validation found no errors and all GitHub revision references parsed correctly. It includes expected facts, evidence paths, overview and pronoun questions, follow-ups, ambiguous questions, request flows, sync/async constraints, helper conditions, defaults, exceptions, and presentation cases.

With no history (37 comparable cases; the three multi-turn cases are excluded because planner-only runs do not invoke the rewrite model), baseline route accuracy was **31/37 (83.78%)** with **6 unnecessary clarifications**. The updated deterministic planner was **37/37 (100%)** with **0 unnecessary clarifications**. This is a planner-only comparison against the evaluation set's expected routes; it is not an answer-quality score. The remaining one expected clarification was preserved. The 3 history-dependent cases, full answer correctness/completeness/groundedness/citation scoring, and held-out answers could not be evaluated without the live retrieval and generation services.

## HTTPX trace and evidence limits

Qdrant is not configured in this environment and no local application index is present. Bedrock runtime DNS resolution is blocked. Consequently, an end-to-end run against the pinned repository could not produce the requested dense, BM25, path, fused, reranked, and final-source rankings or generated answers and citations. The earlier Bedrock attempt failed before generation. No such values are fabricated in the trace.

A local, credential-free oracle-context trace was saved outside the repository at `/private/tmp/code-compass-httpx-oracle-trace.json`. It records each question, deterministic route and intent, answer mode, exact prepared generation prompts and contexts, selected source definitions, and helper expansion. For the synchronous flow it includes `Client.get`, `Client.request`, transport selection/default construction, and related helpers. For the redirect it includes `_redirect_headers`, `_same_origin`, `_is_https_redirect`, and `_port_or_default`. The trace marks actual retrieval rankings, answer, and citations unavailable and labels these source definitions as oracle-selected, not application retrieval output.

No before/after Bedrock latency, token usage, or cost could be measured. Prompt construction was local; the oracle contexts were 8,609 characters for the request flow and 2,277 characters for the redirect case. The bounded helper expansion adds only a few source definitions when relevant. No extra generation call was introduced.

## Changed files

- `server/src/rag_system.py` — planner repository context, conservative ambiguity detection, intent and answer-mode updates, source-grounded related-file descriptions, sync/async ranking, and bounded helper expansion.
- `server/src/generation_context.py` — AST-based Python annotations with source-line mapping.
- `server/evals/metrics.py`, `server/evals/run_rag_eval.py` — answer-quality metrics, optional split selection, trace capture, and faithfulness judging disabled by default.
- `server/evals/natural_language_answer_quality.json` — 40-case pinned evaluation set.
- `server/tests/test_conversation_layer.py`, `server/tests/test_generation_context.py`, `server/tests/test_natural_language_eval_set.py` — defect regressions and evaluation-set validation.
- `server/tests/test_evaluation_metrics.py` remains compatible with older records that do not contain the new optional metrics.
- `ui/src/App.js` — displays source-backed symbol metadata and omits unsupported descriptions.
- `docs/evaluation.md` and this report — evaluation instructions, results, evidence, and limits.

## Deployment note

No image was rebuilt or published, and nothing was deployed. A future backend deployment needs a backend image rebuild because server code changed; the UI production bundle also needs to be rebuilt and redeployed because `ui/src/App.js` changed. This work stops at local validation for review.
