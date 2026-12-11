# Natural Answer Experience — Candidate Record

**Baseline:** `fad0b07f47afced581ba660f416342efb80bfa5b` plus the preserved annotation-only correction. The frozen answer-quality baseline is [`natural_language_answer_quality_baseline.md`](natural_language_answer_quality_baseline.md).

**Candidate:** implementation and prompts in this working tree; not yet scored. Do not interpret a code change or passing unit test as a measured answer-quality improvement.

## Product principle

Code Compass should feel like a knowledgeable developer who has read the repository. Retrieval should help it understand the repository; retrieval complexity should not force every response to look like an engineering report. Answers should match the question: direct for a simple fact, practical for usage, evidence-backed for behavior, and detailed when the user asks for a path through components. Keep this principle in portfolio and demonstration content.

## Frozen acceptance criteria

These criteria were set before candidate end-to-end scores were reviewed. The 40-case dataset, source pins, expected facts, exposed held-out split, and `answer-quality-v1` scoring rubric remain unchanged.

- Conversation planning: no unnecessary clarification among the 39 answerable cases; the one genuinely ambiguous case still receives a clarification; repository selection remains 40/40; history-dependent results do not fall below 2/3.
- Correctness: development normalized correctness remains at least 78.1%, original exposed held-out at least 78.6%; fully correct counts do not fall below 20/32 and 5/7 respectively. Inspect every incorrect answer and material source-condition omission. Do not accept a critical security/default/control-flow inaccuracy as an aggregate tradeoff.
- Completeness: fact coverage remains at least 73/92 in development and 16/19 in original held out. Report exact denominators and case changes.
- Grounding and citation: fact-level cited coverage remains at least 69/92 and 15/19. No citation is inferred merely because a source was retrieved. Manually review semantic support; report structural valid-range checks separately. Do not report claim-level precision unless every claim has been annotated.
- Presentation: the frozen 0–2 rubric is unchanged. Candidate averages should meet or exceed 87.9% development and 80.4% original held out; review simple factual answers and detailed walkthroughs individually for imposed or missing structure.
- Retrieval: because answer-source selection changed, rerun the pinned 120-question evaluation on its existing snapshots. Flag any Hit@1/5/8 decrease over 2 percentage points, any MRR@8 decrease over 0.02, and inspect query-level regressions. This is a guardrail, not an answer-correctness measure.
- Performance: compare matched generated-answer cases only under the same model, repository revisions, service route, and cache conditions. Report latency and token deltas; flag a greater than 20% increase in median total latency or input tokens for investigation. Separate deployed and local observations.
- Compatibility: backend tests pass; frontend production build succeeds; streaming citation validation and source-line navigation remain intact; response keys used by existing history remain present.

The independent eight-case reserve is a one-time final check after code, prompts, configuration, and these criteria are frozen. It must not drive a follow-up change in this candidate.

## Confirmed causes and implementation scope

The prior prompt required implementation-first teaching, preferred implementation files over repository documentation, told the model that implementation excerpts would always be displayed, and repeatedly favored execution paths. The payload always formed overview/explanation, implementation-snippet, and file sections. The UI labeled every answer “Repository overview” or “Implementation”, extracted a “Why this design” section, transformed arrow prose into a fixed flow diagram, and always displayed snippets and files. Thus rigid presentation came from generation instructions and frontend rendering; the response schema also carries fixed section fields for compatibility, but the revised UI no longer relies on them.

The backend citation validator used every retrieved source when the model supplied no valid citation. Related-file generation repeated that fallback and invented descriptions such as “Defines function …” from symbol names. Those were deterministic processing defects. The revised validator returns no citations for an uncited answer, and evidence lists are limited to source IDs actually cited. Existing response fields remain for stored histories and consumers.

Changes in the candidate are limited to:

- A question-responsive prompt with exact-condition, grounding, and citation guidance, without mandatory answer formats or display assumptions.
- Root README preference and a bounded README selection from the already indexed source catalog for repository-purpose questions.
- Two top-scoring query spans per long source instead of one, within the existing per-source context budget; helper expansion remains bounded and same-file.
- Citation-backed snippets and related-file records; symbol-name-only descriptions removed.
- Answer-first rendering, optional collapsed evidence, clickable inline citations to pinned source lines, and no automatic flow-diagram conversion.
- An answer-evidence selection version in retrieval cache identity. This bypasses old evidence through normal key versioning; it does not clear Redis or reindex repositories.
- A workflow-dispatch input named `publish_images`, an explicit publish-only description, and a summary recording source commit and immutable digests while stating that ECS was not updated.

## Deployment automation assessment

The existing workflow has no ECS deployment stage. The repository's Terraform provider configuration has no remote backend, and the local state is ignored workspace data. GitHub Actions therefore cannot safely plan against the authoritative state. No Terraform, IAM, state, task sizing, or cloud setting is changed here, and no approval job is added that could be mistaken for a completed deployment.

The current publication workflow used the `production` GitHub Environment before ECR publication. The candidate removes that job-level environment gate so the explicit publish-only action is not presented as a deployment approval. This makes `AWS_REGION`, `AWS_GITHUB_ROLE_ARN`, `ECR_CPU_REPOSITORY`, and `ECR_INFERENCE_REPOSITORY` repository-level Actions secrets prerequisites. OIDC and branch restrictions remain in the existing IAM trust policy. Repository settings are not inspectable from this checkout, so confirm the secrets' scope and GitHub environment rules in repository settings before relying on the changed workflow.

The requested *post-publication production deployment approval and Terraform apply* remain blocked until an authorized shared state backend and deployment credentials/inputs are available. The safe path is to approve a one-time migration of the existing authoritative state into an encrypted, locked, access-restricted remote backend, then configure a required-reviewer `production` Environment restricted to `v4`, and add a digest-only Terraform plan/apply job with a reviewed allowlist for the CPU ECS task definition/service, overlap prevention, stale-run protection, health/digest verification, and previous-digest rollback instructions. Do not initialize a new empty state or apply from a separate local state.

### Repository-owner setup

For image publication, add the four named values as **repository-level Actions secrets** (or revise the job to use an unprotected image-publisher Environment after verifying its OIDC trust subject). Dispatch `.github/workflows/ci-cd.yml` on `v4`, choose `publish_images=true`, and choose `cpu-only` or `cpu-and-inference`. `publish_images=false` runs CI without uploading images. The published digest and source commit appear in the run summary; successful publication does not alter ECS or SageMaker. The existing `github-deploy-role` trust policy in Terraform permits both the `v4` branch subject and the `production` environment subject, but its policy grants ECR publication actions only. Do not give it Terraform deployment permissions as a shortcut.

For a later protected deploy workflow, create GitHub Environment `production`, add at least one required reviewer, disable self-review where the repository plan allows it, and restrict deployment branches/tags to `v4`. Use no mutable image tags: pass the full CPU digest from the successful publish run. Store only required deployment inputs as environment secrets/variables, and use a least-privilege deployment role whose OIDC subject is the `production` Environment. The job must wait for approval after publication, serialize per production service, reject stale runs, generate a redacted and policy-checked plan from the migrated authoritative state, apply only after approval, and verify the deployed digest and ALB health. A CPU-only rollback is a new Terraform apply restoring the previous recorded `cpu_image_uri` digest. CPU-and-inference publication alone must never update the SageMaker model or endpoint; a later deployment path needs an explicit compatibility check and documented endpoint/model rollout order.

Those production approval controls and a rollback workflow are **not implemented** in this candidate because there is no shared Terraform state and the current role has no deployment permissions. The existing workflow cannot yet provide an approve/reject deployment button safely. Creating an Environment now would only gate an image-publish job and would be the wrong approval point.

## Candidate results

The candidate is the uncommitted working tree based on `fad0b07f47afced581ba660f416342efb80bfa5b`, plus the preserved annotation-only baseline correction. No images were built or published, no service was deployed, and no candidate model answer was collected.

Local validation:

- Backend full suite: **190 passed** on Python 3.11.16 in `/private/tmp/code-compass-eval-venv`. The first sandboxed run had seven local distributed-emulator socket-bind errors; rerunning with the requested local socket permission passed. The final full run includes the cache-only evaluation guard.
- Frontend component test: **1 passed**. Existing proxy/SSE Node tests: **5 passed**.
- Frontend production build: **passed**. CRA reported stale `caniuse-lite` data; no package upgrade was made.
- The component test covers answer markdown and pinned citation-link rendering; no browser-level interaction or visual-regression test was available for the collapsed evidence disclosure.
- `git diff --check`: passed.

End-to-end answer evaluation and the pinned 120-question retrieval comparison are **pending**, not failed quality checks. The existing runner could not be connected to its evaluation store: `QDRANT_URL` is unset and `server/.env` is absent. The read-only vector-count precheck stopped with “QDRANT_URL is required”; it made no Qdrant request and did not index or mutate data. The evaluator also requires authorized Bedrock credentials. The available local machine therefore cannot produce equivalent live retrieval traces, generated answers, held-out scores, token use, or service latency. A sandbox permission change alone will not supply the missing Qdrant endpoint/configuration.

| Candidate measurement | Result |
|---|---|
| Development answer cases | Pending; no live/local equivalent service path |
| Original exposed held-out cases | Pending |
| Independent eight-case reserve | Not run; preserved untouched for the one-time post-finalization evaluation |
| Correctness, fact coverage, groundedness, semantic citation alignment, presentation | No candidate measurements; no improvement claimed |
| Retrieval Hit@1/5/8 and MRR@8 | Pending. Reference baseline: 63.33%, 90.00%, 95.00%, 0.7457 |
| TTFT, retrieval/total latency, token consumption, incremental cost | Not measurable without the evaluation services |
| Representative generated simple/detailed answers | Unavailable; no model output was collected. The UI test string is only a rendering fixture and is not an application answer. |

No per-case candidate scores or raw answer traces exist to archive. The preserved baseline source-bearing artifacts are at the private location recorded above. Once the candidate is deployed and the existing pinned collection plus Bedrock access are available, save candidate results to a separate private archive directory, conduct the existing manual review, and run the reserve once. Do not tune against that reserve afterward.

### Post-deployment evaluation procedure

Use Python 3.11 with the existing evaluation dependencies and set only authorized local environment values for Qdrant, Bedrock, and pinned inference. Confirm the pinned evaluation snapshots exist before starting. The evaluator now aborts if `CODEBASE_RAG_REINDEX=0` is set and a snapshot is missing; it will not silently fall back to indexing. Run each original split sequentially at the existing one-request-at-a-time setting:

```bash
CODEBASE_RAG_REINDEX=0 \
CODEBASE_RAG_EVAL_SET=server/evals/natural_language_answer_quality.json \
CODEBASE_RAG_EVAL_SPLIT=development \
CODEBASE_RAG_ENABLE_FAITHFULNESS=0 \
CODEBASE_RAG_RAG_EVAL_OUTPUT=/private/tmp/code-compass-candidate-development.json \
python server/evals/run_rag_eval.py

CODEBASE_RAG_REINDEX=0 \
CODEBASE_RAG_EVAL_SET=server/evals/natural_language_answer_quality.json \
CODEBASE_RAG_EVAL_SPLIT=held_out \
CODEBASE_RAG_ENABLE_FAITHFULNESS=0 \
CODEBASE_RAG_RAG_EVAL_OUTPUT=/private/tmp/code-compass-candidate-held-out.json \
python server/evals/run_rag_eval.py
```

After freezing the candidate and confirming the original expected source snapshots, run the untouched reserve **once** by setting `CODEBASE_RAG_EVAL_SET=server/evals/natural_language_answer_quality_independent_holdout_v2.json`, `CODEBASE_RAG_EVAL_SPLIT=held_out`, and a distinct private output path. Do not inspect its questions or use its results to change this candidate. For retrieval, set `CODEBASE_RAG_REINDEX=0` and `CODEBASE_RAG_EVAL_OUTPUT` to a distinct private path, then run `python server/evals/run_eval.py` against its pinned Phase 2C set. Verify reported repository cache generations match the existing pinned manifest before accepting metrics. Keep all prompts, contexts, answers, credentials, and source-bearing traces outside Git.

### Interview summary

1. Retrieval relevance and answer correctness are separate: a relevant file can rank highly while the selected context omits the decisive branch, and a correct answer can still cite weakly aligned evidence.
2. Expected facts were frozen against exact repository revisions and supporting source paths in the 40-case set; the answer rubric was frozen before candidate scoring.
3. The prior baseline is 20/32 fully correct development answers and 5/7 fully correct answerable original held-out answers, with 73/92 and 16/19 expected facts covered. Candidate scores are still pending, so no quality gain is claimed.
4. Manual correctness uses the existing 0–2 rubric; completeness counts correctly explained facts; groundedness and citation support are compared with the exact context and source lines. Automated retrieval, citation-path, and keyword proxies remain separate.
5. The original held-out cases have been exposed. A separately frozen eight-case reserve remains unrun and is intended for one post-finalization check only.
6. Baseline traces showed failures at several stages: irrelevant overview retrieval, wrong subsystem/source selection, narrow context for long code, prompt-forced structure, and citation fallback that confused retrieved sources with cited evidence.
7. This candidate removes those structural causes and has passing local deterministic/backend/frontend checks, but answer correctness, completeness, presentation, citations, retrieval regression, latency, tokens, and cost remain unmeasured.
8. Limits include the small evaluation set, prior held-out exposure, mixed live/local provenance in the baseline, and the unavailable local Qdrant/Bedrock evaluation configuration.

## Reproduction and private artifacts

The previous baseline and source-bearing traces were checkpointed outside the repository at `/Users/sivasanker/.codex/evaluation-archive/code-compass-baseline-2026-12-11`. Working candidate traces belong in a separate dated directory under that private archive; do not commit raw prompts, code context, or credentials.

After the candidate evaluation environment is confirmed, reuse the frozen split commands in the baseline report with `CODEBASE_RAG_REINDEX=0` and `CODEBASE_RAG_ENABLE_FAITHFULNESS=0`. Save the full raw outputs privately. The 120-question runner and the independent reserve may run only after candidate implementation/config and acceptance criteria are finalized. Run the reserve once and do not tune on its result.
