# Answer-quality dataset source audit

Reviewed on 2026-12-12. This audit covers the answer-quality datasets and the Bedrock judge implementation. The deployed API answers were captured; judge scoring was blocked because the deployed API does not return the exact context assembled for generation.

## Dataset inventory

| File | Cases | Split and exposure | Repository distribution |
|---|---:|---|---|
| `server/evals/natural_language_answer_quality.json` | 40 | 32 development; 8 held-out, all previously exposed | 10 each: HTTPX, itsdangerous, FastAPI, Django |
| `server/evals/natural_language_answer_quality_independent_holdout_v2.json` | 10 | Exposed by prior candidate/local evaluation; retained as historical held-out | HTTPX 3, itsdangerous 2, FastAPI 2, Django 3 |
| `server/evals/natural_language_answer_quality_independent_holdout_v3.json` | 8 | Fresh held-out; captured against the current deployed image, but no judge scores | HTTPX 4, itsdangerous 4 |
| **Combined** | **58** | **32 development; 18 exposed held-out; 8 fresh held-out** | HTTPX 17, itsdangerous 16, FastAPI 12, Django 13 |

The original eight held-out cases and all ten v2 cases remain labeled exposed; neither is presented as a blind result. V3 was authored after those exposures, and its questions are not in either earlier dataset. V3's answers were generated once against the deployed task definition recorded in the frozen baseline artifact. It must not be used for further tuning.

## Source and annotation changes

- Checked all four repository commits against the pinned source checkouts. The primary dataset pins match. Corrected a mistyped FastAPI commit in the independent holdout.
- Added inclusive source line ranges to each expected fact across all three datasets and checked that every evidence path exists and each range is within the file at the pinned revision.
- Corrected the itsdangerous overview citation from nonexistent `README.rst` to `README.md`.
- Rewrote the Django repository overview question and facts to match statements made by its README instead of asserting unsupported repository-layout claims.
- Removed the unrelated `max_redirects` detail from the HTTPX redirect-default question and the unrelated key-derivation fact from the itsdangerous salt/digest question.
- Moved conversation-resolution criteria out of source-grounded expected facts and into `conversation_requirement`, since conversation history is evidenced by the turns rather than repository code.
- Added eight fresh held-out cases in v3, covering response-stream conditions, client transport lifecycle, request setup order, conversational follow-up, signer fallback ordering, expired timed signatures, unsafe loading, and multiple secret-key verification.
- Added judge guidance for semantic correctness, faithfulness, completeness, and relevance. Equivalent wording and clear presentation are acceptable; keyword lists and presentation hints are diagnostic, not required answer text.

No case ID was removed. The primary set retains its 40 IDs and historical 32/8 split. The itsdangerous overview wording was changed to remove the only exact duplicate question text across repositories. V2 remains a ten-case exposed reserve; V3 adds eight fresh held-out cases.

## Coverage

The combined set covers repository and framework overviews, public API behavior, defaults, error behavior, implementation details, cross-file request/dependency flows, synchronous and asynchronous paths, conditional branches and boundary behavior, resource cleanup, and conversational follow-ups. It retains one intentionally ambiguous case whose expected behavior is clarification. The development set has 32 cases; the fresh v3 held-out set has eight cases across two currently indexed repositories; every case pins an exact commit and line-level evidence.

Expected facts define essential semantic content rather than one canonical answer string. `ground_truth` is a concise reference answer. An evaluator should score the response against the facts and source ranges, accept paraphrases and clear alternative formats, and assess unsupported material claims separately for faithfulness. `must_include_any`, route diagnostics, and path-match signals are not judge requirements.

## Validation limits

A static validation pass confirmed JSON parsing, repository commit equality, repository-relative evidence paths, inclusive line-range bounds, fact coverage by evidence entries, case counts, and split counts. The deployed answer capture and the judge limitation are recorded in [the frozen baseline report](natural_language_answer_quality_baseline.md). No judge/manual agreement study was possible because exact generation context is absent from the deployed API response.
