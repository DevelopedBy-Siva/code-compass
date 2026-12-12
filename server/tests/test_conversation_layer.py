import json
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from threading import RLock


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from src.rag_system import CodebaseRAGSystem, Repository


class _FakeBedrock:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        text = self.responses.pop(0)
        return {
            "output": {"message": {"content": [{"text": text}]}},
            "stopReason": "stop",
        }


def _repository(status="indexed", owner="example", name="project", repo_id=1):
    return Repository(
        id=repo_id,
        github_url=f"session::github:{owner}/{name}@main",
        source_url=f"https://github.com/{owner}/{name}",
        session_key="test-session",
        session_expires_at=datetime.utcnow() + timedelta(hours=1),
        owner=owner,
        name=name,
        status=status,
    )


class ConversationPlanningTests(unittest.TestCase):
    def test_greeting_is_classified_without_calling_bedrock(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        system.llm_client = _FakeBedrock([])

        plan = system._plan_conversation("Hello!", [])

        self.assertEqual(plan.route, "casual")
        self.assertEqual(system.llm_client.calls, [])

    def test_greeting_bypasses_repository_readiness_and_retrieval(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        repo = _repository(status="queued")
        system.repo_lock = RLock()
        system.repositories = {repo.id: repo}
        system.repo_chunks = {}
        system.indexing_progress = {}
        system.cancelled_repo_ids = set()
        system.session_ttl_minutes = 120

        result = system.answer_question(
            repo_id=repo.id,
            session_key=repo.session_key,
            question="Hi",
        )

        self.assertEqual(result["response_type"], "casual")
        self.assertEqual(result["sources"], [])

    def test_unanchored_pronoun_gets_targeted_clarification(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)

        plan = system._plan_conversation("How does it work?", [])

        self.assertEqual(plan.route, "clarify")
        self.assertIn("“it”", plan.clarification_question)
        self.assertNotIn("unclear", plan.clarification_question.lower())

    def test_active_repository_resolves_overview_and_vague_work_question(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        repo = _repository(owner="pallets", name="itsdangerous")

        overview = system._plan_conversation(
            "What does this library do?",
            [],
            repository=repo,
        )
        vague_overview = system._plan_conversation(
            "How does it work?",
            [],
            repository=repo,
        )

        self.assertEqual(overview.route, "retrieve")
        self.assertEqual(overview.rewritten_query, "What does this repository do?")
        self.assertEqual(CodebaseRAGSystem._question_intent(overview.rewritten_query), "overview")
        self.assertEqual(vague_overview.route, "retrieve")
        self.assertEqual(
            vague_overview.rewritten_query,
            "What does this repository do and how does it work?",
        )

    def test_explicit_behavior_and_possessive_questions_do_not_clarify(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        repo = _repository(owner="encode", name="httpx")
        system.llm_client = _FakeBedrock([])

        questions = (
            "How does it detect modified data?",
            "How does HTTPX's synchronous Client.get() build and send a request through its default HTTP transport?",
        )
        for question in questions:
            with self.subTest(question=question):
                plan = system._plan_conversation(question, [], repository=repo)
                self.assertEqual(plan.route, "retrieve")
        self.assertEqual(system.llm_client.calls, [])

    def test_unresolved_location_and_two_component_references_still_clarify(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        repo = _repository()

        for question in ("Where is it implemented?", "How does it connect them?"):
            with self.subTest(question=question):
                plan = system._plan_conversation(question, [], repository=repo)
                self.assertEqual(plan.route, "clarify")

    def test_vague_work_follow_up_uses_history_and_selected_repository(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        system.llm_model = "test-model"
        system.llm_client = _FakeBedrock(
            [
                json.dumps(
                    {
                        "rewritten_query": "How does TimestampSigner reject expired signatures?",
                        "needs_clarification": False,
                        "clarification_question": "",
                    }
                )
            ]
        )
        repo = _repository(owner="pallets", name="itsdangerous")
        history = [
            {"role": "user", "content": "How does TimestampSigner check signed values?"},
            {"role": "assistant", "content": "TimestampSigner validates the timestamp and signature."},
        ]

        plan = system._plan_conversation(
            "How does it work?",
            history,
            repository=repo,
        )

        self.assertEqual(plan.route, "retrieve")
        self.assertIn("TimestampSigner", plan.rewritten_query)
        self.assertIn("Selected repository:\npallets/itsdangerous", plan.rewrite_prompt)

    def test_repository_switch_and_reset_use_only_current_repository_context(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        repo_a = _repository(owner="pallets", name="itsdangerous", repo_id=1)
        repo_b = _repository(owner="encode", name="httpx", repo_id=2)

        after_switch = system._plan_conversation(
            "How does it work?",
            [],
            repository=repo_b,
        )
        after_reset = system._plan_conversation(
            "How does it work?",
            [],
            repository=repo_a,
        )

        self.assertEqual(after_switch.route, "retrieve")
        self.assertEqual(after_reset.route, "retrieve")
        self.assertIn("repository", after_switch.rewritten_query)
        self.assertNotIn(repo_a.name, after_switch.rewritten_query)
        self.assertNotIn(repo_b.name, after_reset.rewritten_query)

    def test_answer_question_does_not_return_early_clarifications_for_resolved_questions(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        repo = _repository(status="queued", owner="encode", name="httpx")
        system.repo_lock = RLock()
        system.repositories = {repo.id: repo}
        system.repo_chunks = {}
        system.indexing_progress = {}
        system.cancelled_repo_ids = set()
        system.session_ttl_minutes = 120
        system.llm_client = _FakeBedrock([])

        for question in (
            "What does this library do?",
            "How does it work?",
            "How does it detect modified data?",
            "How does HTTPX's synchronous Client.get() send a request through its default HTTP transport?",
        ):
            with self.subTest(question=question):
                with self.assertRaisesRegex(ValueError, "Repository is not ready"):
                    system.answer_question(repo.id, repo.session_key, question)
        self.assertEqual(system.llm_client.calls, [])

    def test_follow_up_is_rewritten_from_recent_history(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        system.llm_model = "test-model"
        system.llm_client = _FakeBedrock(
            [
                json.dumps(
                    {
                        "rewritten_query": (
                            "How does the authentication middleware validate tokens?"
                        ),
                        "needs_clarification": False,
                        "clarification_question": "",
                    }
                )
            ]
        )
        history = [
            {
                "role": "user",
                "content": "Where is the authentication middleware defined?",
            },
            {
                "role": "assistant",
                "content": (
                    "The authentication middleware is defined in src/auth.py and "
                    "runs before protected request handlers."
                ),
            },
        ]

        plan = system._plan_conversation("What about that?", history)

        self.assertEqual(plan.route, "retrieve")
        self.assertEqual(
            plan.rewritten_query,
            "How does the authentication middleware validate tokens?",
        )
        self.assertIn("Recent conversation", plan.rewrite_prompt)

    def test_generic_model_clarification_is_replaced_with_targeted_question(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        system.llm_model = "test-model"
        system.llm_client = _FakeBedrock(
            [
                json.dumps(
                    {
                        "rewritten_query": "",
                        "needs_clarification": True,
                        "clarification_question": "Could you clarify what you mean?",
                    }
                )
            ]
        )
        history = [
            {"role": "user", "content": "Explain authentication and sessions."}
        ]

        plan = system._plan_conversation("How does it work?", history)

        self.assertEqual(plan.route, "clarify")
        self.assertIn("component, file, or behavior", plan.clarification_question)

    def test_repository_reference_is_not_treated_as_ambiguous(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)

        plan = system._plan_conversation("What does this repository do?", [])

        self.assertEqual(plan.route, "retrieve")
        self.assertEqual(plan.rewritten_query, "What does this repository do?")

    def test_relative_that_does_not_trigger_follow_up_rewriting(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)

        plan = system._plan_conversation(
            "How does the middleware that validates tokens work?",
            [],
        )

        self.assertEqual(plan.route, "retrieve")

    def test_elliptical_follow_up_without_history_requests_context(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)

        plan = system._plan_conversation("Where exactly?", [])

        self.assertEqual(plan.route, "clarify")
        self.assertIn("earlier component", plan.clarification_question)


class AnswerExperienceTests(unittest.TestCase):
    def test_prompt_is_question_responsive_and_payload_keeps_compatibility_fields(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        system.llm_model = "test-model"
        system.indexing_progress = {}
        presented_answer = (
            "`handle_request` in `app.py` owns the HTTP-to-service handoff. [1]\n\n"
            "1. It reads the request payload. [1]\n"
            "2. It passes that payload to `service.run` and returns the result. [1]"
        )
        system.llm_client = _FakeBedrock([presented_answer])
        trace = {}
        source = {
            "file_path": "app.py",
            "language": "python",
            "symbol_name": "handle_request",
            "symbol_type": "function_definition",
            "line_start": 1,
            "line_end": 4,
            "signature": "def handle_request(request):",
            "content": "def handle_request(request):\n    payload = request.json()\n    result = service.run(payload)\n    return result",
            "semantic_score": 0.9,
            "bm25_score": 1.0,
            "rrf_score": 0.03,
            "rerank_score": 0.8,
        }

        result = system._generate_answer(
            _repository(),
            "Where is handle_request implemented?",
            [source],
            rewritten_query="Where is handle_request implemented?",
            trace=trace,
        )

        self.assertEqual(result["answer"], result["direct_answer"])
        self.assertEqual(result["answer_mode"], "implementation")
        self.assertIn("owns the HTTP-to-service handoff", result["direct_answer"])
        self.assertEqual(result["implementation_snippets"][0]["file_path"], "app.py")
        self.assertEqual(result["related_files"][0]["file_path"], "app.py")
        self.assertEqual(
            [section["title"] for section in result["answer_sections"]],
            ["Explanation", "Relevant implementation", "Related files"],
        )
        self.assertIn("Answer the user's actual question", trace["final_prompt"])
        self.assertNotIn("Available implementation excerpts", trace["final_prompt"])
        self.assertNotIn("Relevant implementation", trace["final_prompt"])
        self.assertIn("Standalone interpretation", trace["final_prompt"])
        self.assertIn("def handle_request(request):", trace["generation_context"])
        self.assertEqual(
            trace["generation_context_stats"]["total_content_budget"],
            1500,
        )

    def test_answer_mode_matches_the_question_shape(self):
        cases = {
            "How do invalid requests flow through validation?": "implementation",
            "How is the timeout configured?": "configuration",
            "Why does token validation keep failing?": "debugging",
            "Where is the request handler implemented?": "implementation",
            "What does this repository do?": "architecture",
        }

        for question, expected_mode in cases.items():
            with self.subTest(question=question):
                self.assertEqual(
                    CodebaseRAGSystem._answer_mode(question),
                    expected_mode,
                )

    def test_request_process_classifier_does_not_require_response_word(self):
        sync_question = (
            "How does the synchronous client build and send a request through "
            "its default transport?"
        )
        async_question = "How does the asynchronous client send a request through its transport?"

        self.assertTrue(CodebaseRAGSystem._is_request_lifecycle_question(sync_question))
        self.assertTrue(CodebaseRAGSystem._is_cross_file_question(sync_question))
        self.assertEqual(CodebaseRAGSystem._question_intent(sync_question), "cross_file")
        self.assertEqual(CodebaseRAGSystem._question_intent(async_question), "cross_file")
        self.assertEqual(CodebaseRAGSystem._answer_mode(sync_question), "implementation")
        expanded = CodebaseRAGSystem.__new__(CodebaseRAGSystem)._expand_query_for_intent(
            sync_question
        )
        self.assertIn("request construction", expanded)
        self.assertIn("transport selection", expanded)
        self.assertIn("synchronous client", expanded)
        self.assertNotIn("ASGI", expanded)

    def test_explicit_sync_constraint_ranks_sync_implementation_over_async(self):
        question = "How does synchronous Client.get send a request?"
        sources = [
            {
                "id": "async-get",
                "file_path": "httpx/_client.py",
                "symbol_name": "AsyncClient.get",
                "symbol_type": "function_definition",
                "signature": "async def get(self, url):",
                "final_score": 0.8,
            },
            {
                "id": "asgi-transport",
                "file_path": "httpx/_transports/asgi.py",
                "symbol_name": "ASGITransport.handle_async_request",
                "symbol_type": "function_definition",
                "signature": "async def handle_async_request(self, request):",
                "final_score": 0.8,
            },
            {
                "id": "sync-get",
                "file_path": "httpx/_client.py",
                "symbol_name": "Client.get",
                "symbol_type": "function_definition",
                "signature": "def get(self, url):",
                "final_score": 0.8,
            },
            {
                "id": "http-transport",
                "file_path": "httpx/_transports/default.py",
                "symbol_name": "HTTPTransport.handle_request",
                "symbol_type": "function_definition",
                "signature": "def handle_request(self, request):",
                "final_score": 0.8,
            },
        ]

        ranked = CodebaseRAGSystem._rank_sources_for_answer(question, sources)
        selected = CodebaseRAGSystem.__new__(CodebaseRAGSystem)._select_answer_sources(
            question,
            sources,
            top_k=4,
        )

        self.assertIn(ranked[0]["symbol_name"], {"Client.get", "HTTPTransport.handle_request"})
        self.assertIn(selected[0]["symbol_name"], {"Client.get", "HTTPTransport.handle_request"})

    def test_repository_overview_can_select_an_indexed_root_readme(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        retrieved = [
            {
                "id": "contributing",
                "file_path": "docs/contributing.md",
                "symbol_name": "contributing",
                "symbol_type": "file_overview",
                "content": "Contribution instructions.",
                "final_score": 1.0,
            },
            {
                "id": "policy",
                "file_path": "docs/policy.md",
                "symbol_name": "policy",
                "symbol_type": "file_overview",
                "content": "Project policy.",
                "final_score": 0.9,
            },
        ]
        catalog = [
            {
                "id": "readme",
                "file_path": "README.md",
                "symbol_name": "README.md:overview",
                "symbol_type": "file_overview",
                "content": "A concise description of the library and its main capabilities.",
            }
        ]

        selected = system._select_answer_sources(
            "What does this repository do?", retrieved, 2, source_catalog=catalog
        )

        self.assertIn("README.md", [source["file_path"] for source in selected])

    def test_final_snippets_only_include_sources_cited_by_the_answer(self):
        sources = [
            {
                "id": "used",
                "file_path": "src/used.py",
                "symbol_name": "used",
                "symbol_type": "function_definition",
                "signature": "def used():",
                "content": "def used():\n    return 1",
                "line_start": 1,
                "final_score": 0.5,
            },
            {
                "id": "unused",
                "file_path": "src/unused.py",
                "symbol_name": "unused",
                "symbol_type": "function_definition",
                "signature": "def unused():",
                "content": "def unused():\n    return 2",
                "line_start": 1,
                "final_score": 1.0,
            },
        ]

        snippets = CodebaseRAGSystem._select_implementation_snippets(
            "Where is the value calculated?", sources, "It returns one. [1]"
        )

        self.assertEqual([snippet["file_path"] for snippet in snippets], ["src/used.py"])

    def test_request_flow_expands_bounded_same_file_helper_definitions(self):
        redirect = {
            "id": "redirect-headers",
            "file_path": "httpx/_client.py",
            "symbol_name": "BaseClient._redirect_headers",
            "symbol_type": "function_definition",
            "signature": "def _redirect_headers(self, request, url, method):",
            "content": "def _redirect_headers(self, request, url, method):\n    if not _is_https_redirect(request.url, url):\n        headers.pop('Authorization', None)\n    return headers",
        }
        upgrade = {
            "id": "https-redirect",
            "file_path": "httpx/_client.py",
            "symbol_name": "_is_https_redirect",
            "symbol_type": "function_definition",
            "signature": "def _is_https_redirect(url, location):",
            "content": "def _is_https_redirect(url, location):\n    return url.host == location.host and _port_or_default(url) == 80 and _port_or_default(location) == 443",
        }
        default_port = {
            "id": "port-default",
            "file_path": "httpx/_client.py",
            "symbol_name": "_port_or_default",
            "symbol_type": "function_definition",
            "signature": "def _port_or_default(url):",
            "content": "def _port_or_default(url):\n    if url.port is not None:\n        return url.port\n    if url.scheme == 'https':\n        return 443\n    if url.scheme == 'http':\n        return 80\n    return None",
        }
        unrelated = {
            "id": "client-request",
            "file_path": "httpx/_api.py",
            "symbol_name": "Client.request",
            "symbol_type": "function_definition",
            "signature": "def request(self, method, url):",
            "content": "def request(self, method, url):\n    return self.send(request)",
        }
        selected, expansions = CodebaseRAGSystem._expand_answer_helpers(
            "When does a redirect preserve Authorization?",
            [redirect, unrelated],
            [redirect, upgrade, default_port, unrelated],
            top_k=3,
        )

        self.assertEqual(
            {source["symbol_name"] for source in selected},
            {"BaseClient._redirect_headers", "_is_https_redirect", "_port_or_default"},
        )
        self.assertEqual([item["depth"] for item in expansions], [1, 2])

    def test_same_file_helper_lookup_respects_client_class_scope(self):
        client_get = {
            "id": "client-get",
            "file_path": "httpx/_client.py",
            "symbol_name": "Client.get",
            "symbol_type": "function_definition",
            "signature": "def get(self, url):",
            "content": "def get(self, url):\n    return self.request('GET', url)",
        }
        sync_request = {
            "id": "client-request",
            "file_path": "httpx/_client.py",
            "symbol_name": "Client.request",
            "symbol_type": "function_definition",
            "signature": "def request(self, method, url):",
            "content": "def request(self, method, url):\n    return self.send(request)",
        }
        async_request = {
            "id": "async-request",
            "file_path": "httpx/_client.py",
            "symbol_name": "AsyncClient.request",
            "symbol_type": "function_definition",
            "signature": "async def request(self, method, url):",
            "content": "async def request(self, method, url):\n    return await self.send(request)",
        }

        selected, expansions = CodebaseRAGSystem._expand_answer_helpers(
            "How does the synchronous Client.get method send a request?",
            [client_get],
            [client_get, sync_request, async_request],
            top_k=2,
        )

        self.assertEqual([source["symbol_name"] for source in selected], ["Client.get", "Client.request"])
        self.assertEqual(expansions[0]["symbol_name"], "Client.request")

    def test_build_alone_does_not_select_setup_intent(self):
        self.assertEqual(
            CodebaseRAGSystem._question_intent("How does this client build a request?"),
            "cross_file",
        )

    def test_related_files_are_derived_from_retrieved_sources(self):
        sources = [
            {
                "file_path": "src/settings.py",
                "symbol_name": "REQUEST_TIMEOUT",
                "symbol_type": "assignment",
            },
            {
                "file_path": "tests/test_settings.py",
                "symbol_name": "test_timeout",
                "symbol_type": "function_definition",
            },
        ]

        related = CodebaseRAGSystem._build_related_files(
            "How is the request timeout configured?",
            sources,
            "The default is defined here. [1]",
        )

        self.assertEqual([item["file_path"] for item in related], ["src/settings.py"])
        self.assertNotIn("description", related[0])
        self.assertEqual(related[0]["symbol_name"], "REQUEST_TIMEOUT")
        self.assertEqual(related[0]["symbol_type"], "assignment")

    def test_related_files_follow_flow_order_and_skip_examples(self):
        sources = [
            {
                "file_path": "fastapi/exception_handlers.py",
                "symbol_name": "request_validation_exception_handler",
                "symbol_type": "function_definition",
                "content": "return JSONResponse(status_code=422, content=exc.errors())",
            },
            {
                "file_path": "docs_src/tutorial004.py",
                "symbol_name": "tutorial004",
                "symbol_type": "function_definition",
            },
            {
                "file_path": "fastapi/routing.py",
                "symbol_name": "get_request_handler",
                "symbol_type": "function_definition",
                "content": (
                    "solved_result = await solve_dependencies(request=request)\n"
                    "errors = solved_result.errors\n"
                    "raw_response = await run_endpoint_function(...)"
                ),
            },
            {
                "file_path": "fastapi/exceptions.py",
                "symbol_name": "RequestValidationError",
                "symbol_type": "class_definition",
            },
        ]

        related = CodebaseRAGSystem._build_related_files(
            "How are invalid requests converted into HTTP responses?",
            sources,
            "The flow starts in routing. [3] It raises an exception. [4] "
            "The handler renders the response. [1]",
        )

        self.assertEqual(
            [item["file_path"] for item in related],
            [
                "fastapi/routing.py",
                "fastapi/exceptions.py",
                "fastapi/exception_handlers.py",
            ],
        )
        self.assertTrue(all("description" not in item for item in related))

    def test_retrieved_sources_are_not_reported_as_citations_without_model_references(self):
        sources = [
            {"file_path": "src/a.py", "line_start": 1, "line_end": 4},
            {"file_path": "src/b.py", "line_start": 8, "line_end": 12},
        ]

        answer, citations = CodebaseRAGSystem._attach_citations(
            "An uncited answer.", sources
        )

        self.assertEqual(answer, "An uncited answer.")
        self.assertEqual(citations, [])

    def test_invalid_citation_numbers_are_dropped_without_fabricating_sources(self):
        sources = [
            {"file_path": "src/a.py", "line_start": 1, "line_end": 4},
            {"file_path": "src/b.py", "line_start": 8, "line_end": 12},
        ]

        answer, citations = CodebaseRAGSystem._attach_citations(
            "Supported [1], invalid [9].", sources
        )

        self.assertEqual(answer, "Supported [1], invalid.")
        self.assertEqual([citation["source"] for citation in citations], [1])

    def test_related_file_descriptions_do_not_guess_endpoint_semantics(self):
        source = {
            "file_path": "itsdangerous/serializer.py",
            "symbol_name": "serializer.py:module-overview",
            "symbol_type": "module_overview",
            "content": "class Serializer: ...",
        }

        self.assertIsNone(CodebaseRAGSystem._default_related_file_description(source))

    def test_snippets_follow_the_explanations_citation_order(self):
        snippets = [
            {"source": 1, "file_path": "exception_handlers.py"},
            {"source": 3, "file_path": "routing.py"},
        ]

        ordered = CodebaseRAGSystem._order_by_citations(
            snippets,
            "Request processing starts in routing. [3] Failures reach the handler. [1]",
        )

        self.assertEqual(
            [snippet["file_path"] for snippet in ordered],
            ["routing.py", "exception_handlers.py"],
        )

    def test_snippet_is_centered_with_surrounding_context(self):
        content = "\n".join(f"line {index}" for index in range(1, 51))
        source = {
            "file_path": "src/service.py",
            "language": "python",
            "symbol_name": "target_handler",
            "line_start": 100,
            "signature": "def target_handler():",
            "content": content.replace("line 27", "def target_handler():"),
        }

        snippet = CodebaseRAGSystem._extract_display_snippet(source)

        self.assertLessEqual(len(snippet["code"].splitlines()), 28)
        self.assertIn("def target_handler():", snippet["code"])
        self.assertTrue(snippet["expandable"])
        self.assertLessEqual(len(snippet["expanded_code"].splitlines()), 70)

    def test_implementation_sources_rank_above_tests_and_docs(self):
        sources = [
            {
                "id": "docs",
                "file_path": "README.md",
                "language": "text",
                "symbol_type": "fallback_chunk",
                "final_score": 1.0,
            },
            {
                "id": "test",
                "file_path": "tests/test_service.py",
                "language": "python",
                "symbol_type": "function_definition",
                "final_score": 0.9,
            },
            {
                "id": "impl",
                "file_path": "src/service.py",
                "language": "python",
                "symbol_type": "function_definition",
                "final_score": 0.8,
            },
        ]

        ranked = CodebaseRAGSystem._rank_sources_for_answer(
            "How is the service implemented?",
            sources,
        )

        self.assertEqual(ranked[0]["id"], "impl")
        self.assertEqual(ranked[-1]["id"], "test")

    def test_paragraph_citation_grouping_removes_redundant_same_source_markers(self):
        sources = [
            {"file_path": "httpx/_client.py", "symbol_name": "Client.send", "line_start": 10, "line_end": 40},
            {"file_path": "httpx/_transports/default.py", "symbol_name": "HTTPTransport.handle_request", "line_start": 50, "line_end": 80},
        ]

        answer_before_period, citations = CodebaseRAGSystem._attach_citations(
            "Client.send() starts the request [1]. "
            "It resolves timeouts and auth [1]. "
            "Then _send_single_request() selects a transport [1][1].",
            sources,
        )
        self.assertEqual(
            answer_before_period,
            "Client.send() starts the request. "
            "It resolves timeouts and auth. "
            "Then _send_single_request() selects a transport [1].",
        )
        self.assertEqual([c["source"] for c in citations], [1])
        self.assertEqual(citations[0]["location"], "httpx/_client.py:10-40")

        answer_after_period, citations_after = CodebaseRAGSystem._attach_citations(
            "Client.send() starts the request. [1] It validates client state. [1]",
            sources,
        )
        self.assertEqual(
            answer_after_period,
            "Client.send() starts the request. It validates client state. [1]",
        )
        self.assertEqual([c["source"] for c in citations_after], [1])

    def test_different_sources_remain_distinguished_and_claim_mapping_stays_accurate(self):
        sources = [
            {"file_path": "httpx/_client.py", "symbol_name": "Client.send", "line_start": 10, "line_end": 40},
            {"file_path": "httpx/_transports/base.py", "symbol_name": "BaseTransport.handle_request", "line_start": 14, "line_end": 30},
        ]

        text = (
            "Client.send() initiates the synchronous request [1]. "
            "It sets the timeout before dispatching [1]. "
            "BaseTransport defines the handle_request interface [2]. "
            "Client.send() closes the response on read failure [1]."
        )
        cleaned, citations = CodebaseRAGSystem._attach_citations(text, sources)

        self.assertEqual(
            cleaned,
            "Client.send() initiates the synchronous request. "
            "It sets the timeout before dispatching [1]. "
            "BaseTransport defines the handle_request interface [2]. "
            "Client.send() closes the response on read failure [1].",
        )
        self.assertEqual([c["source"] for c in citations], [1, 2])
        self.assertEqual(citations[0]["file_path"], "httpx/_client.py")
        self.assertEqual(citations[1]["file_path"], "httpx/_transports/base.py")

    def test_list_items_compact_consecutive_same_source_and_preserve_mixed_sources(self):
        sources = [
            {"file_path": "httpx/_client.py", "symbol_name": "Client.send", "line_start": 10, "line_end": 40},
            {"file_path": "httpx/_transports/default.py", "symbol_name": "HTTPTransport.handle_request", "line_start": 50, "line_end": 80},
        ]

        same_source_list = (
            "- Checks whether the client is closed [1].\n"
            "- Resolves follow_redirects [1].\n"
            "- Calls _send_handling_auth() [1]."
        )
        cleaned_same, citations_same = CodebaseRAGSystem._attach_citations(same_source_list, sources)
        self.assertEqual(
            cleaned_same,
            "- Checks whether the client is closed.\n"
            "- Resolves follow_redirects.\n"
            "- Calls _send_handling_auth() [1].",
        )
        self.assertEqual([c["source"] for c in citations_same], [1])

        mixed_list = (
            "1. Client.send() starts the request [1].\n"
            "2. HTTPTransport.handle_request() dispatches via the pool [2]."
        )
        cleaned_mixed, citations_mixed = CodebaseRAGSystem._attach_citations(mixed_list, sources)
        self.assertEqual(cleaned_mixed, mixed_list)
        self.assertEqual([c["source"] for c in citations_mixed], [1, 2])

    def test_citation_compaction_preserves_code_and_rejects_unsupported_numbers(self):
        sources = [
            {"file_path": "src/a.py", "symbol_name": "alpha", "line_start": 1, "line_end": 5},
            {"file_path": "src/b.py", "symbol_name": "beta", "line_start": 6, "line_end": 12},
        ]
        text = (
            "Use `arr[1]` when indexing [2]. It returns early [2]. Invalid claim [9].\n\n"
            "```python\nvalue = items[1]\nother = items[2]\n```"
        )
        cleaned, citations = CodebaseRAGSystem._attach_citations(text, sources)
        self.assertIn("`arr[1]`", cleaned)
        self.assertNotIn("[9]", cleaned)
        self.assertIn("Use `arr[1]` when indexing. It returns early [2]. Invalid claim.", cleaned)
        self.assertIn("value = items[1]\nother = items[2]", cleaned)
        # Note: code block contains [1] and [2], while prose cites [2]. Verify [9] rejected and ordering deterministic.
        self.assertEqual([c["source"] for c in citations], sorted(c["source"] for c in citations))
        self.assertNotIn(9, [c["source"] for c in citations])

    def test_source_evidence_and_prompt_readability_instructions_remain_intact(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        system.llm_model = "test-model"
        system.indexing_progress = {}
        system.llm_client = _FakeBedrock([
            "Client.send() delegates through auth and redirect handling [2]. "
            "It reaches _send_single_request() [2]. "
            "Finally, HTTPTransport.handle_request() sends the request [1]."
        ])
        trace = {}
        sources = [
            {
                "id": "transport",
                "file_path": "httpx/_transports/default.py",
                "language": "python",
                "symbol_name": "HTTPTransport.handle_request",
                "symbol_type": "function_definition",
                "line_start": 100,
                "line_end": 115,
                "signature": "def handle_request(self, request):",
                "content": "def handle_request(self, request):\n    return self._pool.handle_request(request)",
                "semantic_score": 0.9,
                "bm25_score": 0.8,
                "rrf_score": 0.03,
                "rerank_score": 0.9,
            },
            {
                "id": "client-send",
                "file_path": "httpx/_client.py",
                "language": "python",
                "symbol_name": "Client.send",
                "symbol_type": "function_definition",
                "line_start": 879,
                "line_end": 920,
                "signature": "def send(self, request):",
                "content": "def send(self, request):\n    return self._send_handling_auth(request)",
                "semantic_score": 0.85,
                "bm25_score": 0.9,
                "rrf_score": 0.03,
                "rerank_score": 0.85,
            },
        ]

        result = system._generate_answer(
            _repository(),
            "How does Client.send() reach HTTPTransport.handle_request()?",
            sources,
            trace=trace,
        )

        self.assertEqual(
            result["answer"],
            "Client.send() delegates through auth and redirect handling. "
            "It reaches _send_single_request() [2]. "
            "Finally, HTTPTransport.handle_request() sends the request [1].",
        )
        # Source evidence remains populated with deterministic citation ordering ([1], [2]).
        self.assertEqual([c["source"] for c in result["citations"]], [1, 2])
        self.assertEqual(result["citations"][0]["file_path"], "httpx/_transports/default.py")
        self.assertEqual(result["citations"][1]["file_path"], "httpx/_client.py")
        self.assertTrue(result["implementation_snippets"])
        self.assertTrue(result["related_files"])
        self.assertIn("Do NOT repeat the same citation marker on every sentence", trace["final_prompt"])


if __name__ == "__main__":
    unittest.main()
