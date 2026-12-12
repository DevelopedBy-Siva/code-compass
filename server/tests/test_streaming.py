import asyncio
import json
import os
import sys
import threading
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import patch

import httpx

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

import server_app
from src.rag_system import CodebaseRAGSystem, Repository, _HiddenTagStreamFilter


class _ClosableFakeStream:
    def __init__(self, events, delay_seconds=0.0):
        self._events = list(events)
        self._delay_seconds = delay_seconds
        self.closed = False

    def __iter__(self):
        for item in self._events:
            if self.closed:
                break
            if self._delay_seconds:
                time.sleep(self._delay_seconds)
            if callable(item):
                raise item()
            yield item

    def close(self):
        self.closed = True


class _FakeBedrockClient:
    def __init__(self, stream_factory, non_streaming_text="Auth uses JWT tokens [1]."):
        self.stream_factory = stream_factory
        self.non_streaming_text = non_streaming_text
        self.stream_calls = 0
        self.converse_calls = 0
        self.streams = []
        self.converse_kwargs = []
        self.converse_stream_kwargs = []

    def converse_stream(self, **kwargs):
        self.stream_calls += 1
        self.converse_stream_kwargs.append(kwargs)
        stream = self.stream_factory(kwargs)
        self.streams.append(stream)
        return {"stream": stream}

    def converse(self, **kwargs):
        self.converse_calls += 1
        self.converse_kwargs.append(kwargs)
        return {
            "stopReason": "end_turn",
            "usage": {"inputTokens": 20, "outputTokens": 8},
            "output": {"message": {"content": [{"text": self.non_streaming_text}]}},
        }


class _StubEmbedder:
    def get_embedding_dim(self):
        return 3

    def embed_text(self, text):
        return [1.0, 0.0, 0.0]


class _StubVectorStore:
    def search(self, query_embedding, top_k=10, repo_id=None, **kwargs):
        return [(0.91, dict(item)) for item in self.chunks[:top_k]]

    def close(self):
        pass


class _StubHybridSearch:
    reranker_model_name = "Qwen/Qwen3-Reranker-0.6B"

    def normalize_semantic_results(self, hits):
        return hits

    def bm25_search(self, chunks, query, top_k=10, repo_id=None, generation=None):
        return [dict(item, bm25_score=2.5) for item in chunks[:top_k]]

    def reciprocal_rank_fusion(self, lexical_hits, semantic_hits, top_k=10):
        return [dict(item, rrf_score=0.8) for item in semantic_hits[:top_k]]

    def rerank(self, query, candidates, top_k=10):
        return [dict(item, rerank_score=0.9) for item in candidates[:top_k]]


def _build_stub_rag(llm_client):
    rag = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
    sample_chunks = [
        {
            "id": "chunk-1",
            "file_path": "src/auth.py",
            "language": "python",
            "symbol_name": "verify_token",
            "symbol_type": "function",
            "line_start": 10,
            "line_end": 28,
            "signature": "def verify_token(token: str) -> dict",
            "content": "def verify_token(token: str) -> dict:\n    return decode_jwt(token)\n",
        },
        {
            "id": "chunk-2",
            "file_path": "src/routes.py",
            "language": "python",
            "symbol_name": "handle_login",
            "symbol_type": "function",
            "line_start": 40,
            "line_end": 55,
            "signature": "def handle_login(req)",
            "content": "def handle_login(req):\n    return verify_token(req.token)\n",
        },
    ]
    vector_store = _StubVectorStore()
    vector_store.chunks = sample_chunks
    rag.settings = SimpleNamespace(
        embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
        reranker_model_id="Qwen/Qwen3-Reranker-0.6B",
        bedrock_model_id="qwen.qwen3-coder-30b-a3b-v1:0",
        inference_mode="sagemaker",
        app_env="production",
    )
    rag.cache = None
    rag.embedder = _StubEmbedder()
    rag.vector_store = vector_store
    rag.hybrid_search = _StubHybridSearch()
    rag.llm_client = llm_client
    rag.llm_model = "qwen.qwen3-coder-30b-a3b-v1:0"
    rag.app_env = "production"
    rag.session_ttl_minutes = 60
    rag.repo_lock = RLock()
    rag.repositories = {
        1: Repository(
            id=1,
            github_url="https://github.com/example/app",
            source_url="https://github.com/example/app",
            session_key="session-stream-1",
            session_expires_at=datetime.utcnow() + timedelta(hours=1),
            owner="example",
            name="app",
            branch="main",
            repository_key="example/app",
            cache_generation="gen-1",
            source_revision="abc123def",
            status="indexed",
            file_count=2,
            chunk_count=2,
        )
    }
    rag.repository_registry = {("session-stream-1", "example/app"): 1}
    rag.indexing_progress = {}
    rag.jobs = {}
    rag.cancelled_repo_ids = set()
    rag.repo_chunks = {1: sample_chunks}
    rag._repo_path_indexes = {}
    rag._embedding_model_revision = lambda: "rev-embed"
    rag._reranker_model_revision = lambda: "rev-rerank"
    return rag


def _parse_sse_events(body: str):
    events = []
    for raw_block in body.strip().split("\n\n"):
        if not raw_block or raw_block.startswith(":"):
            continue
        event_name = "message"
        data_lines = []
        for line in raw_block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class StreamingTests(unittest.TestCase):
    def test_evaluation_capture_matches_non_streaming_bedrock_request_without_changing_answer(self):
        question = "How does handle_login work?"
        history = [{"role": "user", "content": "Where is authentication handled?"}]
        plain_client = _FakeBedrockClient(lambda _: _ClosableFakeStream([]))
        capture_client = _FakeBedrockClient(lambda _: _ClosableFakeStream([]))
        plain_rag = _build_stub_rag(plain_client)
        capture_rag = _build_stub_rag(capture_client)

        plain = plain_rag.answer_question(
            1, "session-stream-1", question, history=history
        )
        captured = capture_rag.answer_question(
            1,
            "session-stream-1",
            question,
            history=history,
            evaluation_capture=True,
        )

        self.assertEqual(captured["answer"], plain["answer"])
        self.assertGreaterEqual(len(plain_client.converse_kwargs), 1)
        self.assertEqual(len(plain_client.converse_kwargs), len(capture_client.converse_kwargs))
        actual_request = capture_client.converse_kwargs[-1]
        self.assertEqual(plain_client.converse_kwargs[-1], actual_request)
        call_record = captured["evaluation_capture"]["generation"]["bedrock_calls"][-1]
        self.assertEqual(call_record["system"], actual_request["system"])
        self.assertEqual(call_record["messages"], actual_request["messages"])
        self.assertEqual(call_record["inference_config"], actual_request["inferenceConfig"])
        capture = captured["evaluation_capture"]
        self.assertEqual(
            capture["generation"]["generation_context"],
            "\n\n".join(capture["generation"]["source_context_blocks"]),
        )
        user_message = actual_request["messages"][0]["content"][0]["text"]
        self.assertIn(capture["generation"]["generation_context"], user_message)
        self.assertEqual(
            capture["request"]["conversation_history"],
            [{"role": "user", "content": "Where is authentication handled?"}],
        )
        selected = capture["retrieval"]["selected_source_chunks"]
        self.assertEqual(selected[0]["id"], "chunk-1")
        self.assertEqual((selected[0]["line_start"], selected[0]["line_end"]), (10, 28))
        span = capture["generation"]["source_spans"][0]
        self.assertEqual(span["id"], "chunk-1")
        self.assertEqual((span["line_start"], span["line_end"]), (10, 28))
        self.assertEqual(span["context_line_ranges"], [[10, 11]])
        self.assertNotIn("evaluation_capture", plain)

    def test_evaluation_capture_matches_streaming_bedrock_request(self):
        events_payload = [
            {"contentBlockDelta": {"delta": {"text": "The login handler verifies the token [1]."}}},
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 31, "outputTokens": 9}}},
        ]
        client = _FakeBedrockClient(lambda _: _ClosableFakeStream(events_payload))
        rag = _build_stub_rag(client)
        emitted = list(rag.answer_question_stream(
            1,
            "session-stream-1",
            "How does handle_login work?",
            evaluation_capture=True,
        ))
        done = emitted[-1]
        self.assertEqual(done["type"], "done")
        capture = done["evaluation_capture"]
        call_record = capture["generation"]["bedrock_calls"][-1]
        actual_request = client.converse_stream_kwargs[0]
        self.assertEqual(call_record["system"], actual_request["system"])
        self.assertEqual(call_record["messages"], actual_request["messages"])
        self.assertEqual(call_record["inference_config"], actual_request["inferenceConfig"])
        self.assertEqual(call_record["usage"], {"inputTokens": 31, "outputTokens": 9})
        self.assertEqual(capture["result"]["answer"], done["answer"])
        self.assertEqual(capture["result"]["citations"], done["citations"])

    def test_evaluation_capture_requires_token_and_is_opt_in_on_api(self):
        client = _FakeBedrockClient(lambda _: _ClosableFakeStream([]))
        rag = _build_stub_rag(client)
        server_app._RATE_LIMITER._hits.clear()
        server_app.app.state.rag_system = rag
        server_app.app.state.ready = True
        server_app.app.state.proxy_shared_secret = "proxy-secret-value"
        payload = {"repo_id": 1, "question": "How does handle_login work?", "top_k": 5}

        async def _exercise():
            transport = httpx.ASGITransport(app=server_app.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
                headers = {
                    "X-Session-Id": "session-stream-1",
                    "X-Proxy-Secret": "proxy-secret-value",
                }
                ordinary = await http.post("/api/query", json=payload, headers=headers)
                self.assertEqual(ordinary.status_code, 200)
                self.assertNotIn("evaluation_capture", ordinary.json())
                disabled = await http.post(
                    "/api/query", json=payload,
                    headers={**headers, "X-Evaluation-Token": "eval-secret"},
                )
                self.assertEqual(disabled.status_code, 403)
                os.environ["EVALUATION_CAPTURE_ENABLED"] = "true"
                denied = await http.post(
                    "/api/query", json=payload,
                    headers={**headers, "X-Evaluation-Token": "wrong"},
                )
                self.assertEqual(denied.status_code, 403)
                enabled = await http.post(
                    "/api/query", json=payload,
                    headers={**headers, "X-Evaluation-Token": "eval-secret"},
                )
                self.assertEqual(enabled.status_code, 200)
                self.assertIn("evaluation_capture", enabled.json())

        try:
            with patch.dict(os.environ, {
                "RATE_LIMIT_QUERY_PER_MINUTE": "20",
                "RATE_LIMIT_GLOBAL_QUERY_PER_MINUTE": "30",
                "EVALUATION_CAPTURE_ENABLED": "false",
                "EVALUATION_CAPTURE_TOKEN": "eval-secret",
            }, clear=False):
                asyncio.run(_exercise())
        finally:
            server_app.app.state.rag_system = None
            server_app.app.state.ready = False
            server_app.app.state.proxy_shared_secret = None
            server_app._RATE_LIMITER._hits.clear()

    def test_hidden_tag_filter_strips_split_reasoning_across_chunks(self):
        filt = _HiddenTagStreamFilter()
        chunks = ["<th", "ink>secret chain of thought</thi", "nk>Visible ", "<REASONING>hidden</reasoning>", "answer."]
        visible = "".join(filt.feed(chunk) for chunk in chunks) + filt.flush()
        self.assertEqual(visible, "Visible answer.")

    def test_streaming_preserves_event_ordering_hidden_filter_citations_and_metrics(self):
        events_payload = [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"delta": {"reasoningContent": {"reasoningText": {"text": "internal thought"}}}}},
            {"contentBlockDelta": {"delta": {"text": "<think>secret</thi"}}},
            {"contentBlockDelta": {"delta": {"text": "nk>Based on the provided context, "}}},
            {"contentBlockDelta": {"delta": {"text": "`verify_token` [1] decodes JWTs — cleanly 🚀 [99]."}}},
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 110, "outputTokens": 24}}},
        ]
        client = _FakeBedrockClient(lambda _: _ClosableFakeStream(events_payload))
        rag = _build_stub_rag(client)

        streamed = list(
            rag.answer_question_stream(
                repo_id=1,
                session_key="session-stream-1",
                question="How does verify_token work?",
            )
        )

        event_types = [ev["type"] for ev in streamed]
        self.assertEqual(event_types[0], "status")
        self.assertIn("sources", event_types)
        self.assertIn("delta", event_types)
        self.assertEqual(event_types[-1], "done")
        self.assertEqual(client.stream_calls, 1)
        self.assertEqual(client.converse_calls, 0)

        deltas = "".join(ev["text"] for ev in streamed if ev["type"] == "delta")
        self.assertNotIn("secret", deltas)
        self.assertNotIn("internal thought", deltas)
        self.assertIn("verify_token", deltas)

        done = streamed[-1]
        self.assertTrue(done["validated"])
        self.assertFalse(done["incomplete"])
        self.assertNotIn("[99]", done["answer"])
        self.assertIn("[1]", done["answer"])
        self.assertFalse(done["answer"].startswith("Based on the provided context"))
        self.assertEqual([c["source"] for c in done["citations"]], [1])
        metrics = done["metrics"]
        self.assertEqual(metrics["input_tokens"], 110)
        self.assertEqual(metrics["output_tokens"], 24)
        self.assertEqual(metrics["output_tokens_source"], "actual")
        self.assertIsNotNone(metrics["bedrock_ttft_ms"])
        self.assertIsNotNone(metrics["e2e_ttft_ms"])
        self.assertIsNotNone(metrics["citation_validation_ms"])
        self.assertTrue(metrics["repaired"])

    def test_streaming_cancellation_stops_upstream_and_marks_incomplete(self):
        events_payload = [
            {"contentBlockDelta": {"delta": {"text": "Partial token one "}}},
            {"contentBlockDelta": {"delta": {"text": "partial token two"}}},
            {"contentBlockDelta": {"delta": {"text": "should not appear"}}},
            {"messageStop": {"stopReason": "end_turn"}},
        ]
        client = _FakeBedrockClient(
            lambda _: _ClosableFakeStream(events_payload, delay_seconds=0.05)
        )
        rag = _build_stub_rag(client)
        cancel_event = threading.Event()

        emitted = []
        for ev in rag.answer_question_stream(
            repo_id=1,
            session_key="session-stream-1",
            question="Explain auth",
            cancel_event=cancel_event,
        ):
            emitted.append(ev)
            if ev["type"] == "delta":
                cancel_event.set()

        self.assertEqual(emitted[-1]["type"], "error")
        self.assertEqual(emitted[-1]["code"], "cancelled")
        self.assertTrue(emitted[-1]["incomplete"])
        self.assertTrue(client.streams[0].closed)
        self.assertNotIn("done", [ev["type"] for ev in emitted])

    def test_bedrock_stream_error_never_retries_and_returns_structured_error(self):
        events_payload = [
            {"contentBlockDelta": {"delta": {"text": "Started streaming "}}},
            lambda: RuntimeError("throttlingException: Rate exceeded"),
        ]
        client = _FakeBedrockClient(lambda _: _ClosableFakeStream(events_payload))
        rag = _build_stub_rag(client)

        emitted = list(
            rag.answer_question_stream(
                repo_id=1,
                session_key="session-stream-1",
                question="Explain routes",
            )
        )

        self.assertEqual(client.stream_calls, 1)
        self.assertEqual(emitted[-1]["type"], "error")
        self.assertEqual(emitted[-1]["code"], "throttled")
        self.assertTrue(emitted[-1]["incomplete"])
        self.assertEqual(emitted[-1]["partial_answer"], "Started streaming")
        self.assertTrue(client.streams[0].closed)

    def test_fastapi_stream_endpoint_enforces_auth_rate_limits_and_preserves_query(self):
        events_payload = [
            {"contentBlockDelta": {"delta": {"text": "`handle_login` calls `verify_token` [1][2]."}}},
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 45, "outputTokens": 12}}},
        ]
        client = _FakeBedrockClient(lambda _: _ClosableFakeStream(events_payload))
        rag = _build_stub_rag(client)

        server_app._RATE_LIMITER._hits.clear()
        server_app.app.state.rag_system = rag
        server_app.app.state.ready = True
        server_app.app.state.proxy_shared_secret = "proxy-secret-value"

        try:
            async def _exercise_routes():
                transport = httpx.ASGITransport(app=server_app.app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://testserver"
                ) as http:
                    payload = {"repo_id": 1, "question": "How does handle_login work?", "top_k": 5}

                    unauth = await http.post(
                        "/api/query/stream",
                        json=payload,
                        headers={"X-Session-Id": "session-stream-1"},
                    )
                    self.assertEqual(unauth.status_code, 403)

                    stream_resp = await http.post(
                        "/api/query/stream",
                        json=payload,
                        headers={
                            "X-Session-Id": "session-stream-1",
                            "X-Proxy-Secret": "proxy-secret-value",
                        },
                    )
                    self.assertEqual(stream_resp.status_code, 200)
                    self.assertIn("text/event-stream", stream_resp.headers["content-type"])
                    self.assertEqual(stream_resp.headers["cache-control"], "no-cache, no-transform")
                    self.assertEqual(stream_resp.headers["x-accel-buffering"], "no")

                    parsed = _parse_sse_events(stream_resp.text)
                    names = [name for name, _ in parsed]
                    self.assertEqual(names[-1], "done")
                    self.assertIn("sources", names)
                    self.assertIn("delta", names)
                    done_payload = parsed[-1][1]
                    self.assertEqual(
                        done_payload["answer"], "`handle_login` calls `verify_token` [1][2]."
                    )

                    sync_resp = await http.post(
                        "/api/query",
                        json=payload,
                        headers={
                            "X-Session-Id": "session-stream-1",
                            "X-Proxy-Secret": "proxy-secret-value",
                        },
                    )
                    self.assertEqual(sync_resp.status_code, 200)
                    self.assertEqual(sync_resp.json()["answer"], "Auth uses JWT tokens [1].")

                    limited = await http.post(
                        "/api/query/stream",
                        json=payload,
                        headers={
                            "X-Session-Id": "session-stream-1",
                            "X-Proxy-Secret": "proxy-secret-value",
                        },
                    )
                    self.assertEqual(limited.status_code, 429)

            with patch.dict(
                os.environ,
                {"RATE_LIMIT_QUERY_PER_MINUTE": "2", "RATE_LIMIT_GLOBAL_QUERY_PER_MINUTE": "10"},
                clear=False,
            ):
                asyncio.run(_exercise_routes())
        finally:
            server_app.app.state.rag_system = None
            server_app.app.state.ready = False
            server_app.app.state.proxy_shared_secret = None
            server_app._RATE_LIMITER._hits.clear()


if __name__ == "__main__":
    unittest.main()
