import asyncio
import sys
import unittest
from pathlib import Path

import httpx
import numpy as np


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from inference_app import create_app


class _FakeEmbeddings:
    def get_embedding_dim(self):
        return 2

    def embed_text(self, text):
        return np.array([1.0, 0.0], dtype="float32")

    def embed_batch(self, texts):
        return np.tile(np.array([[1.0, 0.0]], dtype="float32"), (len(texts), 1))


class _FakeReranker:
    def score_relevance_batch(self, query, documents):
        return [float(index) / max(len(documents), 1) for index in range(len(documents))]


class InferenceAppTests(unittest.TestCase):
    def _request(self, app, payload):
        async def send():
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://test",
                ) as client:
                    return await client.post("/invocations", json=payload)

        return asyncio.run(send())

    def test_embedding_and_reranking_actions_return_serializable_results(self):
        app = create_app(
            model_loader=lambda: (_FakeEmbeddings(), _FakeReranker()),
            max_concurrent_requests=1,
        )

        metadata = self._request(app, {"action": "metadata", "payload": {}})
        self.assertEqual(metadata.status_code, 200)
        self.assertEqual(metadata.json(), {"embedding_dim": 2})

        embedded = self._request(
            app,
            {"action": "embed_batch", "payload": {"texts": ["one", "two"]}},
        )
        self.assertEqual(embedded.status_code, 200)
        self.assertEqual(embedded.json()["embeddings"], [[1.0, 0.0], [1.0, 0.0]])

        ranked = self._request(
            app,
            {
                "action": "score_relevance_batch",
                "payload": {"query": "q", "documents": ["a", "b"]},
            },
        )
        self.assertEqual(ranked.status_code, 200)
        self.assertEqual(ranked.json(), {"scores": [0.0, 0.5]})

    def test_inference_request_limits_are_enforced(self):
        app = create_app(
            model_loader=lambda: (_FakeEmbeddings(), _FakeReranker()),
            max_concurrent_requests=1,
        )
        response = self._request(
            app,
            {
                "action": "embed_batch",
                "payload": {"texts": ["text"] * 9},
            },
        )
        self.assertEqual(response.status_code, 413)

    def test_gpu_concurrency_limit_is_bounded(self):
        with self.assertRaisesRegex(RuntimeError, "must not exceed 4"):
            create_app(
                model_loader=lambda: (_FakeEmbeddings(), _FakeReranker()),
                max_concurrent_requests=5,
            )

    def test_busy_gpu_returns_retryable_status(self):
        app = create_app(
            model_loader=lambda: (_FakeEmbeddings(), _FakeReranker()),
            max_concurrent_requests=1,
            queue_wait_seconds=0.0,
        )

        async def send_while_busy():
            async with app.router.lifespan_context(app):
                app.state.inference_slots.acquire()
                try:
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://test",
                    ) as client:
                        return await client.post(
                            "/invocations",
                            json={"action": "metadata", "payload": {}},
                        )
                finally:
                    app.state.inference_slots.release()

        response = asyncio.run(send_while_busy())
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["retry-after"], "1")

    def test_concurrent_requests_queue_and_interactive_preempts_batch(self):
        import threading
        import time

        execution_order = []
        gate_started = threading.Event()
        release_first = threading.Event()

        class SlowOrderedEmbeddings(_FakeEmbeddings):
            def embed_batch(self, texts):
                execution_order.append(("embed_batch", texts[0]))
                if texts[0] == "first":
                    gate_started.set()
                    release_first.wait(timeout=2.0)
                return super().embed_batch(texts)

        class OrderedReranker(_FakeReranker):
            def score_relevance_batch(self, query, documents):
                execution_order.append(("score_relevance_batch", query))
                return super().score_relevance_batch(query, documents)

        app = create_app(
            model_loader=lambda: (SlowOrderedEmbeddings(), OrderedReranker()),
            max_concurrent_requests=1,
            max_queued_requests=8,
            queue_wait_seconds=5.0,
        )

        async def run_concurrent():
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://test",
                ) as client:
                    first_task = asyncio.create_task(
                        client.post(
                            "/invocations",
                            json={"action": "embed_batch", "payload": {"texts": ["first"]}},
                        )
                    )
                    while not gate_started.is_set():
                        await asyncio.sleep(0.01)
                    second_batch = asyncio.create_task(
                        client.post(
                            "/invocations",
                            json={"action": "embed_batch", "payload": {"texts": ["second"]}},
                        )
                    )
                    await asyncio.sleep(0.02)
                    interactive = asyncio.create_task(
                        client.post(
                            "/invocations",
                            json={
                                "action": "score_relevance_batch",
                                "payload": {"query": "interactive", "documents": ["doc"]},
                            },
                        )
                    )
                    await asyncio.sleep(0.02)
                    release_first.set()
                    return await asyncio.gather(first_task, second_batch, interactive)

        responses = asyncio.run(run_concurrent())
        self.assertTrue(all(resp.status_code == 200 for resp in responses))
        self.assertEqual(
            execution_order,
            [
                ("embed_batch", "first"),
                ("score_relevance_batch", "interactive"),
                ("embed_batch", "second"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
