import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from src.inference_client import SageMakerInferenceClient
from src.config import Settings
from src.rag_system import CodebaseRAGSystem


class _FakeRuntimeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        return {"Body": io.BytesIO(json.dumps(self.responses.pop(0)).encode("utf-8"))}


class SageMakerInferenceClientTests(unittest.TestCase):
    def test_metadata_is_cached_and_embeddings_are_converted(self):
        runtime = _FakeRuntimeClient(
            [
                {"embedding_dim": 3},
                {"embedding": [0.0, 0.6, 0.8]},
            ]
        )
        client = SageMakerInferenceClient(
            "endpoint",
            "us-east-1",
            runtime_client=runtime,
        )

        self.assertEqual(client.get_embedding_dim(), 3)
        self.assertEqual(client.get_embedding_dim(), 3)
        np.testing.assert_array_equal(
            client.embed_text("query"),
            np.array([0.0, 0.6, 0.8], dtype="float32"),
        )
        self.assertEqual(len(runtime.calls), 2)
        self.assertEqual(
            json.loads(runtime.calls[0]["Body"]),
            {"action": "metadata", "payload": {}},
        )

    def test_embedding_batches_report_progress_and_preserve_order(self):
        runtime = _FakeRuntimeClient(
            [
                {"embeddings": [[1.0, 0.0], [0.0, 1.0]]},
                {"embeddings": [[0.6, 0.8]]},
            ]
        )
        client = SageMakerInferenceClient(
            "endpoint",
            "us-east-1",
            runtime_client=runtime,
        )
        progress = []

        result = client.embed_batch(
            ["first", "second", "third"],
            batch_size=2,
            progress_callback=lambda completed, total: progress.append(
                (completed, total)
            ),
        )

        np.testing.assert_array_equal(
            result,
            np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype="float32"),
        )
        self.assertEqual(progress, [(2, 3), (3, 3)])
        self.assertEqual(client.last_profile["remote_batches"], 2)

    def test_reranking_is_chunked_and_rejects_malformed_responses(self):
        runtime = _FakeRuntimeClient(
            [
                {"scores": [0.9, 0.1]},
                {"scores": [0.7]},
            ]
        )
        client = SageMakerInferenceClient(
            "endpoint",
            "us-east-1",
            runtime_client=runtime,
            rerank_batch_size=2,
        )

        self.assertEqual(
            client.score_relevance_batch("question", ["a", "b", "c"]),
            [0.9, 0.1, 0.7],
        )
        self.assertEqual(
            [json.loads(call["Body"])["payload"]["documents"] for call in runtime.calls],
            [["a", "b"], ["c"]],
        )

        malformed = SageMakerInferenceClient(
            "endpoint",
            "us-east-1",
            runtime_client=_FakeRuntimeClient([{"scores": [0.5]}]),
        )
        with self.assertRaisesRegex(RuntimeError, "invalid reranking"):
            malformed.score_relevance_batch("question", ["a", "b"])

    def test_reranker_batches_fit_the_endpoint_payload_limit(self):
        runtime = _FakeRuntimeClient([{"scores": [0.2]}, {"scores": [0.8]}])
        client = SageMakerInferenceClient(
            "endpoint",
            "us-east-1",
            runtime_client=runtime,
            rerank_batch_size=8,
        )
        one_document_body = client._encode_request(
            "score_relevance_batch",
            {"query": "q", "documents": ["x" * 100]},
        )
        client.MAX_REQUEST_BYTES = len(one_document_body)

        self.assertEqual(
            client.score_relevance_batch(
                "q",
                ["x" * 100, "y" * 100],
            ),
            [0.2, 0.8],
        )
        self.assertEqual(len(runtime.calls), 2)

    def test_rag_system_uses_remote_models_in_sagemaker_mode(self):
        class FakeInferenceClient:
            def get_embedding_dim(self):
                return 1024

            def score_relevance_batch(self, query, documents):
                return [0.5] * len(documents)

        with patch.dict(
            os.environ,
            {
                "QDRANT_URL": "https://qdrant.example",
                "INFERENCE_MODE": "sagemaker",
                "SAGEMAKER_INFERENCE_ENDPOINT_NAME": "inference-endpoint",
            },
            clear=True,
        ):
            settings = Settings.from_env()

        fake_inference = FakeInferenceClient()
        with (
            patch(
                "src.inference_client.SageMakerInferenceClient",
                return_value=fake_inference,
            ) as inference_factory,
            patch("src.rag_system.QdrantVectorStore") as vector_store_factory,
            patch("src.rag_system.RepoFetcher"),
            patch("src.rag_system.CodeParser"),
            patch("src.rag_system.boto3.client"),
        ):
            system = CodebaseRAGSystem(settings=settings)

        inference_factory.assert_called_once_with(
            endpoint_name="inference-endpoint",
            region=settings.aws_region,
        )
        self.assertIs(system.embedder, fake_inference)
        self.assertIs(system.hybrid_search.inference_client, fake_inference)
        self.assertEqual(system.hybrid_search.device, "remote")
        self.assertEqual(
            vector_store_factory.call_args.kwargs["embedding_dim"],
            1024,
        )

    def test_retryable_503_recovers_on_subsequent_attempt(self):
        class FlakyRuntime:
            def __init__(self):
                self.calls = 0

            def invoke_endpoint(self, **kwargs):
                self.calls += 1
                if self.calls < 3:
                    err = RuntimeError("busy")
                    err.status_code = 503
                    raise err
                return {"Body": io.BytesIO(json.dumps({"embedding_dim": 4}).encode("utf-8"))}

        runtime = FlakyRuntime()
        client = SageMakerInferenceClient(
            "endpoint",
            "us-east-1",
            runtime_client=runtime,
        )
        with patch("src.inference_client.time.sleep"):
            self.assertEqual(client.get_embedding_dim(), 4)
        self.assertEqual(runtime.calls, 3)

    def test_http_inference_mode_wires_endpoint_url_client(self):
        class FakeInferenceClient:
            def get_embedding_dim(self):
                return 1024

            def score_relevance_batch(self, query, documents):
                return [0.5] * len(documents)

            def close(self):
                pass

        with patch.dict(
            os.environ,
            {
                "QDRANT_URL": "https://qdrant.example",
                "INFERENCE_MODE": "http",
                "INFERENCE_SERVICE_URL": "http://127.0.0.1:8081",
                "QWEN_EMBEDDING_BATCH_SIZE": "16",
            },
            clear=True,
        ):
            settings = Settings.from_env()

        fake_inference = FakeInferenceClient()
        with (
            patch(
                "src.inference_client.SageMakerInferenceClient",
                return_value=fake_inference,
            ) as inference_factory,
            patch("src.rag_system.QdrantVectorStore"),
            patch("src.rag_system.RepoFetcher"),
            patch("src.rag_system.CodeParser"),
            patch("src.rag_system.boto3.client"),
        ):
            system = CodebaseRAGSystem(settings=settings)
            system.close()

        inference_factory.assert_called_once_with(
            endpoint_url="http://127.0.0.1:8081",
            embedding_batch_size=16,
        )

    def test_oversized_texts_are_clamped_before_sending(self):
        runtime = _FakeRuntimeClient([{"embeddings": [[1.0, 0.0]]}])
        client = SageMakerInferenceClient(
            "endpoint",
            "us-east-1",
            runtime_client=runtime,
        )
        client.embed_batch(["a" * (client.MAX_TEXT_CHARS + 50_000)])
        sent = json.loads(runtime.calls[0]["Body"])["payload"]["texts"][0]
        self.assertEqual(len(sent), client.MAX_TEXT_CHARS)


if __name__ == "__main__":
    unittest.main()
