import inspect
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.benchmark_utils import percentile, render_summary, summarize_latency
import evals.run_performance_benchmark as perf_bench


class BenchmarkUtilityTests(unittest.TestCase):
    def test_percentiles_use_nearest_rank_and_handle_empty_data(self):
        samples = [10, 20, 30, 40]
        self.assertEqual(percentile(samples, 50), 20)
        self.assertEqual(percentile(samples, 95), 40)
        self.assertIsNone(percentile([], 99))

    def test_latency_summary_includes_errors_throughput_and_percentiles(self):
        summary = summarize_latency(
            [10, 20, 30, 40],
            elapsed_seconds=2,
            errors=1,
        )
        self.assertEqual(summary["request_count"], 5)
        self.assertEqual(summary["error_count"], 1)
        self.assertEqual(summary["error_rate"], 0.2)
        self.assertEqual(summary["throughput_per_second"], 2.5)
        self.assertEqual(summary["latency_ms"]["p50"], 20)
        self.assertEqual(summary["latency_ms"]["p95"], 40)
        self.assertIn("p99=40.0ms", render_summary(summary))

    def test_percentile_rejects_out_of_range_values(self):
        with self.assertRaises(ValueError):
            percentile([1], 101)

    def test_evaluate_case_accepts_benchmark_session_key(self):
        with patch.dict(os.environ, {"QDRANT_COLLECTION": "test_collection"}, clear=False):
            import evals.run_eval as run_eval

        class _FakeEmbedder:
            def embed_text(self, query):
                return [0.1, 0.2]

        class _FakeVectorStore:
            def search(self, embedding, k, repository_key):
                return [(0.9, {"file_path": "src/app.py"})]

        class _FakeRag:
            embedder = _FakeEmbedder()
            vector_store = _FakeVectorStore()

            def __init__(self):
                self.seen_session = None

            def answer_question(self, **kwargs):
                self.seen_session = kwargs["session_key"]
                return {
                    "sources": [{"file_path": "src/app.py"}],
                    "conversation_trace": {"retrieval_query": kwargs["question"]},
                }

        rag = _FakeRag()
        case = {
            "id": "c1",
            "repo": "sample",
            "question": "Where is app?",
            "ground_truth": "In src/app.py",
            "expected_sources": ["src/app.py"],
        }
        record = run_eval.evaluate_case(
            rag,
            1,
            "github:example/sample@main",
            case,
            session_key=perf_bench.EVAL_SESSION_KEY,
        )
        self.assertEqual(rag.seen_session, perf_bench.EVAL_SESSION_KEY)
        self.assertEqual(record["metrics"]["hybrid_rerank"]["hit_at_1"], 1)
        self.assertIn("session_key=EVAL_SESSION_KEY", inspect.getsource(perf_bench.run))

    def test_safe_configuration_handles_remote_http_inference_client(self):
        from src.config import Settings
        from src.hybrid_search import HybridSearchEngine
        from src.inference_client import SageMakerInferenceClient

        class _FakeRuntime:
            def invoke_endpoint(self, **kwargs):
                import io, json
                return {"Body": io.BytesIO(json.dumps({"embedding_dim": 1024}).encode())}

        client = SageMakerInferenceClient(
            endpoint_url="http://127.0.0.1:18081",
            runtime_client=_FakeRuntime(),
            embedding_batch_size=16,
        )
        hybrid = HybridSearchEngine(
            batch_size=8,
            logits_mode="last_token_logits",
            inference_client=client,
        )
        fake_rag = type(
            "FakeRag",
            (),
            {
                "settings": Settings(
                    app_env="local",
                    aws_region="us-east-1",
                    bedrock_model_id="qwen.qwen3-coder-next",
                    cors_origins=("http://localhost:3000",),
                    embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
                    inference_mode="http",
                    inference_service_url="http://127.0.0.1:18081",
                    log_level="INFO",
                    qdrant_api_key=None,
                    qdrant_collection="test_col",
                    qdrant_timeout_seconds=60,
                    qdrant_upsert_batch_size=64,
                    qdrant_url="http://localhost:6333",
                    repo_cache_dir="/tmp/repos",
                    rerank_batch_size=8,
                    reranker_logits_mode="last_token_logits",
                    reranker_model_id="Qwen/Qwen3-Reranker-0.6B",
                    sagemaker_endpoint_name=None,
                    session_ttl_minutes=120,
                    embedding_batch_size=16,
                ),
                "vector_store": type(
                    "VS",
                    (),
                    {
                        "collection_name": "test_col",
                        "upsert_batch_size": 64,
                        "timeout_seconds": 60,
                    },
                )(),
                "embedder": client,
                "hybrid_search": hybrid,
            },
        )()
        cfg = perf_bench._safe_configuration(fake_rag)
        self.assertEqual(cfg["inference_mode"], "http")
        self.assertEqual(cfg["embedding_model"], "Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(cfg["embedding_device"], "remote")
        self.assertEqual(cfg["embedding_batch_size"], 16)
        self.assertEqual(cfg["reranker_device"], "remote")
        self.assertIsNone(cfg["reranker_model_revision"])


if __name__ == "__main__":
    unittest.main()
