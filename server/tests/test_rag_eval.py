import sys
import unittest
from unittest.mock import patch
from pathlib import Path


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.run_rag_eval import evaluate_case
from evals.run_eval import EVAL_SESSION_KEY, embedding_metadata, restore_or_index_repository


class RagEvaluationTests(unittest.TestCase):
    def test_cache_only_evaluation_aborts_if_index_snapshot_is_missing(self):
        class FakeRagSystem:
            def restore_repository_from_cache(self, *args):
                return None

            def index_repository(self, *args):
                raise AssertionError("cache-only evaluation must not index")

        with patch.dict("os.environ", {"CODEBASE_RAG_REINDEX": "0"}):
            with self.assertRaisesRegex(RuntimeError, "prevents indexing"):
                restore_or_index_repository(
                    FakeRagSystem(),
                    {"name": "missing-repository", "github_url": "https://example/repo"},
                    1,
                    False,
                )

    def test_report_metadata_supports_remote_embedding_clients(self):
        class RemoteEmbedder:
            embedding_batch_size = 16

        class FakeRagSystem:
            embedder = RemoteEmbedder()
            settings = type(
                "Settings",
                (),
                {"embedding_model_id": "Qwen/Qwen3-Embedding-0.6B"},
            )()

        self.assertEqual(
            embedding_metadata(FakeRagSystem()),
            ("Qwen/Qwen3-Embedding-0.6B", 16),
        )

    def test_case_resets_conversation_but_passes_declared_history(self):
        class FakeRagSystem:
            def __init__(self):
                self.reset_calls = []
                self.answer_kwargs = None

            def reset_conversation(self, session_key, repo_id):
                self.reset_calls.append((session_key, repo_id))

            def answer_question(self, **kwargs):
                self.answer_kwargs = kwargs
                return {
                    "answer": "The follow-up is resolved.",
                    "citations": [],
                    "sources": [],
                    "retrieval_debug": [],
                    "conversation_trace": {"conversation_route": "retrieve"},
                }

        rag_system = FakeRagSystem()
        turns = [
            {"role": "user", "content": "How does the request flow work?"},
            {"role": "assistant", "content": "The client builds and sends it."},
        ]
        case = {
            "id": "follow-up-case",
            "repo": "httpx",
            "question": "What about the async client?",
            "ground_truth": "The async client uses async methods.",
            "expected_facts": [],
            "expected_sources": ["httpx/_client.py"],
            "expected_route": "retrieve",
            "turns": turns,
        }

        evaluate_case(rag_system, 3, case)

        self.assertEqual(rag_system.reset_calls, [(EVAL_SESSION_KEY, 3)])
        self.assertEqual(rag_system.answer_kwargs["history"], turns)


if __name__ == "__main__":
    unittest.main()
