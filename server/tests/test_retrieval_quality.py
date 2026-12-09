import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from qdrant_client import QdrantClient, models


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from src.code_parser import CodeParser
from src.embeddings import EmbeddingGenerator, RETRIEVAL_INSTRUCTION
from src.hybrid_search import HybridSearchEngine, RERANK_SUFFIX
from src.performance import capture_performance
from src.rag_system import CodebaseRAGSystem
from src.vector_store import QdrantVectorStore


class _FakeReranker:
    def __init__(self):
        self.logits_to_keep = []

    def __call__(self, signal, logits_to_keep=0):
        self.logits_to_keep.append(logits_to_keep)
        batch_size = signal.shape[0]
        logits = torch.zeros((batch_size, 3, 4), dtype=torch.float32)
        logits[:, -1, 1] = -signal
        logits[:, -1, 2] = signal
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits)


class RetrievalModelTests(unittest.TestCase):
    def test_qwen_embedding_uses_last_non_padding_token(self):
        states = torch.tensor(
            [
                [[1.0, 0.0], [2.0, 0.0], [9.0, 0.0]],
                [[3.0, 0.0], [8.0, 0.0], [7.0, 0.0]],
            ]
        )
        mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
        pooled = EmbeddingGenerator._last_token_pool(states, mask)
        self.assertTrue(torch.equal(pooled, torch.tensor([[2.0, 0.0], [3.0, 0.0]])))
        self.assertIn("codebase question", RETRIEVAL_INSTRUCTION)

    def test_embedding_cuda_requirement_is_environment_driven(self):
        with patch.dict("os.environ", {"REQUIRE_CUDA": "1"}):
            self.assertTrue(EmbeddingGenerator._requires_cuda())
        with patch.dict("os.environ", {"REQUIRE_CUDA": "0"}):
            self.assertFalse(EmbeddingGenerator._requires_cuda())

    def test_reranker_scores_yes_probability_and_varies_by_document(self):
        engine = HybridSearchEngine.__new__(HybridSearchEngine)
        engine.inference_client = None
        engine.rerank_batch_size = 2
        engine.reranker_logits_mode = "full_logits"
        engine.device = "cpu"
        engine._no_token_id = 1
        engine._yes_token_id = 2
        engine.reranker = _FakeReranker()
        engine._prepare_rerank_inputs = lambda query, docs: {
            "signal": torch.tensor(
                [2.0 if document.startswith("relevant") else -2.0 for document in docs]
            )
        }

        scores = engine._score_relevance_batch(
            "query",
            ["relevant implementation", "unrelated material"],
        )
        self.assertGreater(scores[0], scores[1])
        self.assertTrue(RERANK_SUFFIX.endswith("</think>\n\n"))

    def test_benchmark_profile_records_reranker_stages_and_logits_metadata(self):
        engine = HybridSearchEngine.__new__(HybridSearchEngine)
        engine.inference_client = None
        engine.rerank_batch_size = 2
        engine.reranker_logits_mode = "full_logits"
        engine.device = "cpu"
        engine._no_token_id = 1
        engine._yes_token_id = 2
        engine.reranker = _FakeReranker()
        engine._prepare_rerank_inputs = lambda query, docs: {
            "signal": torch.tensor(
                [
                    2.0 if document.startswith("relevant/") else -2.0
                    for document in docs
                ]
            )
        }

        candidates = [
            {"file_path": "unrelated/file.py", "content": "other"},
            {"file_path": "relevant/file.py", "content": "evidence"},
        ]
        with capture_performance(benchmark_mode=True) as profile:
            ranked = engine.rerank("query", candidates)

        self.assertEqual(ranked[0]["file_path"], "relevant/file.py")
        payload = profile.as_dict()
        expected_spans = {
            "reranker.total_wall",
            "reranker.prompt_formatting",
            "reranker.model_forward_cpu_wall",
            "reranker.final_token_extraction",
            "reranker.yes_no_logit_extraction",
            "reranker.logits_dtype_conversion",
            "reranker.probability_calculation",
            "reranker.gpu_to_cpu_score_transfer",
            "reranker.python_score_construction",
            "reranker.result_construction",
            "reranker.python_sorting",
        }
        self.assertTrue(expected_spans.issubset(payload["durations"]))
        self.assertEqual(payload["values"]["reranker.logits_mode"], "full_logits")
        self.assertEqual(payload["values"]["reranker.logits_output_shape"], [2, 3, 4])
        self.assertEqual(
            payload["values"]["reranker.logits_output_dtype"],
            "torch.float32",
        )
        self.assertEqual(payload["values"]["reranker.logits_output_bytes"], 96)
        self.assertEqual(
            payload["values"]["reranker.logits_output_sequence_length"],
            [3.0],
        )

    def test_last_token_logits_passes_keep_one_and_preserves_scores(self):
        def make_engine(mode):
            engine = HybridSearchEngine.__new__(HybridSearchEngine)
            engine.inference_client = None
            engine.rerank_batch_size = 2
            engine.reranker_logits_mode = mode
            engine.device = "cpu"
            engine._no_token_id = 1
            engine._yes_token_id = 2
            engine.reranker = _FakeReranker()
            engine._prepare_rerank_inputs = lambda query, docs: {
                "signal": torch.tensor([2.0, -2.0][: len(docs)])
            }
            return engine

        documents = ["relevant", "unrelated"]
        full_engine = make_engine("full_logits")
        optimized_engine = make_engine("last_token_logits")
        full_scores = full_engine._score_relevance_batch("query", documents)
        with capture_performance(benchmark_mode=True) as profile:
            optimized_scores = optimized_engine._score_relevance_batch(
                "query",
                documents,
            )

        self.assertEqual(full_engine.reranker.logits_to_keep, [0])
        self.assertEqual(optimized_engine.reranker.logits_to_keep, [1])
        self.assertEqual(full_scores, optimized_scores)
        payload = profile.as_dict()
        self.assertEqual(payload["values"]["reranker.logits_mode"], "last_token_logits")
        self.assertEqual(
            payload["values"]["reranker.logits_output_shape"],
            [2, 1, 4],
        )

    def test_last_token_logits_does_not_silently_fall_back(self):
        class BaselineOnlyModel:
            def __call__(self, signal):
                return _FakeReranker()(signal)

        engine = HybridSearchEngine.__new__(HybridSearchEngine)
        engine.inference_client = None
        engine.rerank_batch_size = 2
        engine.reranker_logits_mode = "last_token_logits"
        engine.device = "cpu"
        engine._no_token_id = 1
        engine._yes_token_id = 2
        engine.reranker = BaselineOnlyModel()
        engine._prepare_rerank_inputs = lambda query, docs: {
            "signal": torch.tensor([1.0] * len(docs))
        }

        with self.assertRaisesRegex(TypeError, "logits_to_keep"):
            engine._score_relevance_batch("query", ["candidate"])

    def test_reranker_batch_sizes_preserve_partial_batches_and_output_order(self):
        class BatchRecordingReranker(_FakeReranker):
            def __init__(self):
                super().__init__()
                self.batch_sizes = []

            def __call__(self, signal, logits_to_keep=0):
                self.batch_sizes.append(signal.shape[0])
                return super().__call__(signal, logits_to_keep)

        candidates = [
            {
                "file_path": f"src/file_{index}.py",
                "content": f"score={index}",
                "benchmark_index": index,
            }
            for index in range(7)
        ]
        expected_order = [item["file_path"] for item in reversed(candidates)]

        for batch_size in (1, 2, 4, 8, 16, 32):
            engine = HybridSearchEngine.__new__(HybridSearchEngine)
            engine.inference_client = None
            engine.rerank_batch_size = batch_size
            engine.reranker_logits_mode = "full_logits"
            engine.device = "cpu"
            engine._no_token_id = 1
            engine._yes_token_id = 2
            engine.reranker = BatchRecordingReranker()
            engine._prepare_rerank_inputs = lambda query, docs: {
                "signal": torch.tensor(
                    [
                        float(document.rsplit("score=", 1)[1])
                        for document in docs
                    ]
                )
            }

            ranked = engine.rerank("query", candidates)
            expected_batch_sizes = [
                min(batch_size, len(candidates) - start)
                for start in range(0, len(candidates), batch_size)
            ]

            self.assertEqual(
                [item["file_path"] for item in ranked],
                expected_order,
            )
            self.assertEqual(
                engine.reranker.batch_sizes,
                expected_batch_sizes,
            )
            self.assertEqual(
                engine.reranker.logits_to_keep,
                [0] * len(expected_batch_sizes),
            )

    def test_invalid_logits_mode_fails_before_model_initialization(self):
        with self.assertRaisesRegex(ValueError, "RERANKER_LOGITS_MODE"):
            HybridSearchEngine(logits_mode="unknown")

    def test_remote_reranker_scores_candidates_without_loading_local_model(self):
        class FakeInferenceClient:
            def score_relevance_batch(self, query, documents):
                return [0.1 if "unrelated" in document else 0.9 for document in documents]

        engine = HybridSearchEngine(inference_client=FakeInferenceClient())
        ranked = engine.rerank(
            "question",
            [
                {"file_path": "other.py", "content": "unrelated"},
                {"file_path": "answer.py", "content": "evidence"},
            ],
        )

        self.assertEqual(engine.device, "remote")
        self.assertEqual([item["file_path"] for item in ranked], ["answer.py", "other.py"])

    def test_reranker_uses_fast_batch_tokenization_and_preserves_suffix(self):
        class FakeTokenizer:
            pad_token_id = 0

            def __init__(self):
                self.call_kwargs = None

            def __call__(self, texts, **kwargs):
                self.call_kwargs = kwargs
                return {
                    "input_ids": torch.tensor([[0, 11, 12], [21, 22, 23]]),
                    "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]]),
                }

        engine = HybridSearchEngine.__new__(HybridSearchEngine)
        engine.inference_client = None
        engine.device = "cpu"
        engine.reranker_tokenizer = FakeTokenizer()
        engine._prefix_token_ids = [1, 2]
        engine._suffix_token_ids = [3, 4]

        with capture_performance(benchmark_mode=True) as profile:
            inputs = engine._prepare_rerank_inputs("query", ["short", "longer"])

        self.assertTrue(engine.reranker_tokenizer.call_kwargs["padding"])
        self.assertTrue(
            {
                "reranker.prompt_pair_formatting",
                "reranker.tokenization_cpu_wall",
                "reranker.padding_attention_mask_construction",
                "reranker.cpu_to_gpu_transfer",
            }.issubset(profile.as_dict()["durations"])
        )
        self.assertEqual(
            inputs["input_ids"].tolist(),
            [[0, 1, 2, 11, 12, 3, 4], [1, 2, 21, 22, 23, 3, 4]],
        )
        self.assertEqual(
            inputs["attention_mask"].tolist(),
            [[0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]],
        )

    def test_fast_bm25_index_preserves_top_k_ties_and_scores(self):
        from src.hybrid_search import FastBM25Index, tokenize

        corpus = [
            "def authenticate_user(token): return True",
            "class Router: pass",
            "def authenticate_user(token): return False",
            "async def solve_dependencies(req): pass",
            "class HealthCheck: pass",
        ]
        index = FastBM25Index([tokenize(text) for text in corpus])
        query = tokenize("authenticate_user token")
        top_indices, scores = index.top_k_indices(query, top_k=3)
        self.assertEqual(top_indices, [0, 2, 1])
        self.assertGreater(float(scores[0]), 0.0)
        self.assertAlmostEqual(float(scores[0]), float(scores[2]), places=12)
        self.assertEqual(float(scores[1]), 0.0)

    def test_length_sorted_reranker_restores_original_candidate_order(self):
        engine = HybridSearchEngine.__new__(HybridSearchEngine)
        engine.inference_client = None
        engine.rerank_batch_size = 2
        engine.reranker_logits_mode = "last_token_logits"
        engine.device = "cpu"
        engine._no_token_id = 1
        engine._yes_token_id = 2
        seen_batch_lengths = []

        class OrderSensitiveReranker(_FakeReranker):
            def __call__(self, signal, logits_to_keep=0):
                seen_batch_lengths.append([round(float(v), 2) for v in signal.tolist()])
                return super().__call__(signal, logits_to_keep=logits_to_keep)

        engine.reranker = OrderSensitiveReranker()
        engine._prepare_rerank_inputs = lambda query, docs: {
            "signal": torch.tensor([float(len(d)) * 0.02 for d in docs])
        }

        docs = ["x" * 100, "x" * 5, "x" * 50, "x" * 10]
        scores = engine._score_relevance_batch("q", docs)
        self.assertEqual(seen_batch_lengths, [[0.1, 0.2], [1.0, 2.0]])
        self.assertGreater(scores[0], scores[2])
        self.assertGreater(scores[2], scores[3])
        self.assertGreater(scores[3], scores[1])

    def test_length_sorted_embedding_batch_restores_original_order(self):
        gen = EmbeddingGenerator.__new__(EmbeddingGenerator)
        gen.batch_size = 2
        gen.embedding_dim = 2
        gen.device = "cpu"
        gen.model_device = "cpu"
        gen.enable_profiling = False

        def fake_encode(batch):
            arr = np.array([[float(len(t)), 1.0] for t in batch], dtype="float32")
            return arr, {
                "tokenize_seconds": 0.0,
                "transfer_seconds": 0.0,
                "inference_seconds": 0.01,
                "postprocess_seconds": 0.0,
                "total_seconds": 0.01,
                "chunks_per_second": len(batch) / 0.01,
                "input_tokens": sum(len(t) for t in batch),
                "input_tokens_per_second": 100.0,
            }

        gen._encode_with_profile = fake_encode
        vectors = gen.embed_batch(["x" * 30, "x" * 5, "x" * 20, "x" * 8])
        np.testing.assert_array_equal(
            vectors[:, 0],
            np.array([30.0, 5.0, 20.0, 8.0], dtype="float32"),
        )


class RetrievalPipelineTests(unittest.TestCase):
    def test_translated_document_families_do_not_flood_candidates(self):
        candidates = [
            {"id": "ja", "file_path": "docs/ja/docs/how-to/openapi.md"},
            {"id": "en", "file_path": "docs/en/docs/how-to/openapi.md"},
            {"id": "code", "file_path": "fastapi/openapi/utils.py"},
        ]
        selected = CodebaseRAGSystem._deduplicate_candidates(candidates, top_k=3)
        self.assertEqual([item["id"] for item in selected], ["en", "code"])

    def test_request_to_response_question_is_cross_file(self):
        intent = CodebaseRAGSystem._question_intent(
            "How does an incoming HTTP request reach a view and become a response?"
        )
        self.assertEqual(intent, "cross_file")

    def test_flow_shape_takes_priority_over_specific_subject_intents(self):
        questions = [
            "How do invalid requests flow through validation and error handling?",
            "How is the authentication flow tested across middleware and handlers?",
            "What is the execution flow from an API endpoint to a background job?",
            "Explain the application lifecycle from configuration through startup.",
            (
                "How is the authentication architecture divided between middleware "
                "and handlers?"
            ),
        ]

        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(
                    CodebaseRAGSystem._question_intent(question),
                    "cross_file",
                )

    def test_state_transformation_question_is_cross_file_without_flow_keyword(self):
        questions = [
            "How does a parsed command become an executed job?",
            "How does FastAPI turn validation failures and raised exceptions into HTTP responses?",
        ]

        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(
                    CodebaseRAGSystem._question_intent(question),
                    "cross_file",
                )

    def test_specific_intents_remain_when_no_cross_file_shape_is_requested(self):
        cases = {
            "Which error is raised for an invalid token?": "error_handling",
            "Where are authentication tests located?": "tests",
            "Where is the public API router implemented?": "api",
            "Where is the request handler method implemented?": "implementation",
        }

        for question, expected_intent in cases.items():
            with self.subTest(question=question):
                self.assertEqual(
                    CodebaseRAGSystem._question_intent(question),
                    expected_intent,
                )

    def test_path_only_match_cannot_overpower_dual_retriever_match(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        fused = [
            {
                "id": "dual",
                "file_path": "core/query.py",
                "rrf_score": 2.0 / 61.0,
            }
        ]
        path = [
            {
                "id": "path-only",
                "file_path": "docs/api/example.md",
                "path_score": 20.0,
            }
        ]
        merged = system._merge_ranked_candidates(fused, path, top_k=2)
        self.assertEqual(merged[0]["id"], "dual")

    def test_path_scoring_reuses_query_features_and_preserves_scores(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        chunks = [
            {
                "id": str(index),
                "file_path": f"src/auth/session_{index}.py",
                "symbol_name": "create_session",
                "signature": "def create_session(token):",
                "content": "Authentication creates and validates a session token.",
                "symbol_type": "function",
            }
            for index in range(8)
        ]
        query = "Where is the authentication session flow implemented?"
        retrieval_query = "How does authentication establish and validate sessions?"

        with (
            patch.object(
                system,
                "_question_intent",
                wraps=system._question_intent,
            ) as question_intent,
            patch.object(
                system,
                "_query_code_terms",
                wraps=system._query_code_terms,
            ) as query_code_terms,
            patch.object(
                system,
                "_query_path_fragments",
                wraps=system._query_path_fragments,
            ) as query_path_fragments,
            patch.object(
                system,
                "_domain_path_hints",
                wraps=system._domain_path_hints,
            ) as domain_path_hints,
        ):
            results = system._path_intent_search(
                chunks,
                query,
                retrieval_query,
                top_k=8,
            )

        self.assertEqual(
            [(item["id"], item["path_score"]) for item in results],
            [(str(index), 36.0) for index in range(8)],
        )
        question_intent.assert_called_once()
        query_code_terms.assert_called_once()
        query_path_fragments.assert_called_once()
        domain_path_hints.assert_called_once()

    def test_path_scoring_preserves_original_order_on_ties_across_files(self):
        system = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
        chunks = [
            {
                "id": "first_a",
                "file_path": "src/a.py",
                "symbol_name": "alpha",
                "signature": "def alpha():",
                "content": "router handler",
                "symbol_type": "function",
            },
            {
                "id": "b_tie",
                "file_path": "src/b.py",
                "symbol_name": "beta",
                "signature": "def beta():",
                "content": "router handler",
                "symbol_type": "function",
            },
            {
                "id": "second_a",
                "file_path": "src/a.py",
                "symbol_name": "alpha2",
                "signature": "def alpha2():",
                "content": "router handler",
                "symbol_type": "function",
            },
        ]
        results = system._path_intent_search(
            chunks,
            "Where is the router handler?",
            "Where is the router handler?",
            top_k=3,
        )
        self.assertEqual([item["id"] for item in results], ["first_a", "b_tie", "second_a"])

    def test_unicode_before_symbol_does_not_corrupt_symbol_name(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.py"
            path.write_text(
                '# café introduces multibyte text\n\nclass QuerySet:\n    def filter(self):\n        return self\n',
                encoding="utf-8",
            )
            profile = {}
            chunks = CodeParser().chunk_file(str(path), directory, profile=profile)

        names = {chunk["symbol_name"] for chunk in chunks}
        self.assertIn("QuerySet", names)
        self.assertIn("QuerySet.filter", names)
        self.assertGreaterEqual(profile["parse_seconds"], 0.0)
        self.assertGreaterEqual(profile["chunk_seconds"], 0.0)
        self.assertEqual(profile["chunk_count"], len(chunks))


class QdrantVectorStoreTests(unittest.TestCase):
    def test_read_only_store_skips_index_creation_and_rejects_writes(self):
        client = QdrantClient(location=":memory:")
        client.create_collection(
            collection_name="readonly_code_compass",
            vectors_config=models.VectorParams(
                size=3,
                distance=models.Distance.COSINE,
            ),
        )

        store = QdrantVectorStore(
            embedding_dim=3,
            client=client,
            collection_name="readonly_code_compass",
            read_only=True,
        )

        self.assertEqual(
            client.get_collection("readonly_code_compass").payload_schema,
            {},
        )
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            store.add_embeddings(np.array([[1.0, 0.0, 0.0]]), [{}])
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            store.clear()
        self.assertEqual(store.get_stats()["total_vectors"], 0)
        store.close()

    def test_repository_cache_generation_is_replaced_only_after_activation(self):
        client = QdrantClient(location=":memory:")
        store = QdrantVectorStore(
            embedding_dim=3,
            client=client,
            collection_name="test_code_compass",
        )
        store.upsert_batch_size = 1
        metadata = [
            {
                "repository_key": "github:owner/repo@main",
                "cache_generation": "generation-1",
                "cache_ready": False,
                "file_path": "src/relevant.py",
                "symbol_name": "relevant",
                "signature": "def relevant():",
                "content": "relevant implementation",
                "searchable_text": "src relevant implementation",
            },
            {
                "repository_key": "github:owner/repo@main",
                "cache_generation": "generation-1",
                "cache_ready": False,
                "file_path": "src/secondary.py",
                "symbol_name": "secondary",
                "signature": "def secondary():",
                "content": "secondary implementation",
                "searchable_text": "src secondary implementation",
            },
            {
                "repository_key": "github:owner/other@main",
                "cache_generation": "other-generation",
                "cache_ready": True,
                "file_path": "src/other.py",
                "symbol_name": "other",
                "signature": "def other():",
                "content": "other implementation",
                "searchable_text": "src other implementation",
            },
        ]
        ids = store.add_embeddings(
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype="float32",
            ),
            metadata,
        )

        self.assertEqual(len(ids), 3)
        self.assertEqual(store.last_upsert_profile["upsert_calls"], 3)
        self.assertEqual(store.last_upsert_profile["points_per_request"], [1, 1, 1])
        self.assertEqual(store.last_upsert_profile["insertion_mode"], "individual")
        self.assertEqual(store.get_stats()["total_vectors"], 3)
        self.assertEqual(store.get_repository_chunks("github:owner/repo@main"), [])

        store.activate_repository_generation(
            "github:owner/repo@main",
            "generation-1",
        )

        hits = store.search(
            np.array([1.0, 0.0, 0.0], dtype="float32"),
            k=5,
            repository_key="github:owner/repo@main",
        )
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0][1]["file_path"], "src/relevant.py")

        restored = store.get_repository_chunks("github:owner/repo@main")
        self.assertEqual(len(restored), 2)
        self.assertEqual(
            {chunk["content"] for chunk in restored},
            {"relevant implementation", "secondary implementation"},
        )

        store.add_embeddings(
            np.array([[0.0, 1.0, 0.0]], dtype="float32"),
            [
                {
                    "repository_key": "github:owner/repo@main",
                    "cache_generation": "generation-2",
                    "cache_ready": False,
                    "file_path": "src/replacement.py",
                    "symbol_name": "replacement",
                    "signature": "def replacement():",
                    "content": "replacement implementation",
                    "searchable_text": "src replacement implementation",
                }
            ],
        )
        self.assertEqual(
            {chunk["file_path"] for chunk in store.get_repository_chunks("github:owner/repo@main")},
            {"src/relevant.py", "src/secondary.py"},
        )

        store.activate_repository_generation(
            "github:owner/repo@main",
            "generation-2",
        )
        self.assertEqual(
            [chunk["file_path"] for chunk in store.get_repository_chunks("github:owner/repo@main")],
            ["src/replacement.py"],
        )
        self.assertEqual(store.get_stats()["total_vectors"], 2)

        store.delete_repository_cache("github:owner/repo@main")
        self.assertEqual(store.get_repository_chunks("github:owner/repo@main"), [])
        self.assertEqual(store.get_stats()["total_vectors"], 1)

        store.clear()
        self.assertEqual(store.get_stats()["total_vectors"], 0)


if __name__ == "__main__":
    unittest.main()
