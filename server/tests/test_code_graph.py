import sys
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from src.code_graph import (
    CodeGraph, CodeGraphProvider, merge_graph_candidates, select_rerank_pool,
)
from src.code_parser import CodeParser
from src.hybrid_search import FastBM25Index, HybridSearchEngine, tokenize
from src.local_index_cache import LocalIndexRegistry
from src.rag_system import CodebaseRAGSystem, Repository


class CodeGraphTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {
                "id": "class-a", "file_path": "pkg/a.py", "language": "python",
                "symbol_name": "A", "symbol_type": "class_definition",
                "line_start": 1, "line_end": 5, "metadata_json": {},
                "content": "class A:\n    def run(self):\n        helper()\n",
            },
            {
                "id": "run-a", "file_path": "pkg/a.py", "language": "python",
                "symbol_name": "A.run", "symbol_type": "function_definition",
                "line_start": 2, "line_end": 3, "metadata_json": {"parent": "A"},
                "content": "def run(self):\n    helper()\n",
            },
            {
                "id": "helper", "file_path": "pkg/b.py", "language": "python",
                "symbol_name": "helper", "symbol_type": "function_definition",
                "line_start": 1, "line_end": 2, "metadata_json": {},
                "content": "def helper():\n    downstream()\n",
            },
            {
                "id": "downstream", "file_path": "pkg/c.py", "language": "python",
                "symbol_name": "downstream", "symbol_type": "function_definition",
                "line_start": 1, "line_end": 2, "metadata_json": {},
                "content": "def downstream():\n    pass\n",
            },
        ]

    def test_contains_calls_and_bounded_depth(self):
        graph = CodeGraphProvider().build("github:owner/repo", "abc", self.chunks)
        by_name = {node.qualified_name: node.id for node in graph.nodes.values()}
        self.assertIn((by_name["A"], by_name["A.run"], "CONTAINS"),
                      {(e.source, e.target, e.relationship) for e in graph.edges})
        self.assertIn((by_name["A.run"], by_name["helper"], "CALLS"),
                      {(e.source, e.target, e.relationship) for e in graph.edges})
        expanded = graph.expand(["run-a"], max_depth=1)
        self.assertEqual(["helper"], [item[0].chunk_id for item in expanded])

    def test_revision_scoped_identity_and_artifact_round_trip(self):
        provider = CodeGraphProvider()
        first = provider.build("github:owner/repo", "commit-a", self.chunks)
        second = provider.build("github:owner/repo", "commit-b", self.chunks)
        first_id = first.by_chunk["run-a"]
        second_id = second.by_chunk["run-a"]
        self.assertNotEqual(first_id, second_id)
        restored = CodeGraph.from_serializable(
            first.to_serializable(), repository_key="github:owner/repo", revision="COMMIT-A"
        )
        self.assertEqual(first.edges, restored.edges)
        with self.assertRaises(ValueError):
            CodeGraph.from_serializable(
                first.to_serializable(), repository_key="github:owner/repo", revision="commit-b"
            )

    def test_inheritance_and_import_edges(self):
        chunks = [
            {"id": "file-a", "file_path": "pkg/a.py", "language": "python",
             "symbol_name": "a.py:module-overview", "symbol_type": "file_overview",
             "line_start": 1, "line_end": 1, "metadata_json": {"imports": ["pkg.b"]},
             "content": ""},
            {"id": "class-a", "file_path": "pkg/a.py", "language": "python",
             "symbol_name": "A", "symbol_type": "class_definition",
             "line_start": 3, "line_end": 4, "metadata_json": {},
             "content": "class A:\n    pass\n"},
            {"id": "file-b", "file_path": "pkg/b.py", "language": "python",
             "symbol_name": "b.py:module-overview", "symbol_type": "file_overview",
             "line_start": 1, "line_end": 1, "metadata_json": {"imports": []},
             "content": ""},
            {"id": "class-b", "file_path": "pkg/b.py", "language": "python",
             "symbol_name": "B", "symbol_type": "class_definition",
             "line_start": 1, "line_end": 2, "metadata_json": {},
             "content": "class B(A):\n    pass\n"},
        ]
        graph = CodeGraphProvider().build("repo", "revision", chunks)
        relationships = {(graph.nodes[e.source].chunk_id, graph.nodes[e.target].chunk_id, e.relationship)
                         for e in graph.edges}
        self.assertIn(("class-b", "class-a", "INHERITS"), relationships)
        self.assertIn(("file-a", "file-b", "IMPORTS"), relationships)

    def test_graph_candidate_dedup_preserves_provenance_and_scores(self):
        hybrid = [{"id": "same", "rrf_score": 0.25, "semantic_score": 0.9,
                   "retrieval_sources": ["dense"]}]
        graph = [{"id": "same", "rrf_score": 0.0, "graph_relationship": "CALLS",
                  "retrieval_sources": ["graph"]},
                 {"id": "extra", "graph_relationship": "CALLS", "retrieval_sources": ["graph"]}]
        merged = merge_graph_candidates(hybrid, graph, 10)
        by_id = {item["id"]: item for item in merged}
        self.assertEqual(2, len(merged))
        self.assertEqual(0.25, by_id["same"]["rrf_score"])
        self.assertEqual(["dense", "graph"], by_id["same"]["retrieval_sources"])
        self.assertIn("extra", by_id)

    def test_graph_candidates_are_added_to_existing_rerank_pool(self):
        candidates = [
            {"id": f"hybrid-{i}", "retrieval_sources": ["dense"], "rrf_score": 1 - i / 100}
            for i in range(10)
        ] + [
            {"id": "graph-candidate", "retrieval_sources": ["graph"], "rrf_score": 0.0}
        ]
        pool = select_rerank_pool(candidates, base_limit=3, graph_limit=24)
        self.assertEqual(["hybrid-0", "hybrid-1", "hybrid-2", "graph-candidate"],
                         [item["id"] for item in pool])

    def test_select_rerank_pool_does_not_charge_hybrid_graph_overlap_against_graph_limit(self):
        candidates = [
            {"id": "hybrid-and-graph", "retrieval_sources": ["dense", "graph"], "rrf_score": 0.9},
            {"id": "hybrid-only", "retrieval_sources": ["dense"], "rrf_score": 0.8},
            {"id": "graph-only-1", "retrieval_sources": ["graph"], "rrf_score": 0.0},
            {"id": "graph-only-2", "retrieval_sources": ["graph"], "rrf_score": 0.0},
        ]
        pool = select_rerank_pool(candidates, base_limit=2, graph_limit=1)
        self.assertEqual(
            ["hybrid-and-graph", "hybrid-only", "graph-only-1"],
            [item["id"] for item in pool],
        )

    def test_multihop_chain_depth_limits_and_incoming_caller_traversal(self):
        chunks = [
            {
                "id": "first", "file_path": "flow.py", "language": "python",
                "symbol_name": "first", "symbol_type": "function_definition",
                "line_start": 1, "line_end": 2, "metadata_json": {},
                "content": "def first():\n    second()\n",
            },
            {
                "id": "second", "file_path": "flow.py", "language": "python",
                "symbol_name": "second", "symbol_type": "function_definition",
                "line_start": 4, "line_end": 5, "metadata_json": {},
                "content": "def second():\n    third()\n",
            },
            {
                "id": "third", "file_path": "flow.py", "language": "python",
                "symbol_name": "third", "symbol_type": "function_definition",
                "line_start": 7, "line_end": 8, "metadata_json": {},
                "content": "def third():\n    fourth()\n",
            },
            {
                "id": "fourth", "file_path": "flow.py", "language": "python",
                "symbol_name": "fourth", "symbol_type": "function_definition",
                "line_start": 10, "line_end": 11, "metadata_json": {},
                "content": "def fourth():\n    pass\n",
            },
        ]
        graph = CodeGraphProvider().build("repo", "rev", chunks)

        self.assertEqual([], graph.expand(["first"], max_depth=0))
        self.assertEqual(
            ["second"],
            [item[0].chunk_id for item in graph.expand(["first"], max_depth=1)],
        )
        self.assertEqual(
            ["second", "third"],
            [item[0].chunk_id for item in graph.expand(["first"], max_depth=2)],
        )
        # No traversal beyond configured depth=2 (fourth is at depth 3).
        expanded_ids = [item[0].chunk_id for item in graph.expand(["first"], max_depth=2)]
        self.assertNotIn("fourth", expanded_ids)

        # Incoming/caller traversal on the built graph and round-tripped graph.
        restored = CodeGraph.from_serializable(
            graph.to_serializable(), repository_key="repo", revision="rev"
        )
        self.assertEqual(
            ["second"],
            [item[0].chunk_id for item in restored.expand(["third"], max_depth=1, direction="incoming")],
        )
        self.assertEqual(
            ["second", "first"],
            [item[0].chunk_id for item in restored.expand(["third"], max_depth=2, direction="incoming")],
        )
        self.assertEqual(
            ["third", "first"],
            [item[0].chunk_id for item in restored.expand(["second"], max_depth=1, direction="both")],
        )

    def test_candidate_and_neighbor_limits_are_enforced(self):
        chunks = [
            {
                "id": "root", "file_path": "m.py", "language": "python",
                "symbol_name": "root", "symbol_type": "function_definition",
                "line_start": 1, "line_end": 5, "metadata_json": {},
                "content": "def root():\n    a()\n    b()\n    c()\n    d()\n",
            },
            {
                "id": "anchor2", "file_path": "m.py", "language": "python",
                "symbol_name": "anchor2", "symbol_type": "function_definition",
                "line_start": 7, "line_end": 9, "metadata_json": {},
                "content": "def anchor2():\n    e()\n",
            },
        ] + [
            {
                "id": name, "file_path": "m.py", "language": "python",
                "symbol_name": name, "symbol_type": "function_definition",
                "line_start": 10 + i * 2, "line_end": 11 + i * 2, "metadata_json": {},
                "content": f"def {name}():\n    pass\n",
            }
            for i, name in enumerate(["a", "b", "c", "d", "e"])
        ]
        graph = CodeGraphProvider().build("repo", "rev", chunks)
        limited_neighbors = graph.expand(
            ["root"], max_depth=1, max_neighbors_per_anchor=2, max_candidates=10
        )
        self.assertEqual(2, len(limited_neighbors))
        limited_total = graph.expand(
            ["root", "anchor2"], max_depth=1, max_neighbors_per_anchor=4, max_candidates=3
        )
        self.assertEqual(3, len(limited_total))

    def test_class_method_execution_path_resolves_self_and_preserves_ambiguity_safety(self):
        chunks = [
            {
                "id": "cls-base", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "BaseClient", "symbol_type": "class_definition_overview",
                "line_start": 1, "line_end": 10, "signature": "class BaseClient:",
                "metadata_json": {}, "content": "class BaseClient:\n    pass\n",
            },
            {
                "id": "base-timeout", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "BaseClient._set_timeout", "symbol_type": "function_definition",
                "line_start": 3, "line_end": 5, "metadata_json": {"parent": "BaseClient"},
                "content": "def _set_timeout(self, request):\n    return request\n",
            },
            {
                "id": "cls-client", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "Client", "symbol_type": "class_definition_overview",
                "line_start": 12, "line_end": 50, "signature": "class Client(BaseClient):",
                "metadata_json": {}, "content": "class Client(BaseClient):\n    pass\n",
            },
            {
                "id": "client-send", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "Client.send", "symbol_type": "function_definition",
                "line_start": 14, "line_end": 20, "metadata_json": {"parent": "Client"},
                "content": (
                    "def send(self, request):\n"
                    "    self._set_timeout(request)\n"
                    "    return self._send_handling_auth(request)\n"
                ),
            },
            {
                "id": "client-auth", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "Client._send_handling_auth", "symbol_type": "function_definition",
                "line_start": 22, "line_end": 26, "metadata_json": {"parent": "Client"},
                "content": "def _send_handling_auth(self, request):\n    return self._send_handling_redirects(request)\n",
            },
            {
                "id": "client-redirects", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "Client._send_handling_redirects", "symbol_type": "function_definition",
                "line_start": 28, "line_end": 32, "metadata_json": {"parent": "Client"},
                "content": "def _send_handling_redirects(self, request):\n    return self._send_single_request(request)\n",
            },
            {
                "id": "client-single", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "Client._send_single_request", "symbol_type": "function_definition",
                "line_start": 34, "line_end": 39, "metadata_json": {"parent": "Client"},
                "content": (
                    "def _send_single_request(self, request):\n"
                    "    transport = self._transport_for_url(request.url)\n"
                    "    return transport.handle_request(request)\n"
                ),
            },
            {
                "id": "client-transport", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "Client._transport_for_url", "symbol_type": "function_definition",
                "line_start": 41, "line_end": 44, "metadata_json": {"parent": "Client"},
                "content": "def _transport_for_url(self, url):\n    return self._transport\n",
            },
            # Competing AsyncClient methods with identical short names
            {
                "id": "async-auth", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "AsyncClient._send_handling_auth", "symbol_type": "function_definition",
                "line_start": 60, "line_end": 63, "metadata_json": {"parent": "AsyncClient"},
                "content": "async def _send_handling_auth(self, request):\n    return await self._send_handling_redirects(request)\n",
            },
            {
                "id": "async-redirects", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "AsyncClient._send_handling_redirects", "symbol_type": "function_definition",
                "line_start": 65, "line_end": 68, "metadata_json": {"parent": "AsyncClient"},
                "content": "async def _send_handling_redirects(self, request):\n    return await self._send_single_request(request)\n",
            },
            {
                "id": "async-single", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "AsyncClient._send_single_request", "symbol_type": "function_definition",
                "line_start": 70, "line_end": 73, "metadata_json": {"parent": "AsyncClient"},
                "content": "async def _send_single_request(self, request):\n    return self._transport_for_url(request.url)\n",
            },
            {
                "id": "async-transport", "file_path": "httpx/_client.py", "language": "python",
                "symbol_name": "AsyncClient._transport_for_url", "symbol_type": "function_definition",
                "line_start": 75, "line_end": 78, "metadata_json": {"parent": "AsyncClient"},
                "content": "def _transport_for_url(self, url):\n    return self._transport\n",
            },
            # Multiple handle_request implementations (must remain ambiguous for transport.handle_request)
            {
                "id": "http-handle", "file_path": "httpx/_transports/default.py", "language": "python",
                "symbol_name": "HTTPTransport.handle_request", "symbol_type": "function_definition",
                "line_start": 10, "line_end": 12, "metadata_json": {"parent": "HTTPTransport"},
                "content": "def handle_request(self, request):\n    return None\n",
            },
            {
                "id": "mock-handle", "file_path": "httpx/_transports/mock.py", "language": "python",
                "symbol_name": "MockTransport.handle_request", "symbol_type": "function_definition",
                "line_start": 10, "line_end": 12, "metadata_json": {"parent": "MockTransport"},
                "content": "def handle_request(self, request):\n    return None\n",
            },
        ]
        graph = CodeGraphProvider().build("repo", "rev", chunks)
        call_edges = {
            (graph.nodes[e.source].symbol_name if hasattr(graph.nodes[e.source], "symbol_name") else graph.nodes[e.source].qualified_name,
             graph.nodes[e.target].qualified_name)
            for e in graph.edges
            if e.relationship == "CALLS"
        }
        self.assertIn(("Client.send", "BaseClient._set_timeout"), call_edges)
        self.assertIn(("Client.send", "Client._send_handling_auth"), call_edges)
        self.assertIn(("Client._send_handling_auth", "Client._send_handling_redirects"), call_edges)
        self.assertIn(("Client._send_handling_redirects", "Client._send_single_request"), call_edges)
        self.assertIn(("Client._send_single_request", "Client._transport_for_url"), call_edges)
        # Must NOT mis-resolve self.* to AsyncClient or ambiguous transport.handle_request().
        self.assertNotIn(("Client.send", "AsyncClient._send_handling_auth"), call_edges)
        self.assertNotIn(("Client._send_single_request", "HTTPTransport.handle_request"), call_edges)
        self.assertNotIn(("Client._send_single_request", "MockTransport.handle_request"), call_edges)

        expanded = graph.expand(
            ["client-send"], max_depth=4, follow_up_relationships={"CALLS"}
        )
        expanded_names = [node.qualified_name for node, *_ in expanded]
        self.assertIn("Client._send_handling_auth", expanded_names)
        self.assertIn("Client._send_handling_redirects", expanded_names)
        self.assertIn("Client._send_single_request", expanded_names)
        self.assertIn("Client._transport_for_url", expanded_names)
        self.assertNotIn("AsyncClient._send_handling_auth", expanded_names)

    def test_ambiguous_bare_symbols_do_not_create_unsafe_edges(self):
        chunks = [
            {
                "id": "run", "file_path": "app.py", "language": "python",
                "symbol_name": "run", "symbol_type": "function_definition",
                "line_start": 1, "line_end": 2, "metadata_json": {},
                "content": "def run():\n    helper()\n",
            },
            {
                "id": "helper-a", "file_path": "a.py", "language": "python",
                "symbol_name": "helper", "symbol_type": "function_definition",
                "line_start": 1, "line_end": 2, "metadata_json": {},
                "content": "def helper():\n    return 1\n",
            },
            {
                "id": "helper-b", "file_path": "b.py", "language": "python",
                "symbol_name": "helper", "symbol_type": "function_definition",
                "line_start": 1, "line_end": 2, "metadata_json": {},
                "content": "def helper():\n    return 2\n",
            },
        ]
        graph = CodeGraphProvider().build("repo", "rev", chunks)
        calls = [e for e in graph.edges if e.relationship == "CALLS"]
        self.assertEqual([], calls)

    def test_rag_retrieval_expands_flow_through_reranker_and_supports_caller_and_fallback(self):
        client_source = '''class BaseClient:
    def _set_timeout(self, request):
        return request

class Client(BaseClient):
    def send(self, request):
        self._set_timeout(request)
        return self._send_handling_auth(request)

    def _send_handling_auth(self, request):
        return self._send_handling_redirects(request)

    def _send_handling_redirects(self, request):
        return self._send_single_request(request)

    def _send_single_request(self, request):
        transport = self._transport_for_url(request.url)
        return transport.handle_request(request)

    def _transport_for_url(self, url):
        return self._transport

class AsyncClient(BaseClient):
    async def _send_handling_auth(self, request):
        return await self._send_handling_redirects(request)

    async def _send_handling_redirects(self, request):
        return await self._send_single_request(request)

    async def _send_single_request(self, request):
        return self._transport_for_url(request.url)

    def _transport_for_url(self, url):
        return self._transport
'''
        transport_source = '''class HTTPTransport:
    def handle_request(self, request):
        return "response"
'''
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "httpx").mkdir()
            (root / "httpx" / "_client.py").write_text(client_source, encoding="utf-8")
            (root / "httpx" / "_transport.py").write_text(transport_source, encoding="utf-8")
            # Add filler modules so len(merged) reaches search_depth (regression test for merge truncation).
            for idx in range(60):
                (root / f"filler_{idx}.py").write_text(
                    f"def filler_fn_{idx}():\n    return {idx}\n",
                    encoding="utf-8",
                )

            parser = CodeParser()
            chunks = []
            for path in sorted(root.rglob("*.py")):
                for idx, chunk in enumerate(parser.chunk_file(str(path), str(root))):
                    chunk = dict(chunk)
                    chunk["id"] = f"{chunk['file_path']}::{chunk['symbol_name']}::{idx}"
                    chunks.append(chunk)

            graph = CodeGraphProvider().build("github:owner/httpx", "rev1", chunks)
            by_symbol = {c["symbol_name"]: c for c in chunks}

            class _FakeEmbedder:
                model_name = "fake-embedder"
                def get_embedding_dim(self):
                    return 4
                def embed_text(self, text):
                    return [0.1, 0.2, 0.3, 0.4]

            class _FakeVectorStore:
                def search(self, query_embedding, k=10, repository_key=None, generation=None):
                    # Intentionally omit _send_handling_auth and _send_handling_redirects from dense top hits
                    # so only graph expansion can bring them in alongside filler chunks.
                    priority = [
                        by_symbol["Client.send"],
                        by_symbol["HTTPTransport.handle_request"],
                        by_symbol["Client._send_single_request"],
                    ]
                    fillers = [c for c in chunks if c["symbol_name"].startswith("filler_fn_")][:k]
                    ordered = priority + fillers
                    return [(0.9 - i * 0.005, c) for i, c in enumerate(ordered[:k])]

            rerank_calls = []
            class _StubHybrid(HybridSearchEngine):
                def __init__(self):
                    self.inference_client = None
                    self.reranker_logits_mode = "full_logits"
                    self.reranker_model_name = "stub-reranker"
                    self.rerank_batch_size = 4
                    self._repo_indexes = {}
                    import threading
                    self._index_lock = threading.Lock()
                def rerank(self, query, candidates, top_k=None):
                    rerank_calls.append((query, [c["symbol_name"] for c in candidates]))
                    wanted = {
                        "Client.send": 0.99,
                        "Client._send_handling_auth": 0.96,
                        "Client._send_handling_redirects": 0.95,
                        "Client._send_single_request": 0.94,
                        "Client._transport_for_url": 0.93,
                        "HTTPTransport.handle_request": 0.92,
                    }
                    scored = []
                    for item in candidates:
                        enriched = dict(item)
                        enriched["rerank_score"] = wanted.get(item.get("symbol_name"), 0.1)
                        scored.append(enriched)
                    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
                    return scored[:top_k] if top_k is not None else scored

            rag = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
            rag.settings = None
            rag.embedder = _FakeEmbedder()
            rag.vector_store = _FakeVectorStore()
            rag.hybrid_search = _StubHybrid()
            rag.cache = None
            rag.repo_lock = threading.Lock()
            rag.repo_chunks = {}
            rag._repo_path_indexes = {}
            rag._retrieval_executor = None
            rag.sessions = {}
            rag.indexing_progress = {}
            bm25 = FastBM25Index([tokenize(c.get("searchable_text") or c.get("content") or "") for c in chunks])
            rag.local_index_registry = LocalIndexRegistry(max_bytes=10_000_000, max_repos=4)
            snap = LocalIndexRegistry.build_snapshot(
                repository_key="github:owner/httpx",
                cache_generation="gen-1",
                source_revision="rev1",
                file_count=62,
                indexed_at=datetime.now(timezone.utc),
                chunks=chunks,
                bm25=bm25,
                path_index=rag._build_path_index(chunks),
                hydrated_from="test",
                code_graph=graph,
            )
            rag.local_index_registry.put(snap)

            repo = Repository(
                id=1,
                session_key="s1",
                session_expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
                github_url="https://github.com/owner/httpx",
                repository_key="github:owner/httpx",
                source_url="https://github.com/owner/httpx",
                owner="owner",
                name="httpx",
                branch="main",
                source_revision="rev1",
                cache_generation="gen-1",
                status="indexed",
            )
            rag.repositories = {1: repo}
            rag._sync_session_from_redis = lambda session_key, touch=True: (False, None)
            rag._cleanup_expired_sessions = lambda: None
            rag._touch_session = lambda key: None

            # 1) Execution-flow query: reaches intermediate methods and passes them through reranker.
            flow_res = rag.answer_question(
                repo_id=1,
                session_key="s1",
                question="Starting from Client.send(), trace every HTTPX method called before transport.handle_request() is reached.",
                top_k=6,
                retrieval_only=True,
            )
            self.assertTrue(rerank_calls)
            reranked_symbols = set(rerank_calls[-1][1])
            self.assertIn("Client._send_handling_auth", reranked_symbols)
            self.assertIn("Client._send_handling_redirects", reranked_symbols)
            final_symbols = [s["symbol_name"] for s in flow_res["sources"]]
            self.assertIn("Client.send", final_symbols)
            self.assertIn("Client._send_handling_auth", final_symbols)
            self.assertIn("Client._send_handling_redirects", final_symbols)
            self.assertIn("Client._send_single_request", final_symbols)
            self.assertIn("Client._transport_for_url", final_symbols)
            self.assertIn("HTTPTransport.handle_request", final_symbols)

            # 2) Caller query: incoming traversal from Client._send_single_request finds Client._send_handling_redirects.
            caller_res = rag.answer_question(
                repo_id=1,
                session_key="s1",
                question="What calls Client._send_single_request?",
                top_k=6,
                retrieval_only=True,
            )
            self.assertIn("Client._send_handling_redirects", set(rerank_calls[-1][1]))
            self.assertIn(
                "Client._send_handling_redirects",
                [s["symbol_name"] for s in caller_res["sources"]],
            )

            # 3) Ordinary query keeps depth=1 (Client.send -> _send_handling_auth, not depth-2 _send_handling_redirects via graph).
            with patch.object(graph, "expand", wraps=graph.expand) as expand_spy:
                rag.answer_question(
                    repo_id=1,
                    session_key="s1",
                    question="How is Client.send implemented?",
                    top_k=6,
                    retrieval_only=True,
                )
                self.assertEqual(expand_spy.call_args.kwargs["max_depth"], 1)

            # 4) Fallback to ordinary retrieval when graph expansion produces nothing.
            with patch.object(graph, "expand", return_value=[]):
                fallback_res = rag.answer_question(
                    repo_id=1,
                    session_key="s1",
                    question="Starting from Client.send(), trace every HTTPX method called before transport.handle_request() is reached.",
                    top_k=6,
                    retrieval_only=True,
                )
                self.assertTrue(len(fallback_res["sources"]) > 0)
                self.assertIn("Client.send", [s["symbol_name"] for s in fallback_res["sources"]])


if __name__ == "__main__":
    unittest.main()
