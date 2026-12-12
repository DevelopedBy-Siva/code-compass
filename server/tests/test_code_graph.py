import unittest

from src.code_graph import (
    CodeGraph, CodeGraphProvider, merge_graph_candidates, select_rerank_pool,
)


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


if __name__ == "__main__":
    unittest.main()
