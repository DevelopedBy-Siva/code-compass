"""Small, revision-scoped structural graph over indexed source chunks.

The provider intentionally uses only indexed chunk metadata and Python's AST. It
is an auxiliary retrieval signal; source chunks remain the only answer evidence.
"""

from __future__ import annotations

import ast
import hashlib
import textwrap
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable

from src.performance import profile_duration_ms, profile_observe


GRAPH_SCHEMA_VERSION = "1"
_FUNCTION_TYPES = {
    "function_definition", "function_declaration", "method_declaration",
    "method_definition", "function_item",
}
_CLASS_TYPES = {
    "class_definition", "class_declaration", "class_specifier", "struct_specifier",
    "struct_item", "interface_declaration", "trait_item", "impl_item",
    "enum_declaration", "enum_item",
}


@dataclass(frozen=True)
class GraphNode:
    id: str
    qualified_name: str
    entity_type: str
    file_path: str
    start_line: int
    end_line: int
    chunk_id: str


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    relationship: str


class CodeGraphProvider:
    """Build and traverse a bounded static graph without external graph packages."""

    def build(self, repository_key: str, revision: str | None, chunks: list[dict]) -> "CodeGraph":
        started = time.perf_counter()
        nodes: dict[str, GraphNode] = {}
        by_name: dict[str, list[str]] = defaultdict(list)
        by_chunk: dict[str, str] = {}
        chunk_by_id = {str(c.get("id")): c for c in chunks if c.get("id")}
        for chunk in chunks:
            kind = _entity_type(chunk)
            if kind is None or not chunk.get("id") or not chunk.get("symbol_name"):
                continue
            qualified = str(chunk["symbol_name"])
            file_path = str(chunk.get("file_path") or "")
            content_identity = str(chunk.get("chunk_hash") or hashlib.sha256(
                str(chunk.get("searchable_text") or chunk.get("content") or "").encode("utf-8")
            ).hexdigest())
            identity = "\0".join((repository_key, (revision or "").lower(), file_path, qualified,
                                   str(chunk.get("line_start") or 0),
                                   str(chunk.get("line_end") or 0), content_identity))
            node_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            node = GraphNode(node_id, qualified, kind, file_path,
                             int(chunk.get("line_start") or 0), int(chunk.get("line_end") or 0),
                             str(chunk["id"]))
            nodes[node_id] = node
            by_name[qualified].append(node_id)
            by_name[qualified.rsplit(".", 1)[-1]].append(node_id)
            by_chunk[node.chunk_id] = node_id

        edges: set[GraphEdge] = set()
        file_nodes = {
            node.file_path: node.id for node in nodes.values() if node.entity_type == "file"
        }
        for node in nodes.values():
            file_id = file_nodes.get(node.file_path)
            if file_id and node.id != file_id:
                edges.add(GraphEdge(file_id, node.id, "CONTAINS"))
            if node.entity_type == "file":
                chunk = chunk_by_id.get(node.chunk_id, {})
                metadata = chunk.get("metadata_json") or {}
                if not isinstance(metadata, dict):
                    metadata = {}
                for imported in metadata.get("imports", ()):
                    module = str(imported).lstrip(".").replace(".", "/").strip("/")
                    if not module:
                        continue
                    for target_path, target_id in file_nodes.items():
                        if target_path.endswith(module + ".py") or target_path.endswith(module + "/__init__.py"):
                            edges.add(GraphEdge(node.id, target_id, "IMPORTS"))
        for chunk_id, node_id in by_chunk.items():
            chunk = chunk_by_id[chunk_id]
            node = nodes[node_id]
            metadata = chunk.get("metadata_json") or {}
            if not isinstance(metadata, dict):
                metadata = {}
            parent = str(metadata.get("parent") or "")
            if parent:
                for parent_id in by_name.get(parent, ()):
                    if nodes[parent_id].entity_type in {"class", "module"}:
                        edges.add(GraphEdge(parent_id, node_id, "CONTAINS"))
            if node.entity_type not in {"function", "method", "class"} or chunk.get("language") != "python":
                continue
            try:
                tree = ast.parse(textwrap.dedent(str(chunk.get("content") or "")))
            except (SyntaxError, ValueError):
                continue
            if node.entity_type == "class":
                for item in ast.walk(tree):
                    if isinstance(item, ast.ClassDef):
                        for base in item.bases:
                            name = _ast_name(base)
                            target_id = _unique_target(name, by_name, nodes)
                            if target_id:
                                edges.add(GraphEdge(node_id, target_id, "INHERITS"))
                        break
            for item in ast.walk(tree):
                if isinstance(item, ast.Call):
                    name = _ast_name(item.func)
                    target_id = _unique_target(name, by_name, nodes)
                    if target_id and target_id != node_id:
                        edges.add(GraphEdge(node_id, target_id, "CALLS"))
                elif isinstance(item, ast.ImportFrom):
                    module = (item.module or "").replace(".", "/")
                    if module:
                        for target in nodes.values():
                            if target.file_path.endswith(module + ".py") or target.file_path.endswith(module + "/__init__.py"):
                                edges.add(GraphEdge(node_id, target.id, "IMPORTS"))
                elif isinstance(item, ast.Name):
                    target_id = _unique_target(item.id, by_name, nodes)
                    if target_id and target_id != node_id:
                        edges.add(GraphEdge(node_id, target_id, "REFERENCES"))

        graph = CodeGraph(repository_key, (revision or "").lower(), nodes, tuple(sorted(
            edges, key=lambda e: (e.source, e.relationship, e.target)
        )), by_chunk)
        profile_duration_ms("graph.build_ms", (time.perf_counter() - started) * 1000)
        profile_observe("graph.node_count", len(graph.nodes))
        profile_observe("graph.edge_count", len(graph.edges))
        return graph


class CodeGraph:
    def __init__(self, repository_key: str, revision: str, nodes: dict[str, GraphNode],
                 edges: tuple[GraphEdge, ...], by_chunk: dict[str, str]):
        self.repository_key = repository_key
        self.revision = revision
        self.nodes = nodes
        self.edges = edges
        self.by_chunk = by_chunk
        self._outgoing: dict[str, list[GraphEdge]] = defaultdict(list)
        for edge in edges:
            self._outgoing[edge.source].append(edge)

    def expand(self, anchor_chunk_ids: Iterable[str], *, max_depth: int = 1,
               max_neighbors_per_anchor: int = 8, max_candidates: int = 24,
               relationships: set[str] | None = None) -> list[tuple[GraphNode, GraphEdge, int, str]]:
        allowed = relationships if relationships is not None else {
            "CALLS", "INHERITS", "CONTAINS", "REFERENCES", "IMPORTS"
        }
        output = []
        seen_chunks = set(anchor_chunk_ids)
        for anchor_chunk_id in anchor_chunk_ids:
            start = self.by_chunk.get(anchor_chunk_id)
            if not start:
                continue
            queue = deque([(start, 0)])
            seen_nodes = {start}
            per_anchor = 0
            while queue and per_anchor < max_neighbors_per_anchor and len(output) < max_candidates:
                current, distance = queue.popleft()
                if distance >= max_depth:
                    continue
                for edge in self._outgoing.get(current, ()):
                    if edge.relationship not in allowed or edge.target in seen_nodes:
                        continue
                    seen_nodes.add(edge.target)
                    target = self.nodes[edge.target]
                    if target.chunk_id not in seen_chunks:
                        output.append((target, edge, distance + 1, self.nodes[start].qualified_name))
                        seen_chunks.add(target.chunk_id)
                        per_anchor += 1
                    queue.append((edge.target, distance + 1))
                    if per_anchor >= max_neighbors_per_anchor or len(output) >= max_candidates:
                        break
        return output

    def estimated_bytes(self) -> int:
        return sum(160 + len(n.qualified_name) + len(n.file_path) for n in self.nodes.values()) + len(self.edges) * 96

    def to_serializable(self) -> dict:
        return {
            "schema_version": GRAPH_SCHEMA_VERSION,
            "repository_key": self.repository_key,
            "revision": self.revision,
            "nodes": [
                {"id": n.id, "qualified_name": n.qualified_name, "entity_type": n.entity_type,
                 "file_path": n.file_path, "start_line": n.start_line, "end_line": n.end_line,
                 "chunk_id": n.chunk_id}
                for n in self.nodes.values()
            ],
            "edges": [
                {"source": e.source, "target": e.target, "relationship": e.relationship}
                for e in self.edges
            ],
        }

    @classmethod
    def from_serializable(cls, payload: dict, *, repository_key: str, revision: str | None) -> "CodeGraph":
        if payload.get("schema_version") != GRAPH_SCHEMA_VERSION:
            raise ValueError("Unsupported code graph schema")
        expected_revision = (revision or "").lower()
        if payload.get("repository_key") != repository_key or payload.get("revision") != expected_revision:
            raise ValueError("Code graph snapshot identity mismatch")
        nodes = {
            str(item["id"]): GraphNode(
                id=str(item["id"]), qualified_name=str(item["qualified_name"]),
                entity_type=str(item["entity_type"]), file_path=str(item["file_path"]),
                start_line=int(item["start_line"]), end_line=int(item["end_line"]),
                chunk_id=str(item["chunk_id"]),
            )
            for item in payload.get("nodes", ())
        }
        edges = tuple(GraphEdge(str(item["source"]), str(item["target"]), str(item["relationship"]))
                      for item in payload.get("edges", ()))
        if any(edge.source not in nodes or edge.target not in nodes for edge in edges):
            raise ValueError("Code graph contains a dangling edge")
        return cls(repository_key, expected_revision, nodes, edges,
                   {node.chunk_id: node.id for node in nodes.values()})


def _entity_type(chunk: dict) -> str | None:
    kind = str(chunk.get("symbol_type") or "")
    if kind in {"file_overview", "file", "module"}:
        return "file"
    if kind in {"class", "method", "function"}:
        return kind
    if kind in _FUNCTION_TYPES:
        return "method" if "." in str(chunk.get("symbol_name") or "") else "function"
    if kind in _CLASS_TYPES:
        return "class"
    return None


def _ast_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _ast_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _unique_target(name: str, by_name: dict[str, list[str]], nodes: dict[str, GraphNode]) -> str | None:
    if not name:
        return None
    candidates = by_name.get(name, ()) or by_name.get(name.rsplit(".", 1)[-1], ())
    candidates = tuple(dict.fromkeys(candidates))
    return candidates[0] if len(candidates) == 1 else None


def merge_graph_candidates(ranked_results: list[dict], graph_results: list[dict], top_k: int) -> list[dict]:
    """Merge structural candidates without changing hybrid retrieval scores."""
    merged = {str(item["id"]): dict(item) for item in ranked_results if item.get("id")}
    for candidate in graph_results:
        chunk_id = str(candidate.get("id") or "")
        if not chunk_id:
            continue
        existing = merged.get(chunk_id)
        if existing is None:
            existing = dict(candidate)
            existing.setdefault("rrf_score", 0.0)
            existing["retrieval_sources"] = ["graph"]
            merged[chunk_id] = existing
        else:
            sources = list(existing.get("retrieval_sources") or [])
            if "graph" not in sources:
                sources.append("graph")
            existing["retrieval_sources"] = sources
            for key in ("graph_relationship", "graph_distance", "anchor_symbol"):
                existing.setdefault(key, candidate.get(key))
    return sorted(
        merged.values(),
        key=lambda item: (
            float(item.get("rrf_score", 0.0)),
            float(item.get("path_score", 0.0)),
            float(item.get("semantic_score", 0.0)),
        ),
        reverse=True,
    )[:top_k]


def select_rerank_pool(candidates: list[dict], base_limit: int, graph_limit: int = 24) -> list[dict]:
    """Keep the ordinary top-ranked pool and ensure bounded graph additions are scored too."""
    base = []
    selected_ids = set()
    graph_only = []
    for item in candidates:
        chunk_id = str(item.get("id") or "")
        if not chunk_id:
            continue
        if "graph" in (item.get("retrieval_sources") or []):
            graph_only.append(item)
            continue
        if len(base) < max(0, int(base_limit)):
            base.append(item)
            selected_ids.add(chunk_id)
    result = list(base)
    for item in graph_only:
        chunk_id = str(item.get("id") or "")
        if chunk_id not in selected_ids:
            result.append(item)
            selected_ids.add(chunk_id)
        if len(result) >= len(base) + max(0, int(graph_limit)):
            break
    return result
