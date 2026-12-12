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
        class_bases: dict[str, list[str]] = {}
        for chunk in chunks:
            if chunk.get("language") != "python":
                continue
            kind = str(chunk.get("symbol_type") or "")
            base_kind = kind[:-9] if kind.endswith("_overview") else kind
            if base_kind not in _CLASS_TYPES or not chunk.get("symbol_name"):
                continue
            bases = _extract_python_bases(
                str(chunk.get("content") or ""),
                str(chunk.get("signature") or ""),
            )
            if bases:
                qualified_cls = str(chunk["symbol_name"])
                class_bases.setdefault(qualified_cls, bases)
                short_cls = qualified_cls.rsplit(".", 1)[-1]
                class_bases.setdefault(short_cls, bases)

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
                    target_id = _resolve_call_target(
                        item, node, parent, by_name, nodes, class_bases
                    )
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
        self._incoming: dict[str, list[GraphEdge]] = defaultdict(list)
        for edge in edges:
            self._outgoing[edge.source].append(edge)
            self._incoming[edge.target].append(edge)
        for edge_list in self._incoming.values():
            edge_list.sort(key=lambda e: (e.relationship, e.source))

    def expand(self, anchor_chunk_ids: Iterable[str], *, max_depth: int = 1,
               max_neighbors_per_anchor: int = 8, max_candidates: int = 24,
               relationships: set[str] | None = None,
               direction: str = "outgoing",
               follow_up_relationships: set[str] | None = None) -> list[tuple[GraphNode, GraphEdge, int, str]]:
        if direction not in {"outgoing", "incoming", "both"}:
            raise ValueError(f"Unsupported graph traversal direction: {direction!r}")
        if max_depth <= 0 or max_neighbors_per_anchor <= 0 or max_candidates <= 0:
            return []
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
                step_allowed = (
                    allowed
                    if distance == 0 or follow_up_relationships is None
                    else (allowed & follow_up_relationships)
                )
                if not step_allowed:
                    continue
                candidate_edges: list[tuple[GraphEdge, str]] = []
                if direction in {"outgoing", "both"}:
                    for edge in self._outgoing.get(current, ()):
                        candidate_edges.append((edge, edge.target))
                if direction in {"incoming", "both"}:
                    for edge in self._incoming.get(current, ()):
                        candidate_edges.append((edge, edge.source))
                for edge, neighbor_id in candidate_edges:
                    if edge.relationship not in step_allowed or neighbor_id in seen_nodes:
                        continue
                    seen_nodes.add(neighbor_id)
                    target = self.nodes[neighbor_id]
                    if target.chunk_id not in seen_chunks:
                        output.append((target, edge, distance + 1, self.nodes[start].qualified_name))
                        seen_chunks.add(target.chunk_id)
                        per_anchor += 1
                    queue.append((neighbor_id, distance + 1))
                    if per_anchor >= max_neighbors_per_anchor or len(output) >= max_candidates:
                        break
        return output

    def reconstruct_paths(
        self,
        chunk_ids: Iterable[str],
        *,
        start_chunk_ids: Iterable[str] | None = None,
        relationships: set[str] | None = None,
        max_depth: int = 4,
        max_paths: int = 6,
    ) -> dict:
        """Reconstruct directed edges and cycle-free execution paths among selected chunks."""
        selected_nodes: set[str] = {
            self.by_chunk[str(cid)]
            for cid in chunk_ids
            if str(cid) in self.by_chunk
        }
        if not selected_nodes or max_depth <= 0 or max_paths <= 0:
            return {"edges": [], "paths": []}

        allowed = relationships if relationships is not None else {"CALLS"}

        def _node_sort_key(node_id: str) -> tuple[str, int, str, str]:
            node = self.nodes[node_id]
            return (node.file_path, node.start_line, node.qualified_name, node_id)

        directed_edges = sorted(
            (
                edge
                for edge in self.edges
                if edge.relationship in allowed
                and edge.source in selected_nodes
                and edge.target in selected_nodes
            ),
            key=lambda e: (
                e.relationship,
                _node_sort_key(e.source),
                _node_sort_key(e.target),
            ),
        )
        if not directed_edges:
            return {"edges": [], "paths": []}

        adj: dict[str, list[tuple[GraphEdge, str]]] = defaultdict(list)
        in_degree: dict[str, int] = defaultdict(int)
        for edge in directed_edges:
            adj[edge.source].append((edge, edge.target))
            in_degree[edge.target] += 1

        start_rank: dict[str, int] = {}
        if start_chunk_ids is not None:
            for idx, cid in enumerate(start_chunk_ids):
                nid = self.by_chunk.get(str(cid))
                if nid and nid not in start_rank:
                    start_rank[nid] = idx

        zero_in_roots = [
            nid
            for nid in adj
            if in_degree.get(nid, 0) == 0
        ]
        if zero_in_roots:
            roots = sorted(
                zero_in_roots,
                key=lambda nid: (start_rank.get(nid, 10**9), _node_sort_key(nid)),
            )
        else:
            # All nodes in the induced subgraph are part of a cycle: start deterministically
            # from provided start anchors if present, otherwise from all nodes with outgoing edges.
            anchored_roots = [nid for nid in adj if nid in start_rank]
            roots = sorted(
                anchored_roots if anchored_roots else adj.keys(),
                key=lambda nid: (start_rank.get(nid, 10**9), _node_sort_key(nid)),
            )

        raw_paths: list[list[str]] = []
        search_cap = max_paths * 4

        def _dfs(current: str, path: list[str], seen: set[str]) -> None:
            if len(raw_paths) >= search_cap:
                return
            next_nodes = [
                target_id
                for _edge, target_id in adj.get(current, ())
                if target_id not in seen
            ]
            if not next_nodes or len(path) - 1 >= max_depth:
                if len(path) >= 2:
                    raw_paths.append(list(path))
                return
            for target_id in next_nodes:
                seen.add(target_id)
                path.append(target_id)
                _dfs(target_id, path, seen)
                path.pop()
                seen.remove(target_id)
                if len(raw_paths) >= search_cap:
                    return

        for root in roots:
            if len(raw_paths) >= search_cap:
                break
            _dfs(root, [root], {root})

        # Remove strict contiguous subpaths already covered by a longer path.
        unique_paths: list[list[str]] = []
        seen_tuples: set[tuple[str, ...]] = set()
        for path in raw_paths:
            key = tuple(path)
            if key not in seen_tuples:
                seen_tuples.add(key)
                unique_paths.append(path)

        def _is_contiguous_subpath(short: list[str], long: list[str]) -> bool:
            if len(short) >= len(long):
                return False
            span = len(short)
            return any(long[i : i + span] == short for i in range(len(long) - span + 1))

        maximal_paths = [
            path
            for idx, path in enumerate(unique_paths)
            if not any(
                other_idx != idx and _is_contiguous_subpath(path, other)
                for other_idx, other in enumerate(unique_paths)
            )
        ][:max_paths]

        return {
            "edges": [
                {
                    "source_chunk_id": self.nodes[edge.source].chunk_id,
                    "source_symbol": self.nodes[edge.source].qualified_name,
                    "relationship": edge.relationship,
                    "target_chunk_id": self.nodes[edge.target].chunk_id,
                    "target_symbol": self.nodes[edge.target].qualified_name,
                }
                for edge in directed_edges
            ],
            "paths": [
                [
                    {
                        "chunk_id": self.nodes[nid].chunk_id,
                        "symbol": self.nodes[nid].qualified_name,
                        "node_id": nid,
                    }
                    for nid in path
                ]
                for path in maximal_paths
            ],
        }

    def format_execution_context(
        self,
        sources: list[dict],
        *,
        start_chunk_ids: Iterable[str] | None = None,
        relationships: set[str] | None = None,
        max_depth: int = 4,
        max_paths: int = 6,
    ) -> tuple[str, dict]:
        """Format verified directed relationships and paths with [Source N] references."""
        source_index_by_chunk: dict[str, int] = {}
        chunk_ids: list[str] = []
        for idx, source in enumerate(sources, start=1):
            cid = str(source.get("id") or "")
            if cid and cid in self.by_chunk:
                source_index_by_chunk.setdefault(cid, idx)
                chunk_ids.append(cid)

        if not chunk_ids:
            return "", {"edges": [], "paths": []}

        reconstructed = self.reconstruct_paths(
            chunk_ids,
            start_chunk_ids=start_chunk_ids,
            relationships=relationships,
            max_depth=max_depth,
            max_paths=max_paths,
        )
        edges = reconstructed["edges"]
        paths = reconstructed["paths"]
        if not edges:
            return "", reconstructed

        def _label(symbol: str, cid: str) -> str:
            num = source_index_by_chunk.get(cid)
            return f"{symbol} [Source {num}]" if num is not None else symbol

        lines = [
            "[Structural Execution Context]",
            "Execution relationships (verified static graph edges among retrieved sources):",
        ]
        for edge in edges:
            src_label = _label(edge["source_symbol"], edge["source_chunk_id"])
            tgt_label = _label(edge["target_symbol"], edge["target_chunk_id"])
            lines.append(f"- {src_label} --{edge['relationship']}--> {tgt_label}")

        if any(len(path) >= 3 for path in paths):
            lines.append("")
            lines.append("Derived execution paths (directed, cycle-free):")
            for idx, path in enumerate(paths, start=1):
                rendered = " → ".join(
                    _label(step["symbol"], step["chunk_id"]) for step in path
                )
                prefix = f"Path {idx}: " if len(paths) > 1 else ""
                lines.append(f"- {prefix}{rendered}")

        return "\n".join(lines), reconstructed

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


def _extract_python_bases(content: str, signature: str) -> list[str]:
    """Extract base class names from a Python class definition or overview signature."""
    for candidate in (content, f"{signature.rstrip()}\n    pass" if signature.strip().startswith("class ") else ""):
        if not candidate:
            continue
        try:
            tree = ast.parse(textwrap.dedent(candidate))
        except (SyntaxError, ValueError):
            continue
        for item in ast.walk(tree):
            if isinstance(item, ast.ClassDef):
                bases = [_ast_name(base) for base in item.bases]
                return [base for base in bases if base]
    return []


def _unique_scoped_target(
    scoped_name: str,
    caller_file: str,
    by_name: dict[str, list[str]],
    nodes: dict[str, GraphNode],
) -> tuple[str | None, bool]:
    """Resolve a class-qualified method name conservatively.

    Returns (target_id, was_ambiguous).
    """
    candidates = tuple(dict.fromkeys(by_name.get(scoped_name, ())))
    if not candidates:
        return None, False
    if len(candidates) == 1:
        return candidates[0], False
    same_file = [cid for cid in candidates if nodes[cid].file_path == caller_file]
    if len(same_file) == 1:
        return same_file[0], False
    return None, True


def _resolve_class_member(
    owner_class: str,
    member: str,
    caller_file: str,
    by_name: dict[str, list[str]],
    nodes: dict[str, GraphNode],
    class_bases: dict[str, list[str]],
    *,
    include_owner: bool = True,
) -> str | None:
    """Resolve a direct method on owner_class or its unambiguous base classes."""
    queue: deque[str] = deque()
    seen: set[str] = set()
    if include_owner:
        queue.append(owner_class)
    else:
        for base in class_bases.get(owner_class) or class_bases.get(owner_class.rsplit(".", 1)[-1], ()):
            queue.append(base)
    while queue:
        cls_name = queue.popleft()
        if cls_name in seen:
            continue
        seen.add(cls_name)
        target_id, ambiguous = _unique_scoped_target(
            f"{cls_name}.{member}", caller_file, by_name, nodes
        )
        if ambiguous:
            return None
        if target_id:
            return target_id
        for base in class_bases.get(cls_name) or class_bases.get(cls_name.rsplit(".", 1)[-1], ()):
            if base not in seen:
                queue.append(base)
    return None


def _resolve_call_target(
    call: ast.Call,
    caller: GraphNode,
    parent: str,
    by_name: dict[str, list[str]],
    nodes: dict[str, GraphNode],
    class_bases: dict[str, list[str]],
) -> str | None:
    """Resolve static Python call targets conservatively, handling self/cls/super."""
    owner_class = parent or (
        caller.qualified_name.rsplit(".", 1)[0] if "." in caller.qualified_name else ""
    )
    if (
        owner_class
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Call)
        and isinstance(call.func.value.func, ast.Name)
        and call.func.value.func.id == "super"
    ):
        return _resolve_class_member(
            owner_class,
            call.func.attr,
            caller.file_path,
            by_name,
            nodes,
            class_bases,
            include_owner=False,
        )

    name = _ast_name(call.func)
    if not name:
        return None
    if owner_class and (name.startswith("self.") or name.startswith("cls.")):
        member = name.split(".", 1)[1]
        if not member or "." in member:
            return None
        return _resolve_class_member(
            owner_class,
            member,
            caller.file_path,
            by_name,
            nodes,
            class_bases,
            include_owner=True,
        )
    return _unique_target(name, by_name, nodes)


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
            for key in (
                "graph_relationship",
                "relationship",
                "source_symbol",
                "target_symbol",
                "graph_distance",
                "anchor_symbol",
                "path_id",
                "path_position",
            ):
                if key in candidate and candidate.get(key) is not None:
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
        sources = item.get("retrieval_sources") or []
        if sources == ["graph"]:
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
