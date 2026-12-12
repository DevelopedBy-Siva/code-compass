# Graph-enhanced retrieval

Graph retrieval is an optional structural signal layered onto the existing dense,
BM25, path, RRF, reranking, and context-selection pipeline.

## Existing integration points

- `CodeParser.chunk_file` already emits stable symbol names, symbol kinds, parent
  names, paths, and line ranges for Tree-sitter chunks.
- `RAGSystem` stages a complete generation, builds lexical indexes, and only then
  publishes the Qdrant generation. Its query path merges RRF and path candidates
  immediately before the existing cross-encoder reranker.
- `S3IndexArtifactStore` stores immutable, checksummed, revision-scoped index
  bundles. `LocalIndexRegistry` provides bounded, generation-keyed caching and
  single-flight hydration.

## Provider and data

`CodeGraphProvider` in `server/src/code_graph.py` builds stable nodes from indexed
chunks and edges for `CONTAINS`, `CALLS`, `INHERITS`, `IMPORTS`, and `REFERENCES`.
Node identities include repository key, lowercased commit SHA, path, qualified
symbol, source range, and deterministic chunk content hash. Python call, reference,
and inheritance relationships use the standard-library AST; file imports are linked
when the parsed import name maps cleanly to an indexed file. Other languages retain
the file/class/function nodes provided by the parser, but do not yet have call,
reference, or inheritance resolution.
Extraction failure yields an empty graph and leaves hybrid retrieval available.

Graph data is serialized as `code_graph.json` inside the existing compressed S3
bundle. The artifact manifest records graph schema and counts; hydration validates
repository, revision, schema, edge endpoints, and referenced chunk IDs. The graph is
attached to `LocalRepoSnapshot` and included in its byte estimate, so the existing
bounded LRU governs graph memory too. Redis and Qdrant do not store graph data.

## Request path

On a retrieval miss for a structural/deep-search intent, the six strongest RRF/path
candidates that map to graph nodes become anchors. One-hop traversal is capped at
eight neighbors per anchor and 24 total graph candidates by default. These values,
the depth (bounded to two), and relationship allowlist can be tuned with
`RAG_GRAPH_MAX_ANCHORS`, `RAG_GRAPH_MAX_NEIGHBORS_PER_ANCHOR`,
`RAG_GRAPH_MAX_CANDIDATES`, `RAG_GRAPH_MAX_DEPTH`, and `RAG_GRAPH_RELATIONSHIPS`.
Graph chunks are deduplicated by chunk ID and merged before the existing
cross-encoder reranker. Existing hybrid scores are unchanged; the
reranker decides whether graph candidates survive into source selection and the
normal token budget. The model receives source chunks and existing citation checks
continue to validate repository claims against those chunks.

The Redis retrieval identity includes the graph schema and expansion version via
the retrieval configuration signature. A commit change selects a distinct local
snapshot and S3 artifact. No graph cache is stored in Redis.

## Package evaluation and limits

The project does not currently depend on the PyPI package named `codegraph`. The
package does expose a programmatic `CodeGraph` class with graph, line-range, and
entity-metadata methods, in addition to its visualization-oriented CLI. A thin
adapter is feasible for Python repositories. It was not selected for this first
integration because it scans source paths independently of the indexed snapshot,
is Python-only, and its entity/edge shape needs adaptation to chunk IDs and
revision-scoped identities. Code Compass instead uses a narrow provider over its
existing chunk schema, which also gives consistent file/class/function nodes for
the languages handled by Tree-sitter. Its first relation resolver is deliberately
conservative: ambiguous short-name calls are omitted, and complete dynamic dispatch,
async-flow semantics, and non-Python call resolution are not claimed.

This is an implementation foundation, not a measured quality win. The existing
answer-quality and retrieval evaluation sets still need graph-focused cases and an
A/B run before enabling or tuning broader relationship coverage based on answer
quality.
