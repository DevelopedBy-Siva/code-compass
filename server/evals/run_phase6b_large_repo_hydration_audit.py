"""Phase 6B read-only large-repository Qdrant hydration and ccidx-v1 serialization/parity audit.

Reads existing completed snapshots from Qdrant Cloud (read_only=True):
- Production collection: github:langbot-app/langbot@master (53,621 chunks)
- Pinned eval collection (read-only): documenso (13,878), fastapi (19,375), django (42,535)

Measures:
- Real Qdrant Cloud WAN scroll + CPU build time + tracemalloc peak RAM
- Real ccidx-v1 serialize/deserialize latency, compressed/uncompressed sizes, peak RAM
- Exact BM25 and _RepoPathIndex parity before vs after ccidx-v1 round-trip
Zero writes to Qdrant or production S3; zero Bedrock/SageMaker calls.
"""

from __future__ import annotations

import gc
import json
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

EVALS_DIR = Path(__file__).resolve().parent
SERVER_ROOT = EVALS_DIR.parent
RESULTS_DIR = EVALS_DIR / "results"
if str(EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR))
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from run_aws_baseline_benchmark import DEFAULT_QDRANT_URL, _load_secrets  # noqa: E402
from src.artifact_store import S3IndexArtifactStore  # noqa: E402
from src.hybrid_search import FastBM25Index, tokenize  # noqa: E402
from src.rag_system import CodebaseRAGSystem  # noqa: E402
from src.vector_store import QdrantVectorStore  # noqa: E402


TARGETS = [
    {
        "label": "documenso",
        "collection": "code_compass_v1_baseline",
        "repository_key": "github:documenso/documenso@17e302a100de3316c796c695c25382371cd573c2",
        "cache_generation": "e24e7567-66dd-425e-8d76-8e68adf99aa5",
        "queries": [
            "webhook signature verification",
            "prisma document recipient status",
            "trpc router signing certificate",
            "openapi exposure endpoint",
            "email template notification",
        ],
    },
    {
        "label": "fastapi",
        "collection": "code_compass_v1_baseline",
        "repository_key": "github:fastapi/fastapi@0124309edd2a59c8413716739e267c4f4e6e2d14",
        "cache_generation": "bf057778-d21e-46e8-839f-e9dfb99a8e2b",
        "queries": [
            "Depends dependency injection cache",
            "APIRouter include_router prefix",
            "HTTPBearer security credentials",
            "RequestValidationError exception handler",
            "OpenAPI schema custom_openapi",
        ],
    },
    {
        "label": "django",
        "collection": "code_compass_v1_baseline",
        "repository_key": "github:django/django@81cf005f834a2c3fecadd11797749894838f2570",
        "cache_generation": "a5767543-b01b-4075-a666-dc22cf737272",
        "queries": [
            "QuerySet filter annotate prefetch_related",
            "ASGIHandler application scope receive",
            "BaseDatabaseWrapper atomic transaction",
            "MiddlewareMixin process_request response",
            "URLResolver reverse pattern match",
        ],
    },
    {
        "label": "langbot_prod",
        "collection": "code_compass_qwen3_embedding_0_6b_last_token_cache_v2",
        "repository_key": "github:langbot-app/langbot@master",
        "cache_generation": "e3584df5-aff0-4fc5-aa20-7de9ec12762d",
        "queries": [
            "KnowledgeEngine LongTermMemory retrieve",
            "plugin lifecycle message pipeline",
            "provider llm chat completion",
            "adapter platform webhook event",
            "session conversation context manager",
        ],
    },
]


def _audit_repo(target: dict[str, Any], qdrant_api_key: str) -> dict[str, Any]:
    store = QdrantVectorStore(
        embedding_dim=1024,
        url=DEFAULT_QDRANT_URL,
        api_key=qdrant_api_key,
        collection_name=target["collection"],
        read_only=True,
    )
    artifact_store = S3IndexArtifactStore(enabled=False)

    gc.collect()
    t_scroll0 = time.perf_counter()
    raw_chunks = store.get_repository_chunks(
        target["repository_key"],
        generation=target["cache_generation"],
    )
    qdrant_scroll_ms = (time.perf_counter() - t_scroll0) * 1000

    gc.collect()
    tracemalloc.start()
    t_cpu0 = time.perf_counter()
    serialized = [CodebaseRAGSystem._serialize_chunk(ch) for ch in raw_chunks]
    t_tok0 = time.perf_counter()
    corpus_tokens = [tokenize(ch["searchable_text"]) for ch in serialized]
    tok_ms = (time.perf_counter() - t_tok0) * 1000
    t_bm0 = time.perf_counter()
    bm25 = FastBM25Index(corpus_tokens)
    bm_ms = (time.perf_counter() - t_bm0) * 1000
    t_pi0 = time.perf_counter()
    path_index = CodebaseRAGSystem._build_path_index(serialized)
    pi_ms = (time.perf_counter() - t_pi0) * 1000
    cpu_build_ms = (time.perf_counter() - t_cpu0) * 1000
    _, qdrant_cpu_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    del raw_chunks
    del corpus_tokens
    gc.collect()

    bundle_bytes, ser_stats = artifact_store.serialize_bundle(
        chunks=serialized,
        bm25=bm25,
        path_index=path_index,
    )
    manifest = {
        "format_version": "ccidx-v1",
        "chunk_count": len(serialized),
        "bundle_sha256": ser_stats["bundle_sha256"],
        "bundle_compressed_bytes": ser_stats["bundle_compressed_bytes"],
        "bundle_uncompressed_bytes": ser_stats["bundle_uncompressed_bytes"],
    }

    deser_runs_ms = []
    deser_peaks_mb = []
    chunks_rt = None
    bm25_rt = None
    path_rt = None
    for run_i in range(2):
        gc.collect()
        tracemalloc.start()
        t_d0 = time.perf_counter()
        c_rt, b_rt, p_rt = artifact_store.deserialize_bundle(bundle_bytes, manifest)
        deser_ms = (time.perf_counter() - t_d0) * 1000
        _, d_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        deser_runs_ms.append(round(deser_ms, 2))
        deser_peaks_mb.append(round(d_peak / (1024 * 1024), 2))
        if run_i == 1:
            chunks_rt, bm25_rt, path_rt = c_rt, b_rt, p_rt
        else:
            del c_rt, b_rt, p_rt

    # Verify exact BM25 & path index parity
    max_score_diff = 0.0
    exact_top10_matches = 0
    for q in target["queries"]:
        q_tokens = tokenize(q)
        orig_idxs, orig_scores = bm25.top_k_indices(q_tokens, 10)
        rt_idxs, rt_scores = bm25_rt.top_k_indices(q_tokens, 10)
        orig_ids = [serialized[i]["id"] for i in orig_idxs]
        rt_ids = [chunks_rt[i]["id"] for i in rt_idxs]
        if orig_ids == rt_ids:
            exact_top10_matches += 1
        max_score_diff = max(max_score_diff, float(np.max(np.abs(orig_scores - rt_scores))))

    path_exact = (
        len(path_index.files) == len(path_rt.files)
        and path_index.chunk_file_path_lower == path_rt.chunk_file_path_lower
    )

    total_qdrant_wan_hydration_ms = qdrant_scroll_ms + cpu_build_ms
    local_deser_mean_ms = sum(deser_runs_ms) / len(deser_runs_ms)

    result = {
        "label": target["label"],
        "collection": target["collection"],
        "repository_key": target["repository_key"],
        "cache_generation": target["cache_generation"],
        "chunk_count": len(serialized),
        "vocab_size": ser_stats["vocab_size"],
        "file_groups": len(path_index.files),
        "qdrant_wan_scroll_ms": round(qdrant_scroll_ms, 2),
        "cpu_tokenize_ms": round(tok_ms, 2),
        "cpu_bm25_build_ms": round(bm_ms, 2),
        "cpu_path_index_ms": round(pi_ms, 2),
        "cpu_build_total_ms": round(cpu_build_ms, 2),
        "qdrant_wan_plus_cpu_total_ms": round(total_qdrant_wan_hydration_ms, 2),
        "qdrant_cpu_traced_peak_mb": round(qdrant_cpu_peak_bytes / (1024 * 1024), 2),
        "ccidx_v1_compressed_bytes": ser_stats["bundle_compressed_bytes"],
        "ccidx_v1_uncompressed_bytes": ser_stats["bundle_uncompressed_bytes"],
        "ccidx_v1_serialize_ms": ser_stats["serialize_ms"],
        "ccidx_v1_deserialize_runs_ms": deser_runs_ms,
        "ccidx_v1_deserialize_mean_ms": round(local_deser_mean_ms, 2),
        "ccidx_v1_deserialize_traced_peak_mb": max(deser_peaks_mb),
        "parity": {
            "queries_tested": len(target["queries"]),
            "exact_top10_matches": exact_top10_matches,
            "bm25_max_score_abs_diff": max_score_diff,
            "path_index_exact_match": path_exact,
        },
    }
    del serialized, bm25, path_index, chunks_rt, bm25_rt, path_rt, bundle_bytes
    gc.collect()
    return result


def main() -> int:
    secrets = _load_secrets("us-east-2")
    qdrant_key = secrets["qdrant_api_key"]
    started = datetime.now(timezone.utc)
    repos_out = []
    for t in TARGETS:
        print(f"Auditing {t['label']} ({t['collection']})...", file=sys.stderr, flush=True)
        res = _audit_repo(t, qdrant_key)
        print(f"  done: chunks={res['chunk_count']} qdrant_total={res['qdrant_wan_plus_cpu_total_ms']}ms ccidx_deser={res['ccidx_v1_deserialize_mean_ms']}ms", file=sys.stderr, flush=True)
        repos_out.append(res)

    payload = {
        "schema_version": 1,
        "phase": "phase6b_large_repo_hydration_audit",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 2),
        "methodology_note": (
            "Read-only Qdrant Cloud WAN scroll from developer machine + in-process CPU hydration "
            "and local ccidx-v1 serialize/deserialize (excludes AWS S3 GET network RTT; zero writes to Qdrant or S3)."
        ),
        "repositories": repos_out,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "phase6b_large_repo_hydration_audit.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
