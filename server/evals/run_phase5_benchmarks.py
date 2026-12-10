"""Phase 5 performance regression, cold hydration, Redis overhead, and retrieval parity benchmarks.

NOTE: Runs against local localhost emulators (TCP RESP2 Redis, HTTP Qdrant, HTTP S3, HTTP Inference,
mock Bedrock) to measure pure software overhead and parity safely without cloud charges or production impact.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from dataclasses import replace as dc_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import boto3
import numpy as np
from botocore.config import Config as BotoConfig
from fastapi.testclient import TestClient

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.benchmark_hydration_and_artifacts import (  # noqa: E402
    _extract_real_markupsafe_chunks,
    _generate_synthetic_chunks,
    profile_existing_hydration,
)
from src.artifact_store import S3IndexArtifactStore  # noqa: E402
from src.config import Settings  # noqa: E402
from src.hybrid_search import FastBM25Index, HybridSearchEngine, tokenize  # noqa: E402
from src.local_index_cache import LocalIndexRegistry  # noqa: E402
from src.rag_system import CodebaseRAGSystem  # noqa: E402
from src.redis_cache import RedisCache  # noqa: E402
from src.vector_store import QdrantVectorStore  # noqa: E402
from tests.local_distributed_emulators import (  # noqa: E402
    LocalInferenceServer,
    LocalQdrantServer,
    LocalRedisServer,
    LocalS3Server,
    _deterministic_embed,
)


def _pct(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(float(ordered[idx]), 3)


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(values),
        "p50_ms": _pct(values, 50),
        "p95_ms": _pct(values, 95),
        "p99_ms": _pct(values, 99),
        "mean_ms": round(float(statistics.mean(values)), 3),
        "max_ms": round(float(max(values)), 3),
    }


def _benchmark_redis(redis_url: str) -> dict:
    rc = RedisCache(
        redis_url=redis_url,
        key_prefix="cc:bench5",
        session_ttl_seconds=3600,
        session_max_lifetime_seconds=86400,
        conversation_max_turns=10,
        conversation_max_chars=24000,
    )
    try:
        sid = "s" * 64
        rc.mutate_session(
            sid,
            lambda cur, now: {
                "version": 1,
                "session_hash": "h",
                "repos": {"1": {"id": 1, "repository_key": "owner/repo@main", "branch": "main", "status": "indexed"}},
                "active_repo_id": 1,
                "created_at": now,
                "last_activity_at": now,
                "hard_expires_at": now + 86400,
            },
        )
        # Seed 10 realistic conversation turns (~2KB)
        for i in range(10):
            rc.append_conversation_turn(
                sid,
                1,
                request_id=f"seed-{i}",
                user_text=f"How does authentication middleware validate token batch {i}?" * 2,
                assistant_text=(f"Token validation occurs in `src/auth.py` lines 10-42 via HMAC digest verification ({i}). " * 4),
                repository_key="owner/repo@main",
                branch="main",
                source_revision="deadbeef" * 5,
                cache_generation="gen-seed-1",
            )

        sess_get_ms: List[float] = []
        for _ in range(500):
            t0 = time.perf_counter()
            s = rc.get_session(sid, touch=True)
            sess_get_ms.append((time.perf_counter() - t0) * 1000.0)
            assert s is not None

        conv_get_ms: List[float] = []
        for _ in range(500):
            t0 = time.perf_counter()
            c = rc.get_conversation(sid, 1, touch=False)
            conv_get_ms.append((time.perf_counter() - t0) * 1000.0)
            assert c is not None

        rl_ms: List[float] = []
        for i in range(500):
            t0 = time.perf_counter()
            _, ok = rc.check_rate_limit("query", f"client-{i % 10}", 10000)
            rl_ms.append((time.perf_counter() - t0) * 1000.0)
            assert ok

        cas_ms: List[float] = []
        for i in range(200):
            t0 = time.perf_counter()
            rc.append_conversation_turn(
                sid,
                1,
                request_id=f"bench-{i}",
                user_text=f"Benchmark question turn {i}",
                assistant_text=f"Benchmark response turn {i} grounded in `src/auth.py`.",
                repository_key="owner/repo@main",
                branch="main",
                source_revision="deadbeef" * 5,
                cache_generation="gen-seed-1",
            )
            cas_ms.append((time.perf_counter() - t0) * 1000.0)

        # Estimate exact per-session payload sizes
        sess_raw = rc._client.get(rc._session_key(sid))  # type: ignore[union-attr]
        conv_raw = rc._client.get(rc._conversation_key(sid, 1))  # type: ignore[union-attr]
        sess_bytes = len(sess_raw or b"")
        conv_10turn_bytes = len(conv_raw or b"")

        return {
            "measurement_scope": "Localhost TCP RESP2 Redis emulator (measures client + serialization + CAS latency; exclude AWS VPC ~0.3-0.8ms RTT)",
            "get_session_ms": _stats(sess_get_ms),
            "get_conversation_ms": _stats(conv_get_ms),
            "check_rate_limit_ms": _stats(rl_ms),
            "append_conversation_turn_cas_ms": _stats(cas_ms),
            "measured_entry_sizes_bytes": {
                "session_metadata_bytes": sess_bytes,
                "conversation_10turns_bytes": conv_10turn_bytes,
                "combined_per_active_session_bytes": sess_bytes + conv_10turn_bytes,
            },
        }
    finally:
        rc.close()


def _benchmark_hydration_and_bm25_parity(qdrant_url: str, s3_url: str) -> dict:
    s3_client = boto3.client(
        "s3",
        endpoint_url=s3_url,
        region_name="us-east-2",
        aws_access_key_id="test",
        aws_secret_access_key="test",
        config=BotoConfig(s3={"addressing_style": "path"}),
    )
    artifact_store = S3IndexArtifactStore(
        enabled=True,
        bucket="phase5-bench-bucket",
        prefix="index-artifacts",
        client=s3_client,
    )

    configs = [
        ("markupsafe", None),
        ("documenso_scale", (2750, 13878)),
        ("fastapi_scale", (2842, 19375)),
        ("django_scale", (2876, 42535)),
    ]

    cold_results: Dict[str, Any] = {}
    bm25_parity_results: Dict[str, Any] = {}

    for name, dims in configs:
        repo_key = f"github:bench/{name}@main"
        gen = f"gen-{name}-1"
        rev = "a" * 40
        chunks = (
            _extract_real_markupsafe_chunks()
            if dims is None
            else _generate_synthetic_chunks(
                repo_name=name,
                file_count=dims[0],
                chunk_count=dims[1],
                repository_key=repo_key,
                generation=gen,
                commit_sha=rev,
            )
        )
        # Ensure required keys exist on synthetic/real chunks
        for c in chunks:
            c.setdefault("file_hash", "fh")
            c.setdefault("chunk_hash", c.get("id", "ch"))
            c.setdefault("metadata_json", "{}")
            c.setdefault("symbol_type", c.get("chunk_type") or "function")
            c.setdefault("line_start", c.get("start_line") or 1)
            c.setdefault("line_end", c.get("end_line") or 10)
            c.setdefault("signature", "")

        # 1. Measure baseline CPU hydration
        hyd = profile_existing_hydration(chunks, profile_qdrant=False)
        _, orig_bm25, orig_path_idx = hyd.pop("_objects")

        # 2. Measure HTTP Qdrant scroll + hydration for <=15000 chunks, or extrapolate scroll count for large?
        # Wait: LocalQdrantServer handles 42535 points in ~1.2s cleanly — let's measure REAL HTTP QdrantVectorStore round-trip!
        col_name = f"bench_{name}"
        vs = QdrantVectorStore(embedding_dim=8, url=qdrant_url, collection_name=col_name, upsert_batch_size=500)
        vecs = np.full((len(chunks), 8), 0.35, dtype="float32")
        meta = [
            {
                "id": c["id"],
                "file_path": c["file_path"],
                "line_start": c["line_start"],
                "line_end": c["line_end"],
                "symbol_type": c["symbol_type"],
                "symbol_name": c["symbol_name"],
                "signature": c["signature"],
                "language": c["language"],
                "content": c["content"],
                "searchable_text": c["searchable_text"],
                "file_hash": c["file_hash"],
                "chunk_hash": c["chunk_hash"],
                "metadata_json": c["metadata_json"],
                "repository_key": repo_key,
                "cache_generation": gen,
                "active": True,
                "source_revision": rev,
            }
            for c in chunks
        ]
        vs.add_embeddings(vecs, meta)
        vs.activate_repository_generation(repo_key, gen, expected_count=len(chunks))

        tracemalloc.start()
        t_q0 = time.perf_counter()
        q_chunks = vs.get_repository_chunks(repo_key, generation=gen, ready_only=True)
        assert len(q_chunks) == len(chunks), (len(q_chunks), len(chunks))
        t_q1 = time.perf_counter()
        from src.rag_system import CodebaseRAGSystem
        _ = CodebaseRAGSystem._build_path_index(q_chunks)
        t_q2 = time.perf_counter()
        q_tokens = [tokenize(c["searchable_text"]) for c in q_chunks]
        t_q3 = time.perf_counter()
        _ = FastBM25Index(q_tokens)
        t_q4 = time.perf_counter()
        _, q_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        qdrant_e2e_ms = (t_q4 - t_q0) * 1000.0

        # 3. Publish artifact via HTTP S3 & measure serialization + upload
        t_pub0 = time.perf_counter()
        pub_res = artifact_store.publish_artifact(
            repository_key=repo_key,
            branch="main",
            source_revision=rev,
            cache_generation=gen,
            index_config_signature="bench-cfg",
            chunking_config_version="v1",
            embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
            embedding_model_revision="rev1",
            file_count=len({c["file_path"] for c in chunks}),
            chunks=chunks,
            bm25=orig_bm25,
            path_index=orig_path_idx,
        )
        publish_total_ms = (time.perf_counter() - t_pub0) * 1000.0
        assert pub_res.get("published") is True, pub_res

        # 4. Measure cold HTTP S3 load_artifact (manifest + zip download + checksum + decompress + .npy + JSON)
        tracemalloc.start()
        t_s30 = time.perf_counter()
        loaded = artifact_store.load_artifact(
            repository_key=repo_key,
            source_revision=rev,
            cache_generation=gen,
            index_config_signature="bench-cfg",
        )
        s3_e2e_ms = (time.perf_counter() - t_s30) * 1000.0
        _, s3_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert loaded is not None

        cold_results[name] = {
            "chunks": len(chunks),
            "qdrant_http_cold_hydration": {
                "total_ms": round(qdrant_e2e_ms, 2),
                "qdrant_scroll_ms": round((t_q1 - t_q0) * 1000.0, 2),
                "path_index_ms": round((t_q2 - t_q1) * 1000.0, 2),
                "tokenize_ms": round((t_q3 - t_q2) * 1000.0, 2),
                "bm25_build_ms": round((t_q4 - t_q3) * 1000.0, 2),
                "peak_traced_mb": round(q_peak / (1024 * 1024), 2),
            },
            "s3_http_cold_artifact_load": {
                "total_ms": round(s3_e2e_ms, 2),
                "compressed_mb": round(pub_res["bundle_compressed_bytes"] / (1024 * 1024), 4),
                "uncompressed_mb": round(pub_res["bundle_uncompressed_bytes"] / (1024 * 1024), 4),
                "compression_ratio": round(
                    pub_res["bundle_uncompressed_bytes"] / max(1, pub_res["bundle_compressed_bytes"]),
                    2,
                ),
                "publish_total_ms": round(publish_total_ms, 2),
                "serialize_ms": pub_res.get("serialize_ms"),
                "upload_ms": pub_res.get("upload_ms"),
                "peak_traced_mb": round(s3_peak / (1024 * 1024), 2),
            },
            "cold_load_speedup_x": round(qdrant_e2e_ms / max(0.01, s3_e2e_ms), 2),
            "peak_memory_reduction_x": round(q_peak / max(1, s3_peak), 2),
        }

        # 5. BM25 CSR latency & exact numerical parity over 40 queries
        csr_bm25: FastBM25Index = loaded["bm25"]
        sample_queries = [
            f"validate_session_token_{i % 31} execute_pipeline_step_{i % 73} handle_operation"
            if dims is not None
            else f"escape markup html string {chunks[i % len(chunks)]['symbol_name']}"
            for i in range(40)
        ]
        # Warm up lazy dict once outside timed loop or measure both cold+warm: measure after warm-up (= warm query critical path)
        orig_bm25.get_scores(["escape"])
        csr_bm25.get_scores(["escape"])

        orig_lat: List[float] = []
        csr_lat: List[float] = []
        max_abs_diff = 0.0
        exact_top10_matches = 0
        for q_text in sample_queries:
            q_toks = tokenize(q_text)
            t0 = time.perf_counter()
            s_orig = orig_bm25.get_scores(q_toks)
            orig_lat.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            s_csr = csr_bm25.get_scores(q_toks)
            csr_lat.append((time.perf_counter() - t1) * 1000.0)

            diff = float(np.max(np.abs(s_orig - s_csr))) if s_orig.size else 0.0
            max_abs_diff = max(max_abs_diff, diff)
            top_orig = np.argsort(-s_orig)[:10].tolist()
            top_csr = np.argsort(-s_csr)[:10].tolist()
            if top_orig == top_csr:
                exact_top10_matches += 1

        bm25_parity_results[name] = {
            "queries": len(sample_queries),
            "original_bm25_ms": _stats(orig_lat),
            "csr_bm25_ms": _stats(csr_lat),
            "max_score_abs_diff": float(f"{max_abs_diff:.3e}"),
            "top10_exact_match_rate": round(exact_top10_matches / len(sample_queries), 4),
        }
        vs.close()

    return {"cold_hydration": cold_results, "bm25_parity": bm25_parity_results}


class _FastMockBedrock:
    def converse(self, **kwargs: Any) -> dict:
        return {
            "output": {"message": {"content": [{"text": "verify_token"}]}},
            "usage": {"inputTokens": 20, "outputTokens": 5, "totalTokens": 25},
        }

    def converse_stream(self, **kwargs: Any) -> dict:
        def _events():
            yield {"contentBlockDelta": {"delta": {"text": "Answer referencing `src/auth.py`."}}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": 30, "outputTokens": 10, "totalTokens": 40}}}

        return {"stream": _events()}


def _run_git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Bench",
        "GIT_AUTHOR_EMAIL": "bench@example.com",
        "GIT_COMMITTER_NAME": "Bench",
        "GIT_COMMITTER_EMAIL": "bench@example.com",
    }
    p = subprocess.run(["git", *args], cwd=str(cwd), env=env, capture_output=True, text=True, check=True)
    return p.stdout.strip()


def _benchmark_end_to_end_latency_and_quality_parity(
    redis: LocalRedisServer,
    qdrant: LocalQdrantServer,
    s3: LocalS3Server,
    inference: LocalInferenceServer,
) -> dict:
    """Measure Phase 4-like (S3 off, single-node) vs Phase 5 (S3 on, Redis session/CAS, LocalIndexRegistry)."""
    tmp = Path(tempfile.mkdtemp(prefix="cc_p5_e2e_"))
    try:
        # Build a realistic 120-file Python repo -> ~360 chunks -> 120 targeted queries!
        work = tmp / "work"
        bare = tmp / "phase5org" / "bench-app.git"
        work.mkdir(parents=True)
        bare.parent.mkdir(parents=True)
        _run_git(work, "init", "-b", "main")

        ground_truth: List[Tuple[str, str]] = []
        for idx in range(120):
            mod_name = f"mod_{idx:03d}"
            rel = f"src/services/{mod_name}.py"
            fn_name = f"process_workflow_{mod_name}"
            fp = work / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(
                f"def {fn_name}(payload: dict, secret_key_{idx}: str) -> dict:\n"
                f"    \"\"\"Execute domain workflow {mod_name} step {idx}.\"\"\"\n"
                f"    token = payload.get('token_{idx}', '')\n"
                f"    return {{'module': '{mod_name}', 'valid': bool(token and secret_key_{idx})}}\n\n"
                f"class Handler{idx:03d}:\n"
                f"    def run(self, item_id: int) -> int:\n"
                f"        return item_id + {idx}\n",
                encoding="utf-8",
            )
            ground_truth.append((f"How does {fn_name} validate secret_key_{idx}?", rel))

        _run_git(work, "add", ".")
        _run_git(work, "commit", "-m", "init 120 modules")
        _run_git(tmp, "clone", "--bare", str(work), str(bare))

        old_git_cfg = {k: os.environ.get(k) for k in ("GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0")}
        os.environ["GIT_CONFIG_COUNT"] = "1"
        os.environ["GIT_CONFIG_KEY_0"] = f"url.{tmp}/.insteadOf"
        os.environ["GIT_CONFIG_VALUE_0"] = "https://github.com/"

        real_boto_client = boto3.client

        def _patched_boto(svc: str, *a: Any, **kw: Any):
            if svc == "bedrock-runtime":
                return _FastMockBedrock()
            return real_boto_client(svc, *a, **kw)

        boto3.client = _patched_boto  # type: ignore[assignment]
        try:
            base = Settings.from_env(require_external_services=False)
            common_settings = dict(
                app_env="test",
                inference_mode="http",
                inference_service_url=inference.url,
                qdrant_url=qdrant.url,
                redis_url=redis.url,
                s3_endpoint_url=s3.url,
                s3_index_bucket="phase5-e2e-bucket",
                s3_index_prefix="index-artifacts",
                aws_region="us-east-2",
            )

            def _wait_index(rag_sys: CodebaseRAGSystem, repo_obj: Any, sid: str) -> None:
                job = rag_sys.submit_indexing_job(repo_obj.id)
                if job and job.get("job_id"):
                    jid = str(job["job_id"])
                    while True:
                        st = rag_sys.get_job_status(jid, session_key=sid)
                        if st and st.get("status") in {"completed", "failed"}:
                            assert st["status"] == "completed", st
                            break
                        time.sleep(0.05)

            # 1. Index WITH S3 disabled (baseline) vs S3 enabled (Phase 5) to measure artifact generation overhead!
            rag_off = CodebaseRAGSystem(
                settings=dc_replace(
                    base,
                    **common_settings,
                    qdrant_collection="bench_p5_off",
                    redis_key_prefix="cc:b5:off",
                    s3_index_artifacts_enabled=False,
                    repo_cache_dir=str(tmp / "cache_off"),
                )
            )
            t_idx0 = time.perf_counter()
            repo_off = rag_off.create_or_reset_repository("https://github.com/phase5org/bench-app", "s" * 64)
            _wait_index(rag_off, repo_off, "s" * 64)
            full_idx_off_ms = (time.perf_counter() - t_idx0) * 1000.0

            rag_on = CodebaseRAGSystem(
                settings=dc_replace(
                    base,
                    **common_settings,
                    qdrant_collection="bench_p5_on",
                    redis_key_prefix="cc:b5:on",
                    s3_index_artifacts_enabled=True,
                    repo_cache_dir=str(tmp / "cache_on"),
                )
            )
            t_idx1 = time.perf_counter()
            repo_on = rag_on.create_or_reset_repository("https://github.com/phase5org/bench-app", "s" * 64)
            _wait_index(rag_on, repo_on, "s" * 64)
            full_idx_on_ms = (time.perf_counter() - t_idx1) * 1000.0

            # Incremental commit touching 2 files -> measure incremental indexing overhead with S3
            for i_up in (0, 1):
                fp = work / f"src/services/mod_{i_up:03d}.py"
                fp.write_text(fp.read_text(encoding="utf-8") + f"\n# incremental patch {i_up}\n", encoding="utf-8")
            _run_git(work, "add", ".")
            _run_git(work, "commit", "-m", "incremental 2 files")
            _run_git(work, "push", str(bare), "main")

            t_inc_on0 = time.perf_counter()
            repo_inc = rag_on.create_or_reset_repository("https://github.com/phase5org/bench-app", "s" * 64, reindex=False)
            _wait_index(rag_on, repo_inc, "s" * 64)
            inc_idx_on_ms = (time.perf_counter() - t_inc_on0) * 1000.0

            # 2. Simulate Cold Replica B hydrating via Qdrant (rag_cold_q) vs S3 (rag_cold_s3)
            rag_cold_s3 = CodebaseRAGSystem(
                settings=dc_replace(
                    base,
                    **common_settings,
                    qdrant_collection="bench_p5_on",
                    redis_key_prefix="cc:b5:on",
                    s3_index_artifacts_enabled=True,
                    repo_cache_dir=str(tmp / "cache_cold_s3"),
                )
            )
            t_hyd_s30 = time.perf_counter()
            repo_s3_cold = rag_cold_s3.create_or_reset_repository("https://github.com/phase5org/bench-app", "c" * 64)
            s3_cold_hydrate_ms = (time.perf_counter() - t_hyd_s30) * 1000.0

            # 3. Measure 120-query retrieval quality parity (baseline vs S3-hydrated Phase 5)
            def _eval_retrieval(rag_sys: CodebaseRAGSystem, r_obj: Any, sid: str) -> dict:
                hit1 = hit5 = hit8 = 0
                mrr_sum = 0.0
                top_paths_list: List[List[str]] = []
                uncached_ms: List[float] = []
                for q_text, expected_path in ground_truth:
                    t0 = time.perf_counter()
                    res = rag_sys.answer_question(r_obj.id, sid, q_text, top_k=8, retrieval_only=True)
                    uncached_ms.append((time.perf_counter() - t0) * 1000.0)
                    paths = [s["file_path"] for s in res.get("sources") or []][:8]
                    top_paths_list.append(paths)
                    if expected_path in paths[:1]:
                        hit1 += 1
                    if expected_path in paths[:5]:
                        hit5 += 1
                    if expected_path in paths[:8]:
                        hit8 += 1
                    for rank, p in enumerate(paths, start=1):
                        if p == expected_path:
                            mrr_sum += 1.0 / rank
                            break
                n = len(ground_truth)
                return {
                    "metrics": {
                        "query_count": n,
                        "hit_at_1": round(hit1 / n, 4),
                        "hit_at_5": round(hit5 / n, 4),
                        "hit_at_8": round(hit8 / n, 4),
                        "mrr_at_8": round(mrr_sum / n, 4),
                    },
                    "query_ms": _stats(uncached_ms),
                    "top_paths": top_paths_list,
                }

            eval_base = _eval_retrieval(rag_off, repo_off, "s" * 64)
            eval_p5 = _eval_retrieval(rag_cold_s3, repo_s3_cold, "c" * 64)

            exact_list_matches = sum(1 for a, b in zip(eval_base["top_paths"], eval_p5["top_paths"]) if a == b)

            # 4. Warm-cache vs Warm-uncached vs Warm Streaming TTFT (60 queries each)
            warm_uncached_base_ms: List[float] = []
            warm_uncached_p5_ms: List[float] = []
            warm_cached_p5_ms: List[float] = []
            ttft_base_ms: List[float] = []
            ttft_p5_ms: List[float] = []

            for i in range(60):
                q_uncached = f"Explain workflow module mod_{i:03d} detail sample A_{i}"
                t0 = time.perf_counter()
                for ev in rag_off.answer_question_stream(repo_off.id, "s" * 64, q_uncached, top_k=8):
                    if ev.get("type") == "delta":
                        ttft_base_ms.append((time.perf_counter() - t0) * 1000.0)
                        break
                # Complete non-cached timing cleanly (turn off cache effect with unique suffix per run)
                t0_u = time.perf_counter()
                rag_off.answer_question(repo_off.id, "s" * 64, f"{q_uncached}_u", top_k=8, retrieval_only=True)
                warm_uncached_base_ms.append((time.perf_counter() - t0_u) * 1000.0)

            for i in range(60):
                q_uncached = f"Explain workflow module mod_{i:03d} detail sample B_{i}"
                t0 = time.perf_counter()
                for ev in rag_cold_s3.answer_question_stream(repo_s3_cold.id, "c" * 64, q_uncached, top_k=8, request_id=f"ttft-{i}"):
                    if ev.get("type") == "delta":
                        ttft_p5_ms.append((time.perf_counter() - t0) * 1000.0)
                        break

                q_ret_only = f"{q_uncached}_u"
                t0_u = time.perf_counter()
                rag_cold_s3.answer_question(repo_s3_cold.id, "c" * 64, q_ret_only, top_k=8, retrieval_only=True)
                warm_uncached_p5_ms.append((time.perf_counter() - t0_u) * 1000.0)

                # Warm cache retrieval hit on exact repeated query (retrieval-cache-before-hydration)
                t0_c = time.perf_counter()
                _ = rag_cold_s3.answer_question(repo_s3_cold.id, "c" * 64, q_ret_only, top_k=8, retrieval_only=True)
                warm_cached_p5_ms.append((time.perf_counter() - t0_c) * 1000.0)

            base_unc_p50 = _pct(warm_uncached_base_ms, 50)
            p5_unc_p50 = _pct(warm_uncached_p5_ms, 50)
            base_ttft_p50 = _pct(ttft_base_ms, 50)
            p5_ttft_p50 = _pct(ttft_p5_ms, 50)

            rag_off.close()
            rag_on.close()
            rag_cold_s3.close()

            return {
                "measurement_scope": "Localhost TCP/HTTP emulators + fast mock Bedrock; measures Python/Redis/Qdrant/S3 software deltas accurately, not AWS WAN RTT.",
                "indexing_overhead": {
                    "full_index_s3_off_ms": round(full_idx_off_ms, 2),
                    "full_index_s3_on_ms": round(full_idx_on_ms, 2),
                    "incremental_index_s3_on_ms": round(inc_idx_on_ms, 2),
                    "cold_replica_s3_connect_ms": round(s3_cold_hydrate_ms, 2),
                    "s3_publish_stats": artifact_store_stats(s3),
                },
                "retrieval_parity_120_queries": {
                    "baseline_s3_off": eval_base["metrics"],
                    "phase5_s3_hydrated": eval_p5["metrics"],
                    "exact_top8_rank_agreement": round(exact_list_matches / len(ground_truth), 4),
                    "baseline_uncached_ms": eval_base["query_ms"],
                    "phase5_uncached_ms": eval_p5["query_ms"],
                },
                "latency_regression_60_samples": {
                    "warm_cache_hit_ms": _stats(warm_cached_p5_ms),
                    "warm_uncached_baseline_ms": _stats(warm_uncached_base_ms),
                    "warm_uncached_phase5_ms": _stats(warm_uncached_p5_ms),
                    "warm_uncached_p50_delta_ms": round(p5_unc_p50 - base_unc_p50, 3),
                    "warm_uncached_p50_delta_pct": round(((p5_unc_p50 - base_unc_p50) / max(0.01, base_unc_p50)) * 100.0, 2),
                    "streaming_ttft_baseline_ms": _stats(ttft_base_ms),
                    "streaming_ttft_phase5_ms": _stats(ttft_p5_ms),
                    "streaming_ttft_p50_delta_ms": round(p5_ttft_p50 - base_ttft_p50, 3),
                    "streaming_ttft_p50_delta_pct": round(((p5_ttft_p50 - base_ttft_p50) / max(0.01, base_ttft_p50)) * 100.0, 2),
                },
            }
        finally:
            boto3.client = real_boto_client  # type: ignore[assignment]
            for k, v in old_git_cfg.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def artifact_store_stats(s3: LocalS3Server) -> dict:
    keys = s3.list_keys("phase5-e2e-bucket")
    total_bytes = sum(len(s3.get_object_bytes("phase5-e2e-bucket", k) or b"") for k in keys)
    return {"object_count": len(keys), "total_stored_bytes": total_bytes, "s3_metrics": dict(s3.metrics)}


def main() -> None:
    redis = LocalRedisServer()
    qdrant = LocalQdrantServer()
    s3 = LocalS3Server()
    inference = LocalInferenceServer(dim=64)
    try:
        redis_bench = _benchmark_redis(redis.url)
        hyd_and_bm25 = _benchmark_hydration_and_bm25_parity(qdrant.url, s3.url)
        e2e = _benchmark_end_to_end_latency_and_quality_parity(redis, qdrant, s3, inference)
        output = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "environment": "Local macOS Python 3.11 + localhost TCP/HTTP emulators (non-AWS)",
            "redis": redis_bench,
            "hydration_and_bm25": hyd_and_bm25,
            "end_to_end_and_quality": e2e,
        }
        out_path = SERVER_ROOT / "evals" / "results" / "phase5_performance_and_parity.json"
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
        print(json.dumps({
            "redis_session_get_p95_ms": redis_bench["get_session_ms"]["p95_ms"],
            "cold_speedups": {k: v["cold_load_speedup_x"] for k, v in hyd_and_bm25["cold_hydration"].items()},
            "bm25_max_diff": {k: v["max_score_abs_diff"] for k, v in hyd_and_bm25["bm25_parity"].items()},
            "warm_cache_p50_ms": e2e["latency_regression_60_samples"]["warm_cache_hit_ms"]["p50_ms"],
            "uncached_p50_delta_pct": e2e["latency_regression_60_samples"]["warm_uncached_p50_delta_pct"],
            "ttft_p50_delta_pct": e2e["latency_regression_60_samples"]["streaming_ttft_p50_delta_pct"],
            "top8_agreement": e2e["retrieval_parity_120_queries"]["exact_top8_rank_agreement"],
        }, indent=2))
    finally:
        inference.close()
        s3.close()
        qdrant.close()
        redis.close()


if __name__ == "__main__":
    main()
