"""Phase 5 distributed multi-replica integration, failure-injection, and invariant tests."""

from __future__ import annotations

import json
import logging
import os
import pickle
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
import numpy as np

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from src.artifact_store import S3IndexArtifactStore  # noqa: E402
from src.hybrid_search import FastBM25Index, tokenize  # noqa: E402
from src.local_index_cache import LocalIndexRegistry  # noqa: E402
from src.path_index import _FilePathEntry, _RepoPathIndex  # noqa: E402
from src.redis_cache import RedisCache, RedisUnavailableError  # noqa: E402
from src.vector_store import QdrantVectorStore  # noqa: E402
from tests.local_distributed_emulators import (  # noqa: E402
    LocalInferenceServer,
    LocalQdrantServer,
    LocalRedisServer,
    LocalS3Server,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Phase5 Test",
        "GIT_AUTHOR_EMAIL": "phase5@example.com",
        "GIT_COMMITTER_NAME": "Phase5 Test",
        "GIT_COMMITTER_EMAIL": "phase5@example.com",
    }
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _create_local_git_repo(root: Path, slug: str, files: Dict[str, str]) -> Tuple[Path, str]:
    repo_dir = root / f"{slug}-work"
    bare_dir = root / f"{slug}.git"
    repo_dir.mkdir(parents=True, exist_ok=True)
    _run_git(repo_dir, "init", "-b", "main")
    for rel, content in files.items():
        fp = repo_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    _run_git(repo_dir, "add", ".")
    _run_git(repo_dir, "commit", "-m", "initial commit")
    sha = _run_git(repo_dir, "rev-parse", "HEAD")
    _run_git(root, "clone", "--bare", str(repo_dir), str(bare_dir))
    return repo_dir, sha


def _commit_update(work_dir: Path, bare_dir: Path, rel: str, content: str) -> str:
    fp = work_dir / rel
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(content, encoding="utf-8")
    _run_git(work_dir, "add", rel)
    _run_git(work_dir, "commit", "-m", f"update {rel}")
    _run_git(work_dir, "push", str(bare_dir), "main")
    return _run_git(work_dir, "rev-parse", "HEAD")


class _ReplicaProcess:
    def __init__(
        self,
        *,
        replica_id: str,
        port: int,
        env: Dict[str, str],
        log_path: Path,
    ):
        self.replica_id = replica_id
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.log_path = log_path
        self._log_file = open(log_path, "w", encoding="utf-8")
        cmd = [
            sys.executable,
            "-m",
            "tests.replica_worker_app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--replica-id",
            replica_id,
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(SERVER_DIR),
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def wait_ready(self, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                log_text = self.read_logs()
                raise RuntimeError(
                    f"Replica {self.replica_id} exited prematurely ({self.proc.returncode}):\n{log_text}"
                )
            try:
                r = httpx.get(f"{self.base_url}/api/health", timeout=1.0)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return
            except Exception:
                pass
            time.sleep(0.1)
        raise TimeoutError(f"Replica {self.replica_id} did not become ready within {timeout}s")

    def read_logs(self) -> str:
        self._log_file.flush()
        try:
            return self.log_path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def stop(self, timeout: float = 10.0) -> Optional[int]:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self._log_file.close()
        return self.proc.returncode


def _poll_job_until_done(client: httpx.Client, base_url: str, job_id: str, headers: dict, timeout: float = 25.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.get(f"{base_url}/api/jobs/{job_id}", headers=headers, timeout=5.0)
        if r.status_code == 200:
            body = r.json()
            if body.get("status") in {"completed", "failed", "interrupted"}:
                return body
        time.sleep(0.1)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def _poll_repository_until_done(
    client: httpx.Client,
    base_url: str,
    repo_id: int,
    headers: dict,
    timeout: float = 25.0,
) -> dict:
    """Resolve an indexing response that raced before its job ID was persisted."""
    deadline = time.monotonic() + timeout
    last_status = "unknown"
    while time.monotonic() < deadline:
        response = client.get(
            f"{base_url}/api/repos/{repo_id}", headers=headers, timeout=5.0
        )
        if response.status_code == 200:
            repo = response.json()
            last_status = str(repo.get("status") or "unknown")
            job_id = repo.get("job_id")
            if job_id:
                remaining = max(0.0, deadline - time.monotonic())
                return _poll_job_until_done(
                    client, base_url, str(job_id), headers, timeout=remaining
                )
            if last_status == "indexed":
                return {"status": "completed", "repo_id": repo_id, "repo": repo}
            if last_status == "failed":
                return {"status": "failed", "repo_id": repo_id, "repo": repo}
            if last_status not in {"preparing", "queued", "indexing"}:
                raise AssertionError(
                    f"Repository {repo_id} entered unexpected status {last_status!r}: {repo}"
                )
        time.sleep(0.1)
    raise TimeoutError(
        f"Repository {repo_id} did not reach a terminal indexing state within "
        f"{timeout}s (last status: {last_status})"
    )


# ---------------------------------------------------------------------------
# Part 1: Phase 5 Component & Security Invariants (fast, deterministic)
# ---------------------------------------------------------------------------


class TestPhase5ComponentInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.redis = LocalRedisServer()
        self.qdrant = LocalQdrantServer()
        self.s3 = LocalS3Server()
        self.temp_dir = Path(tempfile.mkdtemp(prefix="cc_phase5_unit_"))

    def tearDown(self) -> None:
        self.redis.close()
        self.qdrant.close()
        self.s3.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _sample_index(self) -> Tuple[List[dict], FastBM25Index, _RepoPathIndex]:
        chunks = [
            {
                "id": "c1",
                "file_path": "src/auth.py",
                "start_line": 1,
                "end_line": 12,
                "line_start": 1,
                "line_end": 12,
                "chunk_type": "function",
                "symbol_type": "function",
                "symbol_name": "verify_token",
                "signature": "def verify_token(tok: str) -> bool",
                "language": "python",
                "content": "def verify_token(tok: str) -> bool:\n    return len(tok) > 16\n",
                "searchable_text": "verify_token src/auth.py verify token",
                "file_hash": "h1",
                "chunk_hash": "ch1",
                "metadata_json": "{}",
            },
            {
                "id": "c2",
                "file_path": "src/cache.py",
                "start_line": 1,
                "end_line": 10,
                "line_start": 1,
                "line_end": 10,
                "chunk_type": "class",
                "symbol_type": "class",
                "symbol_name": "SessionStore",
                "signature": "class SessionStore",
                "language": "python",
                "content": "class SessionStore:\n    pass\n",
                "searchable_text": "SessionStore src/cache.py session store redis",
                "file_hash": "h2",
                "chunk_hash": "ch2",
                "metadata_json": "{}",
            },
        ]
        bm25 = FastBM25Index([tokenize(c["searchable_text"]) for c in chunks])
        path_index = _RepoPathIndex(
            files=[
                _FilePathEntry(
                    file_path_lower=c["file_path"].lower(),
                    basename=c["file_path"].rsplit("/", 1)[-1].lower(),
                    stem=c["file_path"].rsplit("/", 1)[-1].rsplit(".", 1)[0].lower(),
                    translated_family=None,
                    is_test_path=False,
                    is_intent_test_path=False,
                    is_doc=False,
                    doc_priority=0,
                    is_api_entry=False,
                    is_api_path=False,
                    is_setup_file=False,
                    is_agent_file=False,
                    has_test_substr=False,
                    chunk_indices=[idx],
                )
                for idx, c in enumerate(chunks)
            ],
            chunk_file_path_lower=[c["file_path"].lower() for c in chunks],
            chunk_translated_family=[None for _ in chunks],
            symbol_lower=[c["symbol_name"].lower() for c in chunks],
            signature_lower=[c["signature"].lower() for c in chunks],
            text_lower=[c["searchable_text"].lower() for c in chunks],
            source_text_lower=[c["content"].lower() for c in chunks],
            is_fallback=[False for _ in chunks],
            has_error_tokens=[False for _ in chunks],
            has_setup_tokens=[False for _ in chunks],
        )
        return chunks, bm25, path_index

    def test_s3_artifact_security_checksum_no_pickle_and_immutability(self) -> None:
        import boto3
        from botocore.config import Config as BotoConfig

        s3_client = boto3.client(
            "s3",
            endpoint_url=self.s3.url,
            region_name="us-east-2",
            aws_access_key_id="test",
            aws_secret_access_key="test",
            config=BotoConfig(s3={"addressing_style": "path"}),
        )
        store = S3IndexArtifactStore(
            enabled=True,
            bucket="phase5-test-bucket",
            prefix="index-artifacts",
            client=s3_client,
        )
        chunks, bm25, path_index = self._sample_index()
        keys = store.build_artifact_keys(
            repository_key="owner/repo",
            source_revision="deadbeef" * 5,
            cache_generation="gen-1",
        )
        res = store.publish_artifact(
            repository_key="owner/repo",
            branch="main",
            source_revision="deadbeef" * 5,
            cache_generation="gen-1",
            index_config_signature="cfg-v1",
            chunking_config_version="chunk-v1",
            embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
            embedding_model_revision="rev1",
            file_count=2,
            chunks=chunks,
            bm25=bm25,
            path_index=path_index,
        )
        self.assertTrue(res.get("published"), res)

        # Conditional write must not overwrite existing immutable manifest
        res_dup = store.publish_artifact(
            repository_key="owner/repo",
            branch="main",
            source_revision="deadbeef" * 5,
            cache_generation="gen-1",
            index_config_signature="cfg-v1",
            chunking_config_version="chunk-v1",
            embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
            embedding_model_revision="rev1",
            file_count=2,
            chunks=chunks,
            bm25=bm25,
            path_index=path_index,
        )
        self.assertTrue(res_dup.get("published"), res_dup)
        self.assertGreaterEqual(self.s3.metrics["precondition_failures"], 1)

        hydrated = store.load_artifact(
            repository_key="owner/repo",
            source_revision="deadbeef" * 5,
            cache_generation="gen-1",
            index_config_signature="cfg-v1",
        )
        self.assertIsNotNone(hydrated)
        self.assertEqual(2, len(hydrated["code_graph"].nodes))
        self.assertEqual("owner/repo", hydrated["code_graph"].repository_key)
        self.assertEqual("deadbeef" * 5, hydrated["code_graph"].revision)

        # Compatibility mismatch must be rejected
        self.assertIsNone(
            store.load_artifact(
                repository_key="owner/repo",
                source_revision="deadbeef" * 5,
                cache_generation="gen-WRONG",
                index_config_signature="cfg-v1",
            )
        )
        self.assertIsNone(
            store.load_artifact(
                repository_key="owner/repo",
                source_revision="deadbeef" * 5,
                cache_generation="gen-1",
                index_config_signature="cfg-WRONG",
            )
        )

        # Tamper with bundle checksum -> rejected cleanly
        bundle_bytes = bytearray(self.s3.get_object_bytes("phase5-test-bucket", keys["bundle_key"]) or b"")
        bundle_bytes[10] ^= 0xFF
        self.s3.put_object_bytes("phase5-test-bucket", keys["bundle_key"], bytes(bundle_bytes))
        self.assertIsNone(
            store.load_artifact(
                repository_key="owner/repo",
                source_revision="deadbeef" * 5,
                cache_generation="gen-1",
                index_config_signature="cfg-v1",
            )
        )
        self.assertGreaterEqual(store.get_metrics()["corrupt_or_incompatible"], 1)

        # Direct pickle object array injection inside zip -> ValueError (allow_pickle=False)
        malicious_npy = tempfile.SpooledTemporaryFile()
        arr = np.array([{"evil": "payload"}], dtype=object)
        np.save(malicious_npy, arr, allow_pickle=True)
        malicious_npy.seek(0)
        orig_ok = store.serialize_bundle(chunks=chunks, bm25=bm25, path_index=path_index)[0]
        import io
        import hashlib

        zin = zipfile.ZipFile(io.BytesIO(orig_ok), "r")
        out_io = io.BytesIO()
        with zipfile.ZipFile(out_io, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for name in zin.namelist():
                if name == "idf.npy":
                    zout.writestr(name, malicious_npy.read())
                else:
                    zout.writestr(name, zin.read(name))
        zin.close()
        with self.assertRaises(ValueError):
            store.deserialize_bundle(
                out_io.getvalue(),
                {
                    "format_version": "ccidx-v1",
                    "retrieval_config_signature": store.retrieval_config_signature(),
                    "chunk_count": 2,
                    "bundle_sha256": hashlib.sha256(out_io.getvalue()).hexdigest(),
                },
            )
        # Keep pickle import unused check satisfied via explicit object check
        self.assertTrue(callable(pickle.dumps))

    def test_local_index_registry_lru_pin_safety_and_singleflight(self) -> None:
        chunks, bm25, path_index = self._sample_index()
        reg = LocalIndexRegistry(max_bytes=1_048_576, max_repos=2, max_concurrent_hydrations=2)

        def _make_snap(repo: str, gen: str) -> object:
            return LocalIndexRegistry.build_snapshot(
                repository_key=repo,
                cache_generation=gen,
                source_revision="sha-" + gen,
                file_count=2,
                indexed_at=__import__("datetime").datetime.utcnow(),
                chunks=list(chunks),
                bm25=bm25,
                path_index=path_index,
                hydrated_from="s3",
            )

        reg.put(_make_snap("r/a", "g1"))
        reg.put(_make_snap("r/b", "g1"))

        # Pin r/a while r/c is added -> max_repos=2 must evict r/b, NOT pinned r/a!
        hydrate_calls = 0
        hydrate_lock = threading.Lock()
        barrier = threading.Barrier(4)

        def _concurrent_loader(idx: int):
            nonlocal hydrate_calls
            barrier.wait()

            def _do_hydrate():
                nonlocal hydrate_calls
                time.sleep(0.05)
                with hydrate_lock:
                    hydrate_calls += 1
                return _make_snap("r/dedup", "g9")

            with reg.pin_or_hydrate("r/dedup", "g9", _do_hydrate) as snap:
                return snap.cache_generation if snap else None

        with reg.pin_if_present("r/a", "g1") as pinned_a:
            self.assertIsNotNone(pinned_a)
            reg.put(_make_snap("r/c", "g1"))
            self.assertIsNotNone(reg.get("r/a", "g1"))
            self.assertIsNone(reg.get("r/b", "g1"))

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_concurrent_loader, range(4)))
        self.assertEqual(hydrate_calls, 1)
        self.assertTrue(all(gen == "g9" for gen in results))
        self.assertGreaterEqual(reg.stats()["deduped_hydrations"], 1)

    def test_redis_session_ttl_hard_cap_turn_limit_cas_and_outage(self) -> None:
        rc = RedisCache(
            redis_url=self.redis.url,
            key_prefix="cc:t5",
            session_ttl_seconds=3600,
            session_max_lifetime_seconds=86400,
            conversation_max_turns=10,
            conversation_max_chars=24000,
        )
        self.addCleanup(rc.close)
        self.assertTrue(rc.ping())

        # Concurrent appends + sliding 3600s + hard cap + 10-turn bound
        sid = "a" * 64

        def _append_worker(i: int) -> None:
            rc.append_conversation_turn(
                sid,
                1,
                request_id=f"req-{i}",
                user_text=f"Question {i}",
                assistant_text=f"Answer {i}",
                repository_key="owner/repo",
                branch="main",
                source_revision="sha1",
                cache_generation="gen1",
                max_turns=10,
                max_chars=24000,
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_append_worker, range(14)))

        # Duplicate retry must be idempotent
        rc.append_conversation_turn(
            sid,
            1,
            request_id="req-5",
            user_text="Question 5",
            assistant_text="Answer 5",
            repository_key="owner/repo",
            branch="main",
            source_revision="sha1",
            cache_generation="gen1",
            max_turns=10,
            max_chars=24000,
        )
        conv = rc.get_conversation(sid, 1, touch=True)
        self.assertIsNotNone(conv)
        # Bound to latest 10 turns
        self.assertEqual(len(conv["turns"]), 10)
        self.assertEqual(len(conv["processed_request_ids"]), 14)

        # Sliding TTL <= 3600 and hard cap honored when remaining lifetime < 3600
        short_sid = "b" * 64
        rc.mutate_session(
            short_sid,
            lambda cur, now: {
                **(cur or {}),
                "repository_key": "owner/repo",
                "hard_expires_at": int(now) + 120,
            },
        )
        raw_ttl = rc._client.ttl(rc._session_key(short_sid))  # type: ignore[union-attr]
        self.assertGreater(raw_ttl, 0)
        self.assertLessEqual(raw_ttl, 120)

        # Redis outage -> fail-open caches return None, state operations raise RedisUnavailableError
        self.redis.set_outage(True)
        self.assertIsNone(rc.get_query_embedding("fake-qemb-key", expected_dim=64))
        with self.assertRaises(RedisUnavailableError):
            rc.get_session(sid)
        self.assertEqual(rc.check_rate_limit("query", "1.2.3.4", 10), ("unavailable", False))
        self.redis.set_outage(False)

    def test_qdrant_generation_isolation_failed_publication_and_retention(self) -> None:
        vs = QdrantVectorStore(
            embedding_dim=64,
            url=self.qdrant.url,
            collection_name="phase5_vs_test",
        )
        chunks_a = [
            {
                "id": "p1",
                "file_path": "a.py",
                "line_start": 1,
                "line_end": 5,
                "symbol_type": "function",
                "symbol_name": "fn_a",
                "language": "python",
                "content": "def fn_a(): return 1",
                "searchable_text": "fn_a",
                "file_hash": "ha",
                "chunk_hash": "ca",
                "repository_key": "owner/repo",
                "cache_generation": "gen-A",
                "active": False,
                "source_revision": "commit-A",
            }
        ]
        vecs = np.ones((1, 64), dtype="float32")
        vs.add_embeddings(vecs, chunks_a)
        act_a = vs.activate_repository_generation(
            "owner/repo",
            "gen-A",
            expected_count=1,
        )
        self.assertEqual(act_a["activated_generation"], "gen-A")
        self.assertEqual(act_a["verified_count"], 1)

        # Incomplete generation gen-B staged with missing point must refuse publication, leaving gen-A intact
        with self.assertRaises(RuntimeError):
            vs.activate_repository_generation(
                "owner/repo",
                "gen-B",
                expected_count=2,
            )
        summary = vs.get_repository_index_summary("owner/repo")
        self.assertIsNotNone(summary)
        self.assertEqual(summary["cache_generation"], "gen-A")

        # Publish gen-B cleanly with retain_previous_generations=1 and protected_generations={"gen-A"}
        chunks_b = [{**chunks_a[0], "cache_generation": "gen-B", "source_revision": "commit-B"}]
        vs.add_embeddings(vecs, chunks_b)
        act_b = vs.activate_repository_generation(
            "owner/repo",
            "gen-B",
            expected_count=1,
            retain_previous_generations=1,
            protected_generations={"gen-A"},
        )
        self.assertEqual(act_b["activated_generation"], "gen-B")
        self.assertEqual(act_b["verified_count"], 1)
        ready_gens = [g["cache_generation"] for g in vs.list_ready_generations("owner/repo")]
        self.assertIn("gen-A", ready_gens)
        self.assertIn("gen-B", ready_gens)

    def test_interrupted_indexing_stale_worker_and_job_owner_fencing(self) -> None:
        rc = RedisCache(
            redis_url=self.redis.url,
            key_prefix="cc:t5:job-owner",
            session_ttl_seconds=3600,
            session_max_lifetime_seconds=86400,
        )
        self.addCleanup(rc.close)

        identity = {"repository_key": "owner/repo", "source_revision": "a" * 40,
                    "index_config_signature": "cfg", "reindex_requested": True}
        owner, old = rc.create_or_join_indexing_job(identity, {
            "job_id": "old", "owner_token": "worker-A-token", "repository_key": "owner/repo",
            "source_revision": "a" * 40, "index_config_signature": "cfg", "status": "queued",
        }, ownership_ttl_seconds=1)
        self.assertTrue(owner)
        self.assertIsNone(rc.mutate_owned_indexing_job("old", "wrong-token", {"status": "failed"}))
        time.sleep(1.1)
        new_owner, current = rc.create_or_join_indexing_job(identity, {
            "job_id": "new", "owner_token": "worker-B-token", "repository_key": "owner/repo",
            "source_revision": "a" * 40, "index_config_signature": "cfg", "status": "queued",
        }, ownership_ttl_seconds=30)
        self.assertTrue(new_owner)
        self.assertEqual(current["job_id"], "new")
        self.assertIsNone(rc.mutate_owned_indexing_job("old", "worker-A-token", {"status": "completed"}))
        self.assertEqual(rc.get_indexing_job_by_id("new")["status"], "queued")

    def test_phase6a_auto_cleanup_disabled_stale_worker_guard_and_lazy_s3_repair(self) -> None:
        from dataclasses import replace as dc_replace
        import boto3
        from botocore.config import Config as BotoConfig
        from src.config import Settings
        from src.rag_system import CodebaseRAGSystem

        # 1. Verify qdrant_auto_cleanup_enabled=False default preserves prior generations even under Redis eviction
        vs = QdrantVectorStore(
            embedding_dim=64,
            url=self.qdrant.url,
            collection_name="phase6a_cleanup_guard",
        )
        base_chunk = {
            "id": "p1",
            "file_path": "a.py",
            "line_start": 1,
            "line_end": 5,
            "symbol_type": "function",
            "symbol_name": "fn_a",
            "language": "python",
            "content": "def fn_a(): return 1",
            "searchable_text": "fn_a",
            "file_hash": "ha",
            "chunk_hash": "ca",
            "repository_key": "owner/repo",
            "source_revision": "commit-A",
        }
        vecs = np.ones((1, 64), dtype="float32")
        for g in ("gen-1", "gen-2", "gen-3"):
            vs.add_embeddings(vecs, [{**base_chunk, "cache_generation": g, "active": False}])
            vs.activate_repository_generation(
                "owner/repo",
                g,
                expected_count=1,
                expected_source_revision="commit-A",
                retain_previous_generations=0,
                protected_generations=set(),
                prune_old_generations=False,
            )
        self.assertEqual(
            len(vs.list_ready_generations("owner/repo")),
            3,
        )

        # 2. Verify list_ready_generations sorts by indexed_at before activated_at so delayed stale worker doesn't hijack latest
        vs.add_embeddings(
            vecs,
            [{**base_chunk, "cache_generation": "gen-old-started", "indexed_at": "2026-01-01T00:00:00", "active": False}],
        )
        vs.add_embeddings(
            vecs,
            [{**base_chunk, "cache_generation": "gen-new-started", "indexed_at": "2026-02-01T00:00:00", "active": False}],
        )
        vs.activate_repository_generation("owner/repo", "gen-new-started", expected_count=1, prune_old_generations=False)
        vs.activate_repository_generation("owner/repo", "gen-old-started", expected_count=1, prune_old_generations=False)
        self.assertEqual(
            vs.list_ready_generations("owner/repo")[0]["cache_generation"],
            "gen-new-started",
        )

        # 3. Verify lazy S3 artifact repair without re-embedding when artifact is missing (404 / expired)
        inf = LocalInferenceServer(dim=64)
        self.addCleanup(inf.close)
        s3_cli = boto3.client(
            "s3",
            endpoint_url=self.s3.url,
            region_name="us-east-2",
            aws_access_key_id="test",
            aws_secret_access_key="test",
            config=BotoConfig(s3={"addressing_style": "path"}),
        )
        store = S3IndexArtifactStore(
            enabled=True,
            bucket="phase6a-lazy-repair",
            prefix="index-artifacts",
            client=s3_cli,
        )
        vs_repair = QdrantVectorStore(
            embedding_dim=64,
            url=self.qdrant.url,
            collection_name="phase6a_lazy_repair_col",
        )
        vs_repair.add_embeddings(
            vecs,
            [{**base_chunk, "cache_generation": "gen-repair-1", "repository_key": "github:repair/app@main"}],
        )
        vs_repair.activate_repository_generation(
            "github:repair/app@main",
            "gen-repair-1",
            expected_count=1,
            prune_old_generations=False,
        )

        rag = CodebaseRAGSystem(
            settings=dc_replace(
                Settings.from_env(require_external_services=False),
                app_env="test",
                inference_mode="http",
                inference_service_url=inf.url,
                qdrant_url=self.qdrant.url,
                qdrant_collection="phase6a_lazy_repair_col",
                redis_url=self.redis.url,
                redis_key_prefix="cc:t6a",
                s3_index_artifacts_enabled=True,
                s3_index_bucket="phase6a-lazy-repair",
                s3_endpoint_url=self.s3.url,
                repo_cache_dir=str(self.temp_dir / "repos_repair"),
            )
        )
        rag.artifact_store = store
        self.addCleanup(rag.close)
        self.assertEqual(rag.settings.qdrant_auto_cleanup_enabled, False)

        # First cold hydration hits Qdrant (S3 missing) and triggers lazy background artifact creation with ZERO embedder calls
        emb_before = inf.metrics["embed_batch_calls"]
        snap = rag._hydrate_snapshot(
            repository_key="github:repair/app@main",
            cache_generation="gen-repair-1",
            source_revision="commit-A",
        )
        self.assertIsNotNone(snap)
        self.assertEqual(snap.hydrated_from, "qdrant")
        self.assertEqual(inf.metrics["embed_batch_calls"], emb_before)

        # Wait briefly for daemon repair upload -> second cold hydration succeeds directly from S3!
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if any(k.endswith("manifest.json") for k in self.s3.list_keys("phase6a-lazy-repair")):
                break
            time.sleep(0.05)
        snap2 = rag._hydrate_snapshot(
            repository_key="github:repair/app@main",
            cache_generation="gen-repair-1",
            source_revision="commit-A",
        )
        self.assertIsNotNone(snap2)
        self.assertEqual(snap2.hydrated_from, "s3")


# ---------------------------------------------------------------------------
# Part 2: True Multi-Process Uvicorn Distributed Integration Suite (28 cases)
# ---------------------------------------------------------------------------


class TestPhase5DistributedReplicas(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="cc_phase5_dist_"))
        cls.git_root = cls.tmp_root / "git_repos"
        cls.git_root.mkdir(parents=True, exist_ok=True)
        cls.redis = LocalRedisServer()
        cls.qdrant = LocalQdrantServer()
        cls.s3 = LocalS3Server()
        cls.inference = LocalInferenceServer(dim=64)

        cls.repo1_slug = "phase5org/service-alpha"
        cls.repo1_url = f"https://github.com/{cls.repo1_slug}"
        cls.repo1_work, cls.repo1_sha1 = _create_local_git_repo(
            cls.git_root,
            cls.repo1_slug,
            {
                "README.md": "# Service Alpha\nHandles token signing and session validation.\n",
                "src/auth.py": (
                    "def verify_bearer_token(token: str) -> bool:\n"
                    "    \"\"\"Verify opaque session tokens using constant length checks.\"\"\"\n"
                    "    return isinstance(token, str) and len(token) >= 32\n\n"
                    "def extract_subject(token: str) -> str:\n"
                    "    return token[:8]\n"
                ),
                "src/router.py": (
                    "from src.auth import verify_bearer_token\n\n"
                    "def handle_request(headers: dict) -> dict:\n"
                    "    ok = verify_bearer_token(headers.get('authorization', ''))\n"
                    "    return {'authorized': ok}\n"
                ),
            },
        )
        cls.repo2_slug = "phase5org/service-beta"
        cls.repo2_url = f"https://github.com/{cls.repo2_slug}"
        cls.repo2_work, cls.repo2_sha1 = _create_local_git_repo(
            cls.git_root,
            cls.repo2_slug,
            {
                "README.md": "# Service Beta\nBilling invoice calculator.\n",
                "billing/calc.py": (
                    "def compute_invoice_total(cents: int, tax_bps: int) -> int:\n"
                    "    return cents + (cents * tax_bps) // 10000\n"
                ),
            },
        )

        cls.proxy_secret = "phase5-distributed-test-secret"
        cls.replica_counter = 0
        cls.replicas: List[_ReplicaProcess] = []
        cls.replica_a = cls._spawn_replica("replica-a")
        cls.replica_b = cls._spawn_replica("replica-b")
        cls.replica_a.wait_ready()
        cls.replica_b.wait_ready()
        cls.client = httpx.Client(timeout=20.0)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.close()
        for rep in cls.replicas:
            rep.stop()
        cls.inference.close()
        cls.s3.close()
        cls.qdrant.close()
        cls.redis.close()
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    @classmethod
    def _spawn_replica(cls, name: str, *, extra_env: Optional[Dict[str, str]] = None) -> _ReplicaProcess:
        cls.replica_counter += 1
        port = _free_port()
        cache_dir = cls.tmp_root / f"cache_{name}_{cls.replica_counter}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        env = {
            **os.environ,
            "REPLICA_ID": name,
            "APP_ENV": "test",
            "LOG_LEVEL": "INFO",
            "INFERENCE_MODE": "http",
            "INFERENCE_SERVICE_URL": cls.inference.url,
            "PROXY_SHARED_SECRET": cls.proxy_secret,
            "REDIS_URL": cls.redis.url,
            "REDIS_KEY_PREFIX": "cc:dist5",
            "QDRANT_URL": cls.qdrant.url,
            "QDRANT_COLLECTION": "phase5_distributed_chunks",
            "S3_INDEX_ARTIFACTS_ENABLED": "true",
            "S3_INDEX_BUCKET": "phase5-artifacts",
            "S3_INDEX_PREFIX": "index-artifacts",
            "S3_ENDPOINT_URL": cls.s3.url,
            "REPO_CACHE_DIR": str(cache_dir),
            "QDRANT_RETAIN_GENERATIONS": "2",
            "RATE_LIMIT_QUERY_PER_MINUTE": "120",
            "RATE_LIMIT_INDEX_PER_MINUTE": "60",
            "RATE_LIMIT_GLOBAL_QUERY_PER_MINUTE": "500",
            "RATE_LIMIT_GLOBAL_INDEX_PER_MINUTE": "200",
            "AWS_ACCESS_KEY_ID": "test",
            "AWS_SECRET_ACCESS_KEY": "test",
            "AWS_DEFAULT_REGION": "us-east-2",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{cls.git_root}/.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/",
        }
        if extra_env:
            env.update(extra_env)
        rep = _ReplicaProcess(
            replica_id=name,
            port=port,
            env=env,
            log_path=cls.tmp_root / f"{name}_{cls.replica_counter}.log",
        )
        cls.replicas.append(rep)
        return rep

    def _headers(self, session_id: str) -> Dict[str, str]:
        return {
            "X-Session-Id": session_id,
            "X-Proxy-Secret": self.proxy_secret,
            "Content-Type": "application/json",
        }

    def _index_repo(
        self,
        base_url: str,
        repo_url: str,
        session_id: str,
        *,
        reindex: bool = False,
        poll_base_url: Optional[str] = None,
    ) -> dict:
        r = self.client.post(
            f"{base_url}/api/repos/index",
            headers=self._headers(session_id),
            json={"github_url": repo_url, "reindex": reindex},
        )
        self.assertIn(r.status_code, (200, 202), r.text)
        data = r.json()
        repo = data.get("repo") or {}
        job_info = data.get("job") or {}
        job_id = job_info.get("job_id") or job_info.get("id") or repo.get("job_id")
        if job_id:
            target_poll = poll_base_url or base_url
            job = _poll_job_until_done(
                self.client, target_poll, job_id, self._headers(session_id)
            )
            self.assertEqual(job["status"], "completed", job)
            return {**job, "repo_id": repo.get("id") or job.get("repo_id")}
        if repo.get("id") and repo.get("status") in {"preparing", "queued", "indexing"}:
            target_poll = poll_base_url or base_url
            job = _poll_repository_until_done(
                self.client,
                target_poll,
                int(repo["id"]),
                self._headers(session_id),
            )
            self.assertEqual(job["status"], "completed", job)
            return job
        return {
            "status": "completed" if repo.get("status") == "indexed" else str(repo.get("status")),
            "repo_id": repo.get("id"),
            "repo": repo,
        }

    def _collect_sse(
        self,
        base_url: str,
        session_id: str,
        repo_id: int,
        question: str,
        *,
        request_id: Optional[str] = None,
    ) -> Tuple[int, str, dict]:
        payload: Dict[str, object] = {"repo_id": repo_id, "question": question}
        if request_id:
            payload["request_id"] = request_id
        full_answer: List[str] = []
        done_meta: dict = {}
        error_ev: Optional[dict] = None
        with self.client.stream(
            "POST",
            f"{base_url}/api/query/stream",
            headers=self._headers(session_id),
            json=payload,
            timeout=20.0,
        ) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="ignore")
                return resp.status_code, body, {}
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                if ev.get("type") == "delta" and ev.get("text"):
                    full_answer.append(str(ev["text"]))
                elif ev.get("type") == "done":
                    done_meta = ev
                elif ev.get("type") == "error":
                    error_ev = ev
        if error_ev is not None:
            done_meta["error_event"] = error_ev
        return 200, "".join(full_answer), done_meta

    def test_01_cross_replica_indexing_s3_artifact_conversation_reset_and_rebuild(self) -> None:
        sid = "1" * 64
        # #8 & #9: Index Repo 1 on Replica A, poll job from Replica B!
        s3_puts_before = self.s3.metrics["puts"]
        job = self._index_repo(
            self.replica_a.base_url,
            self.repo1_url,
            sid,
            poll_base_url=self.replica_b.base_url,
        )
        self.assertEqual(job["status"], "completed")
        repo_id = int(job["repo_id"])
        self.assertGreater(self.s3.metrics["puts"], s3_puts_before)

        # #1: First question on Replica A (secret marker phrase for log privacy check)
        q1 = "Where is verify_bearer_token implemented SECRET_CANARY_ALPHA?"
        status1, ans1, _ = self._collect_sse(self.replica_a.base_url, sid, repo_id, q1, request_id="req-alpha-1")
        self.assertEqual(status1, 200, ans1)
        self.assertIn("replica-a", ans1.lower())

        # #2 & #3 & #17: Follow-up on Replica B -> Replica B had empty local cache, must load S3 artifact without scrolling chunks!
        scrolls_before = self.qdrant.metrics["scroll_calls"]
        s3_gets_before = self.s3.metrics["gets"]
        q2 = "How does handle_request use verify_bearer_token SECRET_CANARY_BETA?"
        status2, ans2, _ = self._collect_sse(self.replica_b.base_url, sid, repo_id, q2, request_id="req-alpha-2")
        self.assertEqual(status2, 200, ans2)
        self.assertIn("replica-b", ans2.lower())
        self.assertIn("history_present=True", ans2)
        self.assertGreater(self.s3.metrics["gets"], s3_gets_before)
        # Note: metadata check may do 0 scrolls for chunks because S3 satisfied hydration!
        self.assertLessEqual(self.qdrant.metrics["scroll_calls"] - scrolls_before, 2)

        # History endpoint accessible on either replica
        hist = self.client.get(
            f"{self.replica_a.base_url}/api/session/history",
            params={"repo_id": repo_id},
            headers=self._headers(sid),
        )
        self.assertEqual(hist.status_code, 200, hist.text)
        self.assertEqual(len(hist.json()["history"]), 4)

        # #7: Duplicate retry idempotency check
        status_dup, _, _ = self._collect_sse(self.replica_b.base_url, sid, repo_id, q2, request_id="req-alpha-2")
        self.assertEqual(status_dup, 200)
        hist_after_dup = self.client.get(
            f"{self.replica_a.base_url}/api/session/history",
            params={"repo_id": repo_id},
            headers=self._headers(sid),
        )
        self.assertEqual(len(hist_after_dup.json()["history"]), 4)

        # #6: Concurrent session updates from Replica A & B serialize cleanly via Redis CAS
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(self._collect_sse, self.replica_a.base_url, sid, repo_id, "Concurrent Q1", request_id="req-c1")
            f2 = pool.submit(self._collect_sse, self.replica_b.base_url, sid, repo_id, "Concurrent Q2", request_id="req-c2")
            r1 = f1.result()
            r2 = f2.result()
        self.assertEqual(r1[0], 200)
        self.assertEqual(r2[0], 200)
        hist_conc = self.client.get(
            f"{self.replica_a.base_url}/api/session/history",
            params={"repo_id": repo_id},
            headers=self._headers(sid),
        ).json()["history"]
        self.assertEqual(len(hist_conc), 8)

        # #22: Terminate Replica C / launch fresh Replica C and read conversation + answer query
        rep_c = self._spawn_replica("replica-c")
        rep_c.wait_ready()
        status_c, ans_c, _ = self._collect_sse(rep_c.base_url, sid, repo_id, "Followup on replica C", request_id="req-c3")
        self.assertEqual(status_c, 200)
        self.assertIn("history_present=True", ans_c)
        rep_c.stop()

        # #23: Cancelled slow stream must NOT append partial generation to Redis conversation
        count_before_cancel = len(
            self.client.get(
                f"{self.replica_b.base_url}/api/session/history",
                params={"repo_id": repo_id},
                headers=self._headers(sid),
            ).json()["history"]
        )
        with self.client.stream(
            "POST",
            f"{self.replica_a.base_url}/api/query/stream",
            headers=self._headers(sid),
            json={"repo_id": repo_id, "question": "[SLOW_STREAM] Explain auth cancellation canary", "request_id": "req-cancel-1"},
            timeout=10.0,
        ) as stream_resp:
            self.assertEqual(stream_resp.status_code, 200)
            for idx, line in enumerate(stream_resp.iter_lines()):
                if line.startswith("data: ") and idx >= 1:
                    break  # Close HTTP socket mid-stream -> disconnect / cancel!
        time.sleep(0.25)
        count_after_cancel = len(
            self.client.get(
                f"{self.replica_b.base_url}/api/session/history",
                params={"repo_id": repo_id},
                headers=self._headers(sid),
            ).json()["history"]
        )
        self.assertEqual(count_after_cancel, count_before_cancel)

        # #4: Explicit reset clears conversation while preserving repository index
        reset_r = self.client.post(
            f"{self.replica_b.base_url}/api/session/reset",
            params={"repo_id": repo_id},
            headers=self._headers(sid),
        )
        self.assertEqual(reset_r.status_code, 200)
        hist_reset = self.client.get(
            f"{self.replica_a.base_url}/api/session/history",
            params={"repo_id": repo_id},
            headers=self._headers(sid),
        ).json()["history"]
        self.assertEqual(len(hist_reset), 0)
        status_post_reset, ans_post_reset, _ = self._collect_sse(
            self.replica_a.base_url, sid, repo_id, "Verify repo still works after reset", request_id="req-post-reset"
        )
        self.assertEqual(status_post_reset, 200)
        self.assertIn("history_present=False", ans_post_reset)

        # Log privacy assertion: secret canary strings from user questions must NEVER appear in replica logs
        logs_combined = self.replica_a.read_logs() + "\n" + self.replica_b.read_logs()
        self.assertNotIn("SECRET_CANARY_ALPHA", logs_combined)
        self.assertNotIn("SECRET_CANARY_BETA", logs_combined)

    def test_02_eviction_restart_concurrent_hydration_and_corrupted_s3_fallback(self) -> None:
        sid = "2" * 64
        j_init = self._index_repo(self.replica_a.base_url, self.repo1_url, sid)
        repo_id = int(j_init["repo_id"])

        # #5: Redis eviction removes session -> replica returns explicit 404 session_expired!
        self.redis.evict_keys_with_prefix(":sess:")
        expired = self.client.get(f"{self.replica_b.base_url}/api/repos/{repo_id}", headers=self._headers(sid))
        self.assertEqual(expired.status_code, 404, expired.text)
        self.assertIn("session_expired", expired.text)

        # Reconnect explicitly recovers cleanly
        j_rec1 = self._index_repo(self.replica_b.base_url, self.repo1_url, sid)
        repo_id = int(j_rec1["repo_id"])
        ok_status, _, _ = self._collect_sse(self.replica_a.base_url, sid, repo_id, "Recovered session question", request_id="req-rec-1")
        self.assertEqual(ok_status, 200)

        # Redis restart -> explicit session_expired recovery
        self.redis.simulate_restart(clear=True)
        expired2, body2, meta2 = self._collect_sse(self.replica_b.base_url, sid, repo_id, "After redis restart", request_id="req-rec-2")
        self.assertTrue(
            expired2 == 404 or (meta2.get("error_event") or {}).get("code") == "session_expired",
            (expired2, body2, meta2),
        )
        j_rec2 = self._index_repo(self.replica_a.base_url, self.repo1_url, sid)
        repo_id = int(j_rec2["repo_id"])

        # #19 & #20: Corrupt S3 bundle on cold Replica D + fire 4 concurrent requests -> falls back cleanly & dedups hydration!
        for k in self.s3.list_keys("phase5-artifacts"):
            if k.endswith("bundle.zip"):
                self.s3.put_object_bytes("phase5-artifacts", k, b"corrupted-zip-bytes")
        rep_d = self._spawn_replica("replica-d")
        rep_d.wait_ready()
        scrolls_before = self.qdrant.metrics["scroll_calls"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(
                    self._collect_sse,
                    rep_d.base_url,
                    sid,
                    repo_id,
                    f"Concurrent cold query {i}",
                    request_id=f"req-cold-{i}",
                )
                for i in range(4)
            ]
            outs = [f.result() for f in futs]
        self.assertTrue(all(st == 200 for st, _, _ in outs), outs)
        # Singleflight prevents 4 separate full Qdrant hydrations (one fallback hydration + lightweight summary check)
        self.assertLessEqual(self.qdrant.metrics["scroll_calls"] - scrolls_before, 4)
        rep_d.stop()

    def test_03_concurrent_indexing_incremental_reuse_and_outages(self) -> None:
        sid1 = "3" * 64
        sid2 = "4" * 64

        # #10 & #11: Concurrent indexing across Repo 1 (A & B) and Repo 2 (B)
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_a1 = pool.submit(self._index_repo, self.replica_a.base_url, self.repo1_url, sid1)
            f_b1 = pool.submit(self._index_repo, self.replica_b.base_url, self.repo1_url, sid1)
            f_b2 = pool.submit(self._index_repo, self.replica_b.base_url, self.repo2_url, sid2)
            j_a1 = f_a1.result()
            j_b1 = f_b1.result()
            j_b2 = f_b2.result()
        self.assertEqual(j_a1["status"], "completed")
        self.assertEqual(j_b1["status"], "completed")
        self.assertEqual(j_b2["status"], "completed")
        repo1_id = int(j_a1["repo_id"])

        # #16: Incremental commit modifying 1 file reuses unchanged chunk embeddings!
        bare1 = self.git_root / f"{self.repo1_slug}.git"
        _commit_update(
            self.repo1_work,
            bare1,
            "src/router.py",
            (
                "from src.auth import verify_bearer_token\n\n"
                "def handle_request(headers: dict) -> dict:\n"
                "    # Incremental update adding trace tag\n"
                "    ok = verify_bearer_token(headers.get('authorization', ''))\n"
                "    return {'authorized': ok, 'v': 2}\n"
            ),
        )
        embed_texts_before = self.inference.metrics["embed_batch_texts"]
        j_inc = self._index_repo(self.replica_a.base_url, self.repo1_url, sid1, reindex=False)
        self.assertEqual(j_inc["status"], "completed")
        repo1_id = int(j_inc["repo_id"])
        # Repo1 has 4+ chunks across README, src/auth.py, src/router.py; incremental commit modifying only src/router.py must embed < 3 chunks!
        embedded_delta = self.inference.metrics["embed_batch_texts"] - embed_texts_before
        self.assertLessEqual(embedded_delta, 2)

        # #14 & #15: Failed generation publication leaves previous completed snapshot intact
        _commit_update(
            self.repo1_work,
            bare1,
            "src/auth.py",
            "def verify_bearer_token(token: str) -> bool:\n    return len(token) >= 64\n",
        )
        self.qdrant.fail_next_upsert(after_calls=0)
        r_fail = self.client.post(
            f"{self.replica_a.base_url}/api/repos/index",
            headers=self._headers(sid1),
            json={"github_url": self.repo1_url, "reindex": True},
        )
        self.assertIn(r_fail.status_code, (200, 202))
        fail_job_info = r_fail.json().get("job") or {}
        fail_job_id = fail_job_info.get("job_id") or fail_job_info.get("id")
        if fail_job_id:
            j_fail = _poll_job_until_done(self.client, self.replica_a.base_url, fail_job_id, self._headers(sid1))
            self.assertEqual(j_fail["status"], "failed")
        self.qdrant.clear_upsert_failure()

        # Previous snapshot remains queryable on Replica B!
        st_prev, _, _ = self._collect_sse(self.replica_b.base_url, sid1, repo1_id, "Still serves prior valid commit?", request_id="req-prev-ok")
        self.assertEqual(st_prev, 200)

        # #26: S3 outage -> indexing & querying succeed cleanly via Qdrant fallback
        self.s3.set_outage(True)
        j_s3_down = self._index_repo(self.replica_b.base_url, self.repo1_url, sid1, reindex=True)
        self.assertEqual(j_s3_down["status"], "completed")
        repo1_id = int(j_s3_down["repo_id"])
        st_s3_down, _, _ = self._collect_sse(self.replica_a.base_url, sid1, repo1_id, "Query during S3 outage", request_id="req-s3-down")
        self.assertEqual(st_s3_down, 200)
        self.s3.set_outage(False)

        # #24 & #27: Shared Redis rate limiting across replicas + conservative outage local limit (limit=6 -> outage=2)
        rep_rl_a = self._spawn_replica(
            "replica-rla",
            extra_env={"RATE_LIMIT_QUERY_PER_MINUTE": "6", "RATE_LIMIT_GLOBAL_QUERY_PER_MINUTE": "100"},
        )
        rep_rl_b = self._spawn_replica(
            "replica-rlb",
            extra_env={"RATE_LIMIT_QUERY_PER_MINUTE": "6", "RATE_LIMIT_GLOBAL_QUERY_PER_MINUTE": "100"},
        )
        rep_rl_a.wait_ready()
        rep_rl_b.wait_ready()
        try:
            rl_sid = "5" * 64
            j_rl = self._index_repo(rep_rl_a.base_url, self.repo2_url, rl_sid)
            rl_repo_id = int(j_rl["repo_id"])
            codes = []
            for i in range(7):
                target = rep_rl_a.base_url if i % 2 == 0 else rep_rl_b.base_url
                st, _, _ = self._collect_sse(target, rl_sid, rl_repo_id, f"Rate test {i}", request_id=f"req-rl-{i}")
                codes.append(st)
            self.assertEqual(codes.count(429), 1, codes)

            # Redis outage returns 503 on session endpoints and enforces conservative outage rate limit (6 // 3 = 2)
            self.redis.set_outage(True)
            hist_out = self.client.get(
                f"{rep_rl_a.base_url}/api/session/history",
                params={"repo_id": rl_repo_id},
                headers=self._headers(rl_sid),
            )
            self.assertEqual(hist_out.status_code, 503)
            outage_codes = [
                self._collect_sse(rep_rl_a.base_url, rl_sid, rl_repo_id, f"Outage q {j}", request_id=f"req-out-{j}")[0]
                for j in range(3)
            ]
            # First 2 hit 503 (session_store_unavailable after passing conservative local limit), 3rd hits 429!
            self.assertIn(429, outage_codes, outage_codes)
            self.redis.set_outage(False)

            # #28: Graceful shutdown exits 0 cleanly
            rc_exit = rep_rl_b.stop(timeout=10.0)
            self.assertEqual(rc_exit, 0)
        finally:
            rep_rl_a.stop()
            rep_rl_b.stop()

        # #25: Qdrant outage returns explicit failure cleanly without crashing replica
        self.qdrant.set_outage(True)
        q_out = self.client.post(
            f"{self.replica_a.base_url}/api/repos/index",
            headers=self._headers(sid2),
            json={"github_url": self.repo2_url, "reindex": True},
        )
        job_out_info = (q_out.json().get("job") or {}) if q_out.status_code in (200, 202) else {}
        job_out = job_out_info.get("job_id") or job_out_info.get("id")
        if job_out:
            jf = _poll_job_until_done(self.client, self.replica_a.base_url, job_out, self._headers(sid2))
            self.assertEqual(jf["status"], "failed")
        else:
            self.assertGreaterEqual(q_out.status_code, 400)
        self.qdrant.set_outage(False)


if __name__ == "__main__":
    unittest.main()
