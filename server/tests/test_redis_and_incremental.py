import hashlib
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import redis
from qdrant_client import QdrantClient

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

import server_app
from src.config import Settings
from src.rag_system import CodebaseRAGSystem
from src.redis_cache import RedisCache
from src.repo_fetcher import RepoFetcher


class _FakeRedisClient:
    """Minimal thread-safe in-memory Redis substitute supporting TTLs for unit tests."""

    def __init__(self):
        self._lock = threading.Lock()
        self._store: dict[str, tuple[bytes, float | None]] = {}
        self.fail_mode = False

    def _check(self):
        if self.fail_mode:
            raise redis.exceptions.ConnectionError("Simulated Redis outage")

    def _evict_if_expired(self, key: str):
        entry = self._store.get(key)
        if entry is not None and entry[1] is not None and time.monotonic() >= entry[1]:
            self._store.pop(key, None)
            return None
        return entry

    def ping(self):
        self._check()
        return True

    def get(self, key: str):
        self._check()
        with self._lock:
            entry = self._evict_if_expired(key)
            return None if entry is None else entry[0]

    def set(self, key: str, value, ex=None, nx=False):
        self._check()
        raw = value if isinstance(value, (bytes, bytearray)) else str(value).encode("utf-8")
        expires_at = (time.monotonic() + float(ex)) if ex is not None else None
        with self._lock:
            self._evict_if_expired(key)
            if nx and key in self._store:
                return False
            self._store[key] = (bytes(raw), expires_at)
            return True

    def delete(self, *keys):
        self._check()
        with self._lock:
            removed = 0
            for key in keys:
                if key in self._store:
                    self._store.pop(key, None)
                    removed += 1
            return removed

    def incr(self, key: str):
        self._check()
        with self._lock:
            entry = self._evict_if_expired(key)
            current = int(entry[0].decode("utf-8")) if entry is not None else 0
            nxt = current + 1
            expires_at = entry[1] if entry is not None else None
            self._store[key] = (str(nxt).encode("utf-8"), expires_at)
            return nxt

    def expire(self, key: str, seconds: int):
        self._check()
        with self._lock:
            entry = self._evict_if_expired(key)
            if entry is None:
                return False
            self._store[key] = (entry[0], time.monotonic() + float(seconds))
            return True

    def pipeline(self, transaction=False):
        return _FakePipeline(self)

    def close(self):
        pass


class _FakePipeline:
    def __init__(self, client: _FakeRedisClient):
        self._client = client
        self._ops = []

    def delete(self, *keys):
        self._ops.append(("delete", keys))

    def incr(self, key):
        self._ops.append(("incr", (key,)))

    def expire(self, key, seconds):
        self._ops.append(("expire", (key, seconds)))

    def execute(self):
        results = []
        for name, args in self._ops:
            results.append(getattr(self._client, name)(*args))
        self._ops.clear()
        return results


class _CountingEmbedder:
    model_name = "Qwen/Qwen3-Embedding-0.6B"
    model_revision = "rev-test-1"

    def __init__(self, dim: int = 8):
        self.dim = dim
        self.embed_text_calls = 0
        self.embed_batch_calls = 0
        self.embedded_batch_texts: list[str] = []
        self.fail_on_batch = False
        self.batch_started_event: threading.Event | None = None
        self.batch_release_event: threading.Event | None = None
        self.last_profile = {}

    def get_embedding_dim(self) -> int:
        return self.dim

    def _vec_for_text(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        arr = np.frombuffer(digest[: self.dim * 4], dtype=np.uint32).astype("float32")
        norm = float(np.linalg.norm(arr)) or 1.0
        return (arr / norm).astype("float32")

    def embed_text(self, text: str) -> np.ndarray:
        self.embed_text_calls += 1
        return self._vec_for_text(text)

    def embed_batch(self, texts, progress_callback=None) -> np.ndarray:
        self.embed_batch_calls += 1
        if self.batch_started_event is not None:
            self.batch_started_event.set()
        if self.batch_release_event is not None:
            self.batch_release_event.wait(timeout=5.0)
        if self.fail_on_batch:
            raise RuntimeError("Simulated embedding failure")
        self.embedded_batch_texts.extend(texts)
        vectors = np.vstack([self._vec_for_text(t) for t in texts]).astype("float32")
        self.last_profile = {"input_tokens": sum(len(t.split()) for t in texts)}
        if progress_callback:
            progress_callback(len(texts), len(texts))
        return vectors


class _CountingReranker:
    reranker_model_name = "Qwen/Qwen3-Reranker-0.6B"

    def __init__(self):
        self.rerank_calls = 0

    def score_relevance_batch(self, query: str, documents: list[str]) -> list[float]:
        self.rerank_calls += 1
        scores = []
        q_words = set(query.lower().split())
        for doc in documents:
            d_words = set(doc.lower().split())
            overlap = len(q_words & d_words)
            scores.append(min(1.0, 0.2 + 0.1 * overlap))
        return scores


class _LocalGitRepoFetcher(RepoFetcher):
    """Maps GitHub URLs in tests to real local git repositories."""

    def __init__(self, base_dir: str, url_to_local: dict[str, Path]):
        super().__init__(base_dir=base_dir)
        self.url_to_local = url_to_local

    def _mapped_url(self, github_url: str) -> str:
        info = self.parse_github_url(github_url)
        local_repo = self.url_to_local[info["repo_url"]]
        return local_repo.as_uri()

    def resolve_remote_revision(self, github_url: str) -> dict:
        info = self.parse_github_url(github_url)
        if info["repo_url"] in self.url_to_local:
            mapped = self._mapped_url(github_url)
            branch = info["branch"]
            local_repo = self.url_to_local[info["repo_url"]]
            if not self._has_explicit_branch(github_url):
                branch = _git(local_repo, "symbolic-ref", "--short", "HEAD")
            rev = subprocess.run(
                ["git", "-C", str(local_repo), "rev-parse", f"{branch}^{{commit}}"],
                capture_output=True, text=True,
            )
            if rev.returncode != 0 and __import__("re").fullmatch(r"[0-9a-fA-F]{40}", branch):
                sha = branch.lower()
            elif rev.returncode == 0:
                sha = rev.stdout.strip().lower()
            else:
                raise ValueError("Unknown local Git fixture reference")
            return {**info, "branch": branch, "source_revision": sha, "resolved_remote": True}
        return super().resolve_remote_revision(github_url)

    def clone_repository(self, github_url: str, expected_commit: str | None = None) -> dict:
        info = self.parse_github_url(github_url)
        if info["repo_url"] not in self.url_to_local:
            return super().clone_repository(github_url, expected_commit=expected_commit)
        target_dir = self.base_dir / info["slug"]
        if target_dir.exists():
            import shutil

            shutil.rmtree(target_dir)
        mapped = self._mapped_url(github_url)
        resolved = self.resolve_remote_revision(github_url)
        branch = resolved["branch"]
        subprocess.run(["git", "clone", mapped, str(target_dir)], capture_output=True, text=True, check=True)
        if expected_commit:
            subprocess.run(["git", "-C", str(target_dir), "checkout", "--detach", expected_commit], capture_output=True, text=True, check=True)
        rev = subprocess.run(
            ["git", "-C", str(target_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return {
            **info,
            "branch": branch,
            "local_path": str(target_dir),
            "source_revision": rev,
        }


def _git(repo_path: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_path), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_git_repo(repo_path: Path) -> str:
    repo_path.mkdir(parents=True, exist_ok=True)
    _git(repo_path, "init", "-b", "main")
    _git(repo_path, "config", "user.name", "Test Author")
    _git(repo_path, "config", "user.email", "test@example.com")
    (repo_path / "auth.py").write_text(
        "def authenticate_token(token: str) -> bool:\n"
        "    return token.startswith('valid_')\n\n"
        "def helper_unchanged() -> int:\n"
        "    return 42\n",
        encoding="utf-8",
    )
    (repo_path / "router.py").write_text(
        "def route_request(path: str) -> str:\n"
        "    return f'routed:{path}'\n",
        encoding="utf-8",
    )
    (repo_path / "old_module.py").write_text(
        "def legacy_endpoint() -> str:\n"
        "    return 'legacy_v1'\n",
        encoding="utf-8",
    )
    _git(repo_path, "add", ".")
    _git(repo_path, "commit", "-m", "initial commit")
    return _git(repo_path, "rev-parse", "HEAD")


def _build_test_rag_system(
    *,
    work_dir: Path,
    url_to_local: dict[str, Path],
    redis_client=None,
    qdrant_client=None,
    collection_name: str = "test_v2_collection",
    retrieval_ttl_seconds: int = 1800,
    max_concurrent_index_jobs: int = 2,
) -> CodebaseRAGSystem:
    rag = CodebaseRAGSystem.__new__(CodebaseRAGSystem)
    rag.settings = Settings(
        app_env="test",
        aws_region="us-east-1",
        bedrock_model_id="test-model",
        cors_origins=("http://localhost:3000",),
        embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
        inference_mode="http",
        log_level="INFO",
        qdrant_api_key=None,
        qdrant_collection=collection_name,
        qdrant_timeout_seconds=10,
        qdrant_upsert_batch_size=8,
        qdrant_url="http://localhost:6333",
        repo_cache_dir=str(work_dir / "repo_cache"),
        rerank_batch_size=4,
        reranker_logits_mode="full_logits",
        reranker_model_id="Qwen/Qwen3-Reranker-0.6B",
        sagemaker_endpoint_name=None,
        session_ttl_minutes=120,
        max_concurrent_index_jobs=max_concurrent_index_jobs,
    )
    rag.repo_fetcher = _LocalGitRepoFetcher(str(work_dir / "repo_cache"), url_to_local)
    from src.code_parser import CodeParser
    from src.hybrid_search import HybridSearchEngine
    from src.vector_store import QdrantVectorStore

    rag.parser = CodeParser()
    rag.cache = RedisCache(
        client=redis_client if redis_client is not None else _FakeRedisClient(),
        retrieval_ttl_seconds=retrieval_ttl_seconds,
        query_embedding_ttl_seconds=retrieval_ttl_seconds,
    )
    rag.embedder = _CountingEmbedder(dim=8)
    rag.inference_client = None
    rag.vector_store = QdrantVectorStore(
        embedding_dim=8,
        client=qdrant_client if qdrant_client is not None else QdrantClient(location=":memory:"),
        collection_name=collection_name,
    )
    rag.hybrid_search = HybridSearchEngine(inference_client=_CountingReranker())
    rag.app_env = "test"
    rag.llm_provider = "bedrock"
    rag.llm_client = None
    rag.llm_model = "test-model"
    rag.session_ttl_minutes = 120
    rag.repo_lock = threading.RLock()
    rag.repositories = {}
    rag.repository_registry = {}
    rag.next_repo_id = 1
    rag.indexing_progress = {}
    rag.repo_chunks = {}
    rag._repo_path_indexes = {}
    rag.cancelled_repo_ids = set()
    rag.index_locks = {}
    rag._active_jobs = {}
    rag.jobs = {}
    rag._retrieval_executor = ThreadPoolExecutor(max_workers=2)
    rag._index_executor = ThreadPoolExecutor(max_workers=max_concurrent_index_jobs)
    return rag


class IncrementalIndexingAndCachingTests(unittest.TestCase):
    def test_legacy_repository_storage_key_snapshot_is_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin = work / "origin_repo"
            source_revision = _init_git_repo(origin)
            url = "https://github.com/example/sample-repo"
            rag = _build_test_rag_system(work_dir=work, url_to_local={url: origin})
            legacy_key = "github:example/sample-repo@main"
            try:
                # Seed a complete committed generation under the old ref-scoped
                # storage key, as written by pre-refactor versions.
                with patch.object(rag, "_build_repository_key", return_value=legacy_key):
                    old_repo = rag.create_or_reset_repository(url, "legacy-session")
                    rag.index_repository(old_repo.id)
                old_state = rag.get_repository_for_session(old_repo.id, "legacy-session")
                embedding_calls = rag.embedder.embed_batch_calls

                # A current request uses the canonical key first, discovers the
                # legacy snapshot fallback, and reuses that exact generation.
                reopened = rag.create_or_reset_repository(url, "current-session")
                current_state = rag.get_repository_for_session(
                    reopened.id, "current-session"
                )
                self.assertEqual(current_state["status"], "indexed")
                self.assertEqual(reopened.indexing_mode, "reused")
                self.assertEqual(reopened.repository_key, legacy_key)
                self.assertEqual(reopened.source_revision, source_revision)
                self.assertEqual(
                    reopened.cache_generation, old_state["cache_generation"]
                )
                self.assertEqual(rag.embedder.embed_batch_calls, embedding_calls)
            finally:
                rag.close()

    def test_full_reuse_incremental_add_modify_delete_rename_and_manifest_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin = work / "origin_repo"
            c1 = _init_git_repo(origin)
            url = "https://github.com/example/sample-repo"
            rag = _build_test_rag_system(work_dir=work, url_to_local={url: origin})
            try:
                # 1. First-time full indexing
                repo = rag.create_or_reset_repository(url, "sess-1")
                self.assertEqual(repo.status, "preparing")
                self.assertEqual(repo.indexing_mode, "full")
                rag.index_repository(repo.id)

                state1 = rag.get_repository_for_session(repo.id, "sess-1")
                self.assertEqual(state1["status"], "indexed")
                self.assertEqual(state1["source_revision"], c1)
                self.assertEqual(state1["file_count"], 3)
                initial_chunks = state1["chunk_count"]
                initial_embed_batches = rag.embedder.embed_batch_calls
                self.assertGreater(initial_chunks, 0)
                self.assertGreater(initial_embed_batches, 0)

                # 2. Reopening unchanged repository reuses index without cloning/embedding
                repo_reopen = rag.create_or_reset_repository(url, "sess-2")
                self.assertEqual(repo_reopen.status, "indexed")
                self.assertTrue(repo_reopen.cache_hit)
                self.assertEqual(repo_reopen.indexing_mode, "reused")
                self.assertEqual(rag.embedder.embed_batch_calls, initial_embed_batches)

                # 3. Add + modify + delete + rename -> incremental indexing
                (origin / "added_service.py").write_text(
                    "def new_billing_check(amount: int) -> bool:\n"
                    "    return amount > 0\n",
                    encoding="utf-8",
                )
                # Modify only authenticate_token; helper_unchanged stays identical
                (origin / "auth.py").write_text(
                    "def authenticate_token(token: str) -> bool:\n"
                    "    return token.startswith('v2_valid_')\n\n"
                    "def helper_unchanged() -> int:\n"
                    "    return 42\n",
                    encoding="utf-8",
                )
                _git(origin, "rm", "old_module.py")
                _git(origin, "mv", "router.py", "http_router.py")
                _git(origin, "add", ".")
                _git(origin, "commit", "-m", "add modify delete rename")
                c2 = _git(origin, "rev-parse", "HEAD")

                rag.embedder.embedded_batch_texts.clear()
                repo_inc = rag.create_or_reset_repository(url, "sess-1")
                self.assertEqual(repo_inc.status, "preparing")
                self.assertEqual(repo_inc.indexing_mode, "incremental")
                rag.index_repository(repo_inc.id)

                state2 = rag.get_repository_for_session(repo_inc.id, "sess-1")
                self.assertEqual(state2["status"], "indexed")
                self.assertEqual(state2["source_revision"], c2)
                self.assertEqual(state2["indexing_mode"], "incremental")

                paths = {c["file_path"] for c in rag.repo_chunks[repo_inc.id]}
                self.assertIn("added_service.py", paths)
                self.assertIn("http_router.py", paths)
                self.assertIn("auth.py", paths)
                self.assertNotIn("old_module.py", paths)
                self.assertNotIn("router.py", paths)

                # Verify helper_unchanged reused its embedding (was NOT re-embedded)
                embedded_joined = "\n".join(rag.embedder.embedded_batch_texts)
                self.assertIn("new_billing_check", embedded_joined)
                self.assertIn("v2_valid_", embedded_joined)
                self.assertIn("http_router.py", embedded_joined)
                self.assertNotIn("def helper_unchanged", embedded_joined)

                # Job recorded reuse counts
                job = rag.get_job_status(state2["job_id"])
                self.assertEqual(job["status"], "completed")
                self.assertGreater(job["chunks_reused"], 0)
                self.assertGreater(job["chunks_embedded"], 0)

                # 4. Fallback when git diff is unavailable -> file manifest still reuses unchanged files
                (origin / "extra.py").write_text(
                    "def extra_handler() -> str:\n    return 'extra'\n",
                    encoding="utf-8",
                )
                _git(origin, "add", ".")
                _git(origin, "commit", "-m", "add extra")
                c3 = _git(origin, "rev-parse", "HEAD")

                rag.embedder.embedded_batch_texts.clear()
                with patch.object(rag.repo_fetcher, "get_changed_files", return_value=None):
                    repo_manifest = rag.create_or_reset_repository(url, "sess-1")
                    rag.index_repository(repo_manifest.id)

                state3 = rag.get_repository_for_session(repo_manifest.id, "sess-1")
                self.assertEqual(state3["source_revision"], c3)
                job3 = rag.get_job_status(state3["job_id"])
                self.assertGreater(job3["chunks_reused"], 0)
                self.assertEqual(job3["files_parsed"], 1)
                self.assertEqual(job3["files_reused"], 3)
            finally:
                rag.close()

    def test_failed_update_preserves_prior_valid_index_and_concurrent_query_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin = work / "origin_repo"
            c1 = _init_git_repo(origin)
            url = "https://github.com/example/safe-repo"
            rag = _build_test_rag_system(work_dir=work, url_to_local={url: origin})
            try:
                repo1 = rag.create_or_reset_repository(url, "sess-reader")
                rag.index_repository(repo1.id)
                gen1 = rag.repositories[repo1.id].cache_generation

                # Push a new commit
                (origin / "new_feature.py").write_text(
                    "def feature_flag() -> bool:\n    return True\n",
                    encoding="utf-8",
                )
                _git(origin, "add", ".")
                _git(origin, "commit", "-m", "v2 commit")

                # Pause embedder mid-update so we can query the active generation concurrently
                rag.embedder.batch_started_event = threading.Event()
                rag.embedder.batch_release_event = threading.Event()
                repo2 = rag.create_or_reset_repository(url, "sess-writer")
                rag.submit_indexing_job(repo2.id)
                self.assertTrue(rag.embedder.batch_started_event.wait(timeout=5.0))

                # Concurrent query on sess-reader must still see gen1 cleanly without new_feature.py
                res_during = rag.answer_question(
                    repo_id=repo1.id,
                    session_key="sess-reader",
                    question="Where is authenticate_token implemented?",
                    retrieval_only=True,
                )
                self.assertTrue(res_during["sources"])
                self.assertTrue(
                    all(s["file_path"] != "new_feature.py" for s in res_during["sources"])
                )

                # Fail the staged update
                rag.embedder.fail_on_batch = True
                rag.embedder.batch_release_event.set()
                active_job_id = repo2.job_id
                for _ in range(50):
                    job = rag.get_job_status(active_job_id)
                    if job and job["status"] == "failed":
                        break
                    time.sleep(0.05)

                job = rag.get_job_status(active_job_id)
                self.assertEqual(job["status"], "failed")
                self.assertTrue(job["preserved_prior_index"])

                # Previous generation in Qdrant and in memory remains active and queryable
                summary = rag.vector_store.get_repository_index_summary(
                    rag.repositories[repo1.id].repository_key
                )
                self.assertEqual(summary["cache_generation"], gen1)
                self.assertEqual(summary["source_revision"], c1)
                res_after = rag.answer_question(
                    repo_id=repo1.id,
                    session_key="sess-reader",
                    question="Where is authenticate_token implemented?",
                    retrieval_only=True,
                )
                self.assertTrue(res_after["sources"])
            finally:
                rag.close()

    def test_concurrent_index_requests_are_deduplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin = work / "origin_repo"
            _init_git_repo(origin)
            url = "https://github.com/example/concurrent-repo"
            rag = _build_test_rag_system(work_dir=work, url_to_local={url: origin})
            try:
                rag.embedder.batch_started_event = threading.Event()
                rag.embedder.batch_release_event = threading.Event()

                r1 = rag.create_or_reset_repository(url, "sess-a")
                j1 = rag.submit_indexing_job(r1.id)
                self.assertTrue(rag.embedder.batch_started_event.wait(timeout=5.0))

                r2 = rag.create_or_reset_repository(url, "sess-b")
                j2 = rag.submit_indexing_job(r2.id)
                self.assertEqual(r2.job_id, r1.job_id)
                self.assertEqual(j2["job_id"], j1["job_id"])

                rag.embedder.batch_release_event.set()
                for _ in range(50):
                    if (
                        rag.get_repository_for_session(r1.id, "sess-a")["status"] == "indexed"
                        and rag.get_repository_for_session(r2.id, "sess-b")["status"] == "indexed"
                    ):
                        break
                    time.sleep(0.05)

                self.assertEqual(
                    rag.get_repository_for_session(r1.id, "sess-a")["status"], "indexed"
                )
                self.assertEqual(
                    rag.get_repository_for_session(r2.id, "sess-b")["status"], "indexed"
                )
                # Only one full indexing embedding pass occurred
                self.assertEqual(rag.embedder.embed_batch_calls, 1)
            finally:
                rag.close()

    def test_caching_hits_misses_embedding_reuse_ttl_config_isolation_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin1 = work / "repo_one"
            origin2 = work / "repo_two"
            _init_git_repo(origin1)
            _init_git_repo(origin2)
            (origin2 / "auth.py").write_text(
                "def authenticate_token(token: str) -> bool:\n"
                "    return token == 'repo2_secret'\n",
                encoding="utf-8",
            )
            _git(origin2, "add", ".")
            _git(origin2, "commit", "-m", "repo2 custom auth")

            url1 = "https://github.com/example/repo-one"
            url2 = "https://github.com/example/repo-two"
            fake_redis = _FakeRedisClient()
            rag = _build_test_rag_system(
                work_dir=work,
                url_to_local={url1: origin1, url2: origin2},
                redis_client=fake_redis,
                retrieval_ttl_seconds=1,
            )
            try:
                r1 = rag.create_or_reset_repository(url1, "s1")
                rag.index_repository(r1.id)
                r2 = rag.create_or_reset_repository(url2, "s1")
                rag.index_repository(r2.id)

                # 1. Miss on first query
                q = "Where is authenticate_token implemented?"
                ans1 = rag.answer_question(r1.id, "s1", q, retrieval_only=True)
                self.assertEqual(rag.embedder.embed_text_calls, 1)
                self.assertEqual(rag.hybrid_search.inference_client.rerank_calls, 1)

                # 2. Hit on repeated query -> avoids embedding, Qdrant, BM25, reranking
                with patch.object(
                    rag.vector_store,
                    "search",
                    side_effect=AssertionError("Qdrant should not be called on retrieval cache hit"),
                ):
                    ans2 = rag.answer_question(r1.id, "s1", q, retrieval_only=True)
                self.assertEqual(rag.embedder.embed_text_calls, 1)
                self.assertEqual(rag.hybrid_search.inference_client.rerank_calls, 1)
                self.assertEqual(
                    [(s["file_path"], s["line_start"], s["line_end"]) for s in ans1["sources"]],
                    [(s["file_path"], s["line_start"], s["line_end"]) for s in ans2["sources"]],
                )

                # 3. Repository isolation + query embedding reuse:
                # Same question on repo2 misses retrieval cache, but REUSES cached query embedding!
                ans_r2 = rag.answer_question(r2.id, "s1", q, retrieval_only=True)
                self.assertEqual(rag.embedder.embed_text_calls, 1)  # query embedding cache hit!
                self.assertEqual(rag.hybrid_search.inference_client.rerank_calls, 2)
                self.assertIn("repo2_secret", ans_r2["sources"][0]["content"])

                # 4. Conversation context isolation
                rag.answer_question(
                    r1.id,
                    "s1",
                    q,
                    history=[{"role": "user", "content": "Looking at legacy endpoints"}],
                    retrieval_only=True,
                )
                self.assertEqual(rag.hybrid_search.inference_client.rerank_calls, 3)

                # 5. Retrieval configuration change invalidates retrieval cache
                with patch.dict(os.environ, {"RAG_SEARCH_MULTIPLIER": "6"}):
                    rag.answer_question(r1.id, "s1", q, retrieval_only=True)
                self.assertEqual(rag.hybrid_search.inference_client.rerank_calls, 4)

                # 6. Cache expiration (TTL=1s)
                time.sleep(1.1)
                rag.answer_question(r1.id, "s1", q, retrieval_only=True)
                self.assertEqual(rag.embedder.embed_text_calls, 2)
                self.assertEqual(rag.hybrid_search.inference_client.rerank_calls, 5)

                # 7. Commit change invalidates old retrieval cache
                (origin1 / "auth.py").write_text(
                    "def authenticate_token(token: str) -> bool:\n"
                    "    return token.startswith('brand_new_prefix_')\n",
                    encoding="utf-8",
                )
                _git(origin1, "add", ".")
                _git(origin1, "commit", "-m", "update auth prefix")
                r1_updated = rag.create_or_reset_repository(url1, "s1")
                rag.index_repository(r1_updated.id)
                ans_updated = rag.answer_question(r1_updated.id, "s1", q, retrieval_only=True)
                self.assertTrue(
                    any("brand_new_prefix_" in s["content"] for s in ans_updated["sources"])
                )

                # 8. Redis unavailable -> graceful fallback to uncached retrieval
                fake_redis.fail_mode = True
                ans_fallback = rag.answer_question(r1_updated.id, "s1", q, retrieval_only=True)
                self.assertTrue(ans_fallback["sources"])
                metrics = rag.get_cache_metrics()
                self.assertGreater(metrics["namespaces"]["retrieval"]["errors"], 0)
            finally:
                rag.close()

    def test_expired_redis_job_is_recovered_on_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin = work / "origin_repo"
            _init_git_repo(origin)
            url = "https://github.com/example/restart-repo"
            shared_redis = _FakeRedisClient()

            # Simulate an abandoned owner before worker startup.
            rag_old = _build_test_rag_system(
                work_dir=work,
                url_to_local={url: origin},
                redis_client=shared_redis,
            )
            old_repo = rag_old.create_or_reset_repository(url, "sess-old")
            identity = {
                "repository_key": old_repo.repository_key,
                "source_revision": old_repo.source_revision,
                "index_config_signature": rag_old._index_config_signature(),
                "reindex_requested": False,
            }
            _, abandoned = rag_old.cache.create_or_join_indexing_job(identity, {
                "job_id": "stale-job-1", "owner_token": "dead-owner",
                "repository_key": old_repo.repository_key,
                "source_revision": old_repo.source_revision,
                "index_config_signature": identity["index_config_signature"],
                "status": "queued", "session_hashes": [],
            }, ownership_ttl_seconds=1)
            rag_old.close()
            time.sleep(1.05)

            rag_new = _build_test_rag_system(
                work_dir=work,
                url_to_local={url: origin},
                redis_client=shared_redis,
            )
            try:
                repo = rag_new.create_or_reset_repository(url, "sess-new")
                self.assertEqual(repo.status, "preparing")
                job = rag_new.submit_indexing_job(repo.id)
                self.assertNotEqual(job["job_id"], "stale-job-1")
                active = next(iter(rag_new._active_jobs.values()))
                active["future"].result(timeout=10)
                self.assertEqual(
                    rag_new.get_repository_for_session(repo.id, "sess-new")["status"],
                    "indexed",
                )
            finally:
                rag_new.close()

    def test_api_async_indexing_acknowledgement_and_job_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin = work / "origin_repo"
            _init_git_repo(origin)
            url = "https://github.com/example/api-repo"
            rag = _build_test_rag_system(work_dir=work, url_to_local={url: origin})
            rag.app_env = "local"
            app = server_app.app
            prev_rag = getattr(app.state, "rag_system", None)
            prev_ready = getattr(app.state, "ready", False)
            app.state.rag_system = rag
            app.state.ready = True

            async def run_flow():
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://test",
                ) as client:
                    resp = await client.post(
                        "/api/repos/index",
                        json={"github_url": url, "reindex": False},
                        headers={"X-Session-Id": "session-api-1"},
                    )
                    self.assertEqual(resp.status_code, 200)
                    body = resp.json()
                    self.assertTrue(body["success"])
                    self.assertIn("job", body)
                    job_id = body["job"]["job_id"]

                    for _ in range(50):
                        job_resp = await client.get(
                            f"/api/jobs/{job_id}",
                            headers={"X-Session-Id": "session-api-1"},
                        )
                        self.assertEqual(job_resp.status_code, 200)
                        if job_resp.json()["status"] == "completed":
                            break
                        import asyncio

                        await asyncio.sleep(0.05)
                    self.assertEqual(job_resp.json()["status"], "completed")

                    metrics_resp = await client.get("/api/metrics/cache")
                    self.assertEqual(metrics_resp.status_code, 200)
                    self.assertTrue(metrics_resp.json()["enabled"])

            import asyncio

            try:
                asyncio.run(run_flow())
            finally:
                app.state.rag_system = prev_rag
                app.state.ready = prev_ready
                rag.close()


class LiveRedisIntegrationTests(unittest.TestCase):
    """Verify real localhost Docker Redis behavior including unavailability and restart."""

    def test_rediss_url_enforces_tls_verification_auth_and_pooling(self):
        cache = RedisCache(
            redis_url="rediss://default:supersecret@redis.cloud.example:16379/0",
            connect_timeout_seconds=1.5,
            operation_timeout_seconds=2.0,
            max_connections=24,
        )
        try:
            pool_kwargs = cache._client.connection_pool.connection_kwargs
            self.assertEqual(
                cache._client.connection_pool.connection_class,
                redis.connection.SSLConnection,
            )
            self.assertEqual(cache._client.connection_pool.max_connections, 24)
            self.assertEqual(pool_kwargs["username"], "default")
            self.assertEqual(pool_kwargs["password"], "supersecret")
            self.assertEqual(pool_kwargs["ssl_cert_reqs"], "required")
            self.assertTrue(pool_kwargs["ssl_check_hostname"])
            self.assertEqual(pool_kwargs["socket_connect_timeout"], 1.5)
            self.assertEqual(pool_kwargs["socket_timeout"], 2.0)
            metrics_json = str(cache.get_metrics())
            self.assertNotIn("supersecret", metrics_json)
        finally:
            cache.close()

    def test_real_redis_caching_and_unavailability_recovery(self):
        redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
        probe = redis.Redis.from_url(redis_url, socket_connect_timeout=0.5, socket_timeout=0.5)
        try:
            probe.ping()
        except Exception:
            self.skipTest("Local Redis server not reachable in this environment")
        finally:
            probe.close()

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin = work / "origin_repo"
            _init_git_repo(origin)
            url = "https://github.com/example/live-redis-repo"

            live_client = redis.Redis.from_url(
                redis_url,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
                decode_responses=False,
            )
            rag = _build_test_rag_system(
                work_dir=work,
                url_to_local={url: origin},
                redis_client=live_client,
            )
            rag.cache.namespace = f"cc:test:{os.getpid()}:{int(time.time())}"
            try:
                repo = rag.create_or_reset_repository(url, "sess-live")
                rag.index_repository(repo.id)
                self.assertIsNotNone(rag.cache.get_repo_metadata(repo.repository_key))

                q = "Where is route_request defined?"
                rag.answer_question(repo.id, "sess-live", q, retrieval_only=True)
                rag.answer_question(repo.id, "sess-live", q, retrieval_only=True)
                metrics = rag.get_cache_metrics()
                self.assertEqual(metrics["namespaces"]["retrieval"]["hits"], 1)
                self.assertEqual(metrics["namespaces"]["retrieval"]["misses"], 1)

                # Simulate Redis restart / flush: temporary session expires explicitly,
                # and explicit repository reconnection recovers cleanly and re-populates cache
                from src.rag_system import SessionExpiredError

                live_client.flushdb()
                with self.assertRaises(SessionExpiredError):
                    rag.answer_question(repo.id, "sess-live", q, retrieval_only=True)
                repo = rag.create_or_reset_repository(url, "sess-live")
                res_post_flush = rag.answer_question(repo.id, "sess-live", q, retrieval_only=True)
                self.assertTrue(res_post_flush["sources"])
                metrics_after = rag.get_cache_metrics()
                self.assertEqual(metrics_after["namespaces"]["retrieval"]["misses"], 2)
            finally:
                rag.close()

    def test_unreachable_redis_port_falls_back_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin = work / "origin_repo"
            _init_git_repo(origin)
            url = "https://github.com/example/down-redis-repo"

            down_client = redis.Redis.from_url(
                "redis://127.0.0.1:6399/0",
                socket_connect_timeout=0.2,
                socket_timeout=0.2,
                decode_responses=False,
            )
            rag = _build_test_rag_system(
                work_dir=work,
                url_to_local={url: origin},
                redis_client=down_client,
            )
            try:
                repo = rag.create_or_reset_repository(url, "sess-down")
                rag.index_repository(repo.id)
                res = rag.answer_question(
                    repo.id,
                    "sess-down",
                    "Where is authenticate_token implemented?",
                    retrieval_only=True,
                )
                self.assertTrue(res["sources"])
                self.assertGreater(rag.get_cache_metrics()["namespaces"]["retrieval"]["errors"], 0)
            finally:
                rag.close()


if __name__ == "__main__":
    unittest.main()
