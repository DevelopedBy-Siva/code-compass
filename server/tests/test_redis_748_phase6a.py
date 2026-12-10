"""Targeted Phase 6A validation against an isolated real Redis 7.4.8 instance.

Uses Docker `redis:7.4.8-alpine` configured identically to production EC2 Redis
(maxmemory=256mb, allkeys-lru, no save/AOF persistence) on an ephemeral port, or skips cleanly
if Docker / Redis 7.4.8 is unavailable in the current runner.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace as dc_replace
from pathlib import Path

import redis

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from src.config import Settings  # noqa: E402
from src.rag_system import CodebaseRAGSystem, SessionExpiredError  # noqa: E402
from src.redis_cache import RedisCache, RedisUnavailableError  # noqa: E402
from tests.local_distributed_emulators import (  # noqa: E402
    LocalInferenceServer,
    LocalQdrantServer,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _docker_available_with_redis_748() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        info = subprocess.run(["docker", "info"], capture_output=True, timeout=5)
        if info.returncode != 0:
            return False
        img = subprocess.run(
            ["docker", "image", "inspect", "redis:7.4.8-alpine"],
            capture_output=True,
            timeout=5,
        )
        return img.returncode == 0
    except Exception:
        return False


class TestRealRedis748Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not _docker_available_with_redis_748():
            raise unittest.SkipTest("Docker with redis:7.4.8-alpine is not available")
        cls.port = _free_port()
        cls.container_name = f"cc-phase6a-redis748-{cls.port}"
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                cls.container_name,
                "-p",
                f"127.0.0.1:{cls.port}:6379",
                "redis:7.4.8-alpine",
                "redis-server",
                "--maxmemory",
                "256mb",
                "--maxmemory-policy",
                "allkeys-lru",
                "--save",
                "",
                "--appendonly",
                "no",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cls.redis_url = f"redis://127.0.0.1:{cls.port}/0"
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                client = redis.Redis.from_url(cls.redis_url, decode_responses=False)
                if client.ping():
                    info = client.info("server")
                    cls.redis_version = str(info.get("redis_version", ""))
                    client.close()
                    return
            except Exception:
                pass
            time.sleep(0.1)
        raise TimeoutError("Timed out waiting for Redis 7.4.8 container")

    @classmethod
    def tearDownClass(cls) -> None:
        subprocess.run(["docker", "rm", "-f", cls.container_name], capture_output=True)

    def test_01_redis_748_cas_ttls_leases_rate_limits_eviction_and_outage(self) -> None:
        self.assertTrue(self.redis_version.startswith("7.4."), self.redis_version)
        rc_a = RedisCache(
            redis_url=self.redis_url,
            key_prefix="cc:p6a",
            session_ttl_seconds=3600,
            session_max_lifetime_seconds=86400,
            conversation_max_turns=10,
            conversation_max_chars=24000,
        )
        rc_b = RedisCache(
            redis_url=self.redis_url,
            key_prefix="cc:p6a",
            session_ttl_seconds=3600,
            session_max_lifetime_seconds=86400,
            conversation_max_turns=10,
            conversation_max_chars=24000,
        )
        self.addCleanup(rc_a.close)
        self.addCleanup(rc_b.close)

        # 1. WATCH/MULTI/EXEC CAS session mutation & session isolation
        sid_1 = "1" * 64
        sid_2 = "2" * 64
        rc_a.mutate_session(sid_1, lambda cur, now: {**(cur or {}), "active_repo_id": 101})
        rc_b.mutate_session(sid_2, lambda cur, now: {**(cur or {}), "active_repo_id": 202})
        self.assertEqual(rc_b.get_session(sid_1)["active_repo_id"], 101)
        self.assertEqual(rc_a.get_session(sid_2)["active_repo_id"], 202)

        # 2. Concurrent finalized conversation updates + idempotency + 10-turn bound
        def _worker(idx: int) -> None:
            client = rc_a if idx % 2 == 0 else rc_b
            client.append_conversation_turn(
                sid_1,
                101,
                request_id=f"req-{idx}",
                user_text=f"Question {idx}",
                assistant_text=f"Answer {idx}",
                repository_key="owner/repo@main",
                branch="main",
                source_revision="deadbeef" * 5,
                cache_generation="gen-1",
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_worker, range(14)))
        # Duplicate retry must not add a second turn
        _worker(7)

        conv = rc_b.get_conversation(sid_1, 101, touch=True)
        self.assertIsNotNone(conv)
        self.assertEqual(len(conv["turns"]), 10)
        self.assertEqual(len(conv["processed_request_ids"]), 14)

        # 3. Sliding TTL and absolute 86400s hard cap clamp
        short_sid = "3" * 64
        rc_a.mutate_session(
            short_sid,
            lambda cur, now: {**(cur or {}), "hard_expires_at": int(now) + 90},
        )
        ttl_remaining = rc_a._client.ttl(rc_a._session_key(short_sid))  # type: ignore[union-attr]
        self.assertGreater(ttl_remaining, 0)
        self.assertLessEqual(ttl_remaining, 90)

        # 4. Lua indexing lease acquire/renew/release fencing
        self.assertTrue(rc_a.acquire_indexing_lease("owner/repo", "tok-a", ttl_seconds=45))
        self.assertFalse(rc_b.acquire_indexing_lease("owner/repo", "tok-b", ttl_seconds=45))
        self.assertEqual(rc_b.get_indexing_lease_owner("owner/repo"), "tok-a")
        self.assertFalse(rc_b.renew_indexing_lease("owner/repo", "tok-b", ttl_seconds=45))
        self.assertTrue(rc_a.renew_indexing_lease("owner/repo", "tok-a", ttl_seconds=60))
        rc_b.release_indexing_lease("owner/repo", "tok-b")
        self.assertEqual(rc_a.get_indexing_lease_owner("owner/repo"), "tok-a")
        rc_a.release_indexing_lease("owner/repo", "tok-a")
        self.assertIsNone(rc_b.get_indexing_lease_owner("owner/repo"))

        # 5. Atomic shared Lua sliding-window rate limit across two clients
        allowed = [
            (rc_a if i % 2 == 0 else rc_b).check_rate_limit("query", "rl-user", 5)
            for i in range(6)
        ]
        self.assertEqual(allowed.count(("ok", True)), 5, allowed)
        self.assertEqual(allowed[-1], ("ok", False), allowed)

        # 6. Simulated eviction & container restart recovery
        rc_a._client.flushdb()  # type: ignore[union-attr]
        self.assertIsNone(rc_b.get_session(sid_1))

        # 7. Real Redis outage (docker pause) -> state ops raise RedisUnavailableError, perf cache fails open
        subprocess.run(["docker", "pause", self.container_name], check=True, capture_output=True)
        try:
            rc_short = RedisCache(
                redis_url=self.redis_url,
                key_prefix="cc:p6a",
                connect_timeout_seconds=0.3,
                operation_timeout_seconds=0.3,
            )
            self.addCleanup(rc_short.close)
            self.assertIsNone(rc_short.get_query_embedding("k", expected_dim=8))
            self.assertEqual(rc_short.check_rate_limit("query", "u", 5), ("unavailable", False))
            with self.assertRaises(RedisUnavailableError):
                rc_short.get_session(sid_1)
        finally:
            subprocess.run(["docker", "unpause", self.container_name], check=True, capture_output=True)
        # Recovered after unpause
        self.assertTrue(rc_a.ping())

    def test_02_qdrant_publication_correctness_when_redis_coordination_disappears(self) -> None:
        qdrant = LocalQdrantServer()
        inf = LocalInferenceServer(dim=64)
        tmp = Path(tempfile.mkdtemp(prefix="cc_p6a_r748_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        self.addCleanup(inf.close)
        self.addCleanup(qdrant.close)

        base = Settings.from_env(require_external_services=False)
        rag = CodebaseRAGSystem(
            settings=dc_replace(
                base,
                app_env="test",
                inference_mode="http",
                inference_service_url=inf.url,
                qdrant_url=qdrant.url,
                qdrant_collection="phase6a_redis748_qdrant",
                redis_url=self.redis_url,
                redis_key_prefix="cc:p6a:q",
                qdrant_auto_cleanup_enabled=False,
                repo_cache_dir=str(tmp / "repos"),
            )
        )
        self.addCleanup(rag.close)

        work = tmp / "work"
        bare = tmp / "phase6aorg" / "repo.git"
        work.mkdir(parents=True)
        bare.parent.mkdir(parents=True)
        git_env = {
            **dict(__import__("os").environ),
            "GIT_AUTHOR_NAME": "T",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "T",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        }
        subprocess.run(["git", "init", "-b", "main"], cwd=work, env=git_env, check=True, capture_output=True)
        (work / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=work, env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=work, env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "clone", "--bare", str(work), str(bare)], cwd=tmp, env=git_env, check=True, capture_output=True)

        old_cfg = {k: __import__("os").environ.get(k) for k in ("GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0")}
        __import__("os").environ["GIT_CONFIG_COUNT"] = "1"
        __import__("os").environ["GIT_CONFIG_KEY_0"] = f"url.{tmp}/.insteadOf"
        __import__("os").environ["GIT_CONFIG_VALUE_0"] = "https://github.com/"
        try:
            repo = rag.create_or_reset_repository("https://github.com/phase6aorg/repo", "a" * 64)
            rag.index_repository(repo.id)
            summary_before = rag.vector_store.get_repository_index_summary(repo.repository_key)
            self.assertIsNotNone(summary_before)

            # Wipe Redis coordination + session keys completely -> Qdrant committed snapshot remains intact!
            rag.cache._client.flushdb()  # type: ignore[union-attr]
            with self.assertRaises(SessionExpiredError):
                rag.answer_question(repo.id, "a" * 64, "Where is hello?", retrieval_only=True)

            # Reconnect with a fresh session -> restores from Qdrant cleanly without corruption!
            repo2 = rag.create_or_reset_repository("https://github.com/phase6aorg/repo", "b" * 64)
            self.assertEqual(repo2.cache_generation, summary_before["cache_generation"])
            ans = rag.answer_question(repo2.id, "b" * 64, "Where is hello?", retrieval_only=True)
            self.assertTrue(ans["sources"])
        finally:
            for k, v in old_cfg.items():
                if v is None:
                    __import__("os").environ.pop(k, None)
                else:
                    __import__("os").environ[k] = v


if __name__ == "__main__":
    unittest.main()
