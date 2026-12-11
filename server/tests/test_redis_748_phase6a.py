"""Targeted Phase 6A validation against an isolated real Redis 7.4.8 instance.

Uses Docker `redis:7.4.8-alpine` configured identically to production EC2 Redis
(maxmemory=256mb, allkeys-lru, no save/AOF persistence) on an ephemeral port, or skips cleanly
if Docker / Redis 7.4.8 is unavailable in the current runner.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import multiprocessing
import os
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
    LocalS3Server,
)
from tests.test_distributed_phase5 import _ReplicaProcess  # noqa: E402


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


def _reserve_job_process(redis_url: str, identity: dict, job_id: str, session_hash: str, barrier, output) -> None:
    client = RedisCache(redis_url=redis_url, key_prefix="cc:p6c:process")
    try:
        barrier.wait(timeout=10)
        payload = {
            "job_id": job_id,
            "repository_key": identity["repository_key"],
            "owner_token": f"owner-{job_id}",
            "session_hashes": [session_hash],
            "status": "queued",
            "source_revision": identity["source_revision"],
            "target_revision": identity["source_revision"],
            "index_config_signature": identity["index_config_signature"],
        }
        owner, shared = client.create_or_join_indexing_job(identity, payload)
        output.put((owner, shared["job_id"]))
    finally:
        client.close()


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

        # 4. One job record owns status and its expiration token fences all mutations.
        identity = {"repository_key": "owner/repo", "source_revision": "a" * 40,
                    "index_config_signature": "cfg", "reindex_requested": True}
        owner, job = rc_a.create_or_join_indexing_job(identity, {
            "job_id": "owned-job", "repository_key": "owner/repo", "source_revision": "a" * 40,
            "index_config_signature": "cfg", "owner_token": "tok-a", "status": "queued",
        }, ownership_ttl_seconds=45)
        self.assertTrue(owner)
        joiner, shared = rc_b.create_or_join_indexing_job(identity, {
            "job_id": "wrong-job", "repository_key": "owner/repo", "source_revision": "a" * 40,
            "index_config_signature": "cfg", "owner_token": "tok-b", "status": "queued",
        }, ownership_ttl_seconds=45)
        self.assertFalse(joiner)
        self.assertEqual(shared["job_id"], "owned-job")
        self.assertIsNone(rc_b.mutate_owned_indexing_job("owned-job", "tok-b", {"status": "failed"}))
        queued_expiry = float(shared["owner_expires_at"])
        queued_renewed = rc_a.mutate_owned_indexing_job(
            "owned-job", "tok-a", {"progress": 1}, renew_seconds=60
        )
        self.assertIsNotNone(queued_renewed)
        self.assertEqual(queued_renewed["status"], "queued")
        self.assertGreater(float(queued_renewed["owner_expires_at"]), queued_expiry)
        indexing_renewed = rc_a.mutate_owned_indexing_job(
            "owned-job", "tok-a", {"status": "indexing", "progress": 2}, renew_seconds=90
        )
        self.assertIsNotNone(indexing_renewed)
        self.assertGreater(
            float(indexing_renewed["owner_expires_at"]),
            float(queued_renewed["owner_expires_at"]),
        )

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

    def test_03_atomic_job_reservation_across_independent_processes(self) -> None:
        self.assertTrue(self.redis_version.startswith("7.4."), self.redis_version)
        ctx = multiprocessing.get_context("spawn")
        for count in (2, 8):
            identity = {
                "repository_key": f"github:owner/repo-{count}@main",
                "source_revision": "a" * 40,
                "index_config_signature": "config-v1",
                "reindex_requested": False,
                "barrier_run": f"{time.time_ns()}-{count}",
            }
            barrier = ctx.Barrier(count)
            output = ctx.Queue()
            processes = [
                ctx.Process(
                    target=_reserve_job_process,
                    args=(self.redis_url, identity, f"candidate-{count}-{i}", f"session-{i}", barrier, output),
                )
                for i in range(count)
            ]
            for process in processes:
                process.start()
            results = [output.get(timeout=20) for _ in processes]
            for process in processes:
                process.join(timeout=20)
                self.assertEqual(process.exitcode, 0)
            self.assertEqual(sum(1 for owner, _ in results if owner), 1, results)
            self.assertEqual(len({job_id for _, job_id in results}), 1, results)

            shared = RedisCache(redis_url=self.redis_url, key_prefix="cc:p6c:process")
            try:
                persisted = shared.get_indexing_job_by_id(results[0][1])
                self.assertIsNotNone(persisted)
                self.assertEqual(len(persisted.get("session_hashes", [])), count)
                self.assertEqual(sum(1 for owner, _ in results if owner), 1)
                shared.mutate_owned_indexing_job(
                    results[0][1], persisted["owner_token"],
                    {"status": "completed", "phase": "completed", "cache_generation": "gen-1"},
                )
                completed = shared.get_indexing_job_by_id(results[0][1])
                self.assertEqual(completed["status"], "completed")
                self.assertEqual(len(completed.get("session_hashes", [])), count)
                new_owner, new_job = shared.create_or_join_indexing_job(
                    identity, {"job_id": f"after-completion-{count}", "owner_token": "new-owner",
                              "source_revision": identity["source_revision"],
                              "index_config_signature": identity["index_config_signature"],
                              "status": "queued", "session_hashes": []},
                )
                self.assertTrue(new_owner)
                self.assertEqual(new_job["job_id"], f"after-completion-{count}")
            finally:
                shared.close()

        independent = RedisCache(redis_url=self.redis_url, key_prefix="cc:p6c:process")
        try:
            base = {
                "repository_key": "github:owner/repo@main",
                "source_revision": "b" * 40,
                "index_config_signature": "config-v1",
                "reindex_requested": False,
            }
            for suffix, change in (
                ("revision", {"source_revision": "c" * 40}),
                ("repo", {"repository_key": "github:owner/other@main"}),
                ("configuration", {"index_config_signature": "config-v2"}),
            ):
                identity = {**base, **change, "case": suffix}
                owner, job = independent.create_or_join_indexing_job(
                    identity, {"job_id": f"independent-{suffix}", "owner_token": "owner",
                              "source_revision": identity["source_revision"],
                              "index_config_signature": identity["index_config_signature"],
                              "status": "queued", "session_hashes": []},
                )
                self.assertTrue(owner)
                self.assertEqual(job["job_id"], f"independent-{suffix}")
        finally:
            independent.close()

        short = RedisCache(
            redis_url=self.redis_url,
            key_prefix=f"cc:p6c:abandoned:{time.time_ns()}",
            job_ttl_seconds=10,
        )
        try:
            identity = {
                "repository_key": "github:owner/abandoned@main",
                "source_revision": "d" * 40,
                "index_config_signature": "config-v1",
                "reindex_requested": False,
            }
            owner, first = short.create_or_join_indexing_job(
                identity, {"job_id": "abandoned-first", "owner_token": "old-owner",
                           "source_revision": identity["source_revision"],
                           "index_config_signature": identity["index_config_signature"],
                           "status": "queued", "session_hashes": []}, ownership_ttl_seconds=1,
            )
            self.assertTrue(owner)
            time.sleep(1.1)
            recovered_owner, recovered = short.create_or_join_indexing_job(
                identity, {"job_id": "abandoned-recovered", "owner_token": "new-owner",
                           "source_revision": identity["source_revision"],
                           "index_config_signature": identity["index_config_signature"],
                           "status": "queued", "session_hashes": []}, ownership_ttl_seconds=30,
            )
            self.assertTrue(recovered_owner)
            self.assertEqual(recovered["job_id"], "abandoned-recovered")
            self.assertIsNone(short.mutate_owned_indexing_job("abandoned-first", "old-owner", {"status": "completed"}))
        finally:
            short.close()

    def test_04_two_api_processes_share_one_embedding_execution(self) -> None:
        """Exercise the actual HTTP job path through independent apps and Redis 7.4.8."""
        import httpx

        inference = LocalInferenceServer(dim=64)
        qdrant = LocalQdrantServer()
        s3 = LocalS3Server()
        tmp = Path(tempfile.mkdtemp(prefix="cc_p6c_two_processes_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        self.addCleanup(inference.close)
        self.addCleanup(qdrant.close)
        self.addCleanup(s3.close)

        work = tmp / "work"
        bare = tmp / "phase6corg" / "repo.git"
        work.mkdir(parents=True)
        bare.parent.mkdir(parents=True)
        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "T",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "T",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        }
        subprocess.run(["git", "init", "-b", "main"], cwd=work, env=git_env, check=True, capture_output=True)
        (work / "app.py").write_text(
            "def shared_work():\n    return 'deduplicated'\n", encoding="utf-8"
        )
        subprocess.run(["git", "add", "."], cwd=work, env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=work, env=git_env, check=True, capture_output=True)
        source_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=work, check=True, capture_output=True, text=True
        ).stdout.strip()
        subprocess.run(["git", "tag", "-a", "v1.0", "-m", "annotated fixture"], cwd=work, env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "clone", "--bare", str(work), str(bare)], cwd=tmp, env=git_env, check=True, capture_output=True)

        prefix = f"cc:p6c:http:{time.time_ns()}"
        collection = f"p6c_atomic_{time.time_ns()}"
        proxy_secret = "phase6c-corrective-test-secret"
        start_gate = tmp / "owner-start-gate"
        replicas = []
        try:
            for index in range(2):
                replica_root = tmp / f"replica-{index}"
                replica_root.mkdir()
                env = {
                    **os.environ,
                    "APP_ENV": "test",
                    "LOG_LEVEL": "INFO",
                    "INFERENCE_MODE": "http",
                    "INFERENCE_SERVICE_URL": inference.url,
                    "PROXY_SHARED_SECRET": proxy_secret,
                    "REDIS_URL": self.redis_url,
                    "REDIS_KEY_PREFIX": prefix,
                    "QDRANT_URL": qdrant.url,
                    "QDRANT_COLLECTION": collection,
                    "S3_INDEX_ARTIFACTS_ENABLED": "true",
                    "S3_INDEX_BUCKET": "phase6d-artifacts",
                    "S3_ENDPOINT_URL": s3.url,
                    "REPO_CACHE_DIR": str(replica_root / "repos"),
                    "INDEXING_TEST_OWNER_START_GATE_FILE": str(start_gate),
                    "AWS_ACCESS_KEY_ID": "test",
                    "AWS_SECRET_ACCESS_KEY": "test",
                    "AWS_DEFAULT_REGION": "us-east-2",
                    "GIT_CONFIG_COUNT": "1",
                    "GIT_CONFIG_KEY_0": f"url.{tmp}/.insteadOf",
                    "GIT_CONFIG_VALUE_0": "https://github.com/",
                }
                replica = _ReplicaProcess(
                    replica_id=f"p6c-{index}",
                    port=_free_port(),
                    env=env,
                    log_path=tmp / f"replica-{index}.log",
                )
                replicas.append(replica)
                replica.wait_ready()

            repo_url = "https://github.com/phase6corg/repo/tree/v1.0"
            commit_url = f"https://github.com/phase6corg/repo/tree/{source_commit}"

            def submit(index: int, source_url: str = repo_url):
                session = f"phase6c-session-{index}"
                response = httpx.post(
                    f"{replicas[index].base_url}/api/repos/index",
                    headers={
                        "X-Session-Id": session,
                        "X-Proxy-Secret": proxy_secret,
                    },
                    json={"github_url": source_url, "reindex": False},
                    timeout=20,
                )
                return response, session

            with ThreadPoolExecutor(max_workers=1) as pool:
                owner_future = pool.submit(submit, 0)
                entered = Path(f"{start_gate}.entered")
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and not entered.exists():
                    time.sleep(0.01)
                self.assertTrue(entered.exists(), "Reservation owner did not reach worker-start gate")
                owner_state = RedisCache(redis_url=self.redis_url, key_prefix=prefix)
                self.addCleanup(owner_state.close)
                joined_response, joined_session = submit(1)
                self.assertEqual(joined_response.status_code, 200, joined_response.text)
                owner_job = joined_response.json()["job"]
                job_before_poll = owner_state.get_indexing_job_by_id(owner_job["job_id"])
                self.assertEqual(job_before_poll["status"], "queued")
                self.assertTrue(job_before_poll.get("owner_token"))
                self.assertGreater(float(job_before_poll.get("owner_expires_at") or 0), time.time())
                polled_job = httpx.get(
                    f"{replicas[1].base_url}/api/jobs/{owner_job['job_id']}",
                    headers={"X-Session-Id": joined_session, "X-Proxy-Secret": proxy_secret},
                    timeout=5,
                )
                self.assertEqual(polled_job.status_code, 200, polled_job.text)
                self.assertEqual(polled_job.json()["status"], "queued")
                joined_repo_id = joined_response.json()["repo"]["id"]
                repo_during_gate = httpx.get(
                    f"{replicas[1].base_url}/api/repos/{joined_repo_id}",
                    headers={"X-Session-Id": joined_session, "X-Proxy-Secret": proxy_secret},
                    timeout=5,
                )
                self.assertEqual(repo_during_gate.status_code, 200)
                self.assertEqual(repo_during_gate.json()["status"], "queued")
                job_after_poll = owner_state.get_indexing_job_by_id(owner_job["job_id"])
                self.assertEqual(job_after_poll["status"], "queued")
                self.assertEqual(job_after_poll.get("owner_token"), job_before_poll.get("owner_token"))
                self.assertEqual(job_after_poll.get("updated_at"), job_before_poll.get("updated_at"))
                start_gate.touch()
                owner_response, owner_session = owner_future.result(timeout=20)
                submitted = [(owner_response, owner_session), (joined_response, joined_session)]
            self.assertEqual([response.status_code for response, _ in submitted], [200, 200])
            job_ids = [response.json()["job"]["job_id"] for response, _ in submitted]
            self.assertEqual(len(set(job_ids)), 1, job_ids)

            deadline = time.monotonic() + 30
            final_status = None
            last_poll = None
            while time.monotonic() < deadline:
                response, session = submitted[1]
                polled = httpx.get(
                    f"{replicas[1].base_url}/api/jobs/{job_ids[0]}",
                    headers={"X-Session-Id": session, "X-Proxy-Secret": proxy_secret},
                    timeout=5,
                )
                last_poll = (polled.status_code, polled.text)
                if polled.status_code == 200 and polled.json().get("status") in {"completed", "failed"}:
                    final_status = polled.json()
                    break
                time.sleep(0.1)
            self.assertIsNotNone(
                final_status,
                f"Cross-replica job polling did not finish: {last_poll}; "
                + "\n".join(replica.read_logs() for replica in replicas),
            )
            self.assertEqual(final_status["status"], "completed", final_status)
            ready_repositories = []
            for index, (response, session) in enumerate(submitted):
                repo_id = response.json()["repo"]["id"]
                ready = httpx.get(
                    f"{replicas[index].base_url}/api/repos/{repo_id}",
                    headers={"X-Session-Id": session, "X-Proxy-Secret": proxy_secret},
                    timeout=5,
                )
                self.assertEqual(ready.status_code, 200, ready.text)
                self.assertEqual(ready.json()["status"], "indexed", ready.json())
                ready_repositories.append(ready.json())
            self.assertEqual(
                {item["cache_generation"] for item in ready_repositories},
                {final_status["cache_generation"]},
            )
            self.assertEqual(inference.metrics["embed_batch_calls"], 1)

            from src.vector_store import QdrantVectorStore

            vector_store = QdrantVectorStore(
                embedding_dim=64,
                url=qdrant.url,
                collection_name=collection,
            )
            generations = vector_store.list_ready_generations("github:phase6corg/repo")
            self.assertEqual(len(generations), 1, generations)
            self.assertEqual(s3.metrics["puts"], 2, s3.metrics)

            cached_response = httpx.post(
                f"{replicas[0].base_url}/api/repos/index",
                headers={
                    "X-Session-Id": "phase6c-cache-hit-session",
                    "X-Proxy-Secret": proxy_secret,
                },
                json={"github_url": commit_url, "reindex": False},
                timeout=20,
            )
            self.assertEqual(cached_response.status_code, 200, cached_response.text)
            self.assertEqual(cached_response.json()["repo"]["status"], "indexed")
            self.assertNotIn("job", cached_response.json())
            self.assertEqual(
                cached_response.json()["repo"]["cache_generation"],
                final_status["cache_generation"],
            )
            self.assertEqual(inference.metrics["embed_batch_calls"], 1)

            # Both independently joined sessions must query through their own API
            # process and resolve the same generation completed by the owner.
            query_generations = []
            for index, (response, session) in enumerate(submitted):
                query_repo_id = response.json()["repo"]["id"]
                with httpx.stream(
                    "POST",
                    f"{replicas[index].base_url}/api/query/stream",
                    headers={
                        "X-Session-Id": session,
                        "X-Proxy-Secret": proxy_secret,
                    },
                    json={
                        "repo_id": query_repo_id,
                        "question": "Where is shared_work defined?",
                        "request_id": f"pause-join-query-{index}",
                    },
                    timeout=20,
                ) as query_response:
                    self.assertEqual(query_response.status_code, 200)
                    done_event = None
                    error_events = []
                    for line in query_response.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        event = json.loads(line[6:])
                        if event.get("type") == "done":
                            done_event = event
                        elif event.get("type") == "error":
                            error_events.append(event)
                self.assertFalse(error_events, error_events)
                self.assertIsNotNone(done_event)
                self.assertTrue(done_event.get("validated"), done_event)
                query_generations.append(
                    (done_event.get("repo") or {}).get("cache_generation")
                )
            self.assertEqual(set(query_generations), {final_status["cache_generation"]})

            # A completed snapshot does not suppress an explicit reindex, while
            # equivalent forced requests in flight still join one new job.
            reindex_barrier = threading.Barrier(2)

            def submit_reindex(index: int):
                session = f"phase6c-reindex-session-{index}"
                reindex_barrier.wait(timeout=10)
                response = httpx.post(
                    f"{replicas[index].base_url}/api/repos/index",
                    headers={
                        "X-Session-Id": session,
                        "X-Proxy-Secret": proxy_secret,
                    },
                    json={"github_url": repo_url, "reindex": True},
                    timeout=20,
                )
                return response, session

            with ThreadPoolExecutor(max_workers=2) as pool:
                forced = list(pool.map(submit_reindex, range(2)))
            self.assertEqual([response.status_code for response, _ in forced], [200, 200])
            forced_job_ids = [response.json()["job"]["job_id"] for response, _ in forced]
            self.assertEqual(len(set(forced_job_ids)), 1, forced_job_ids)
            self.assertNotEqual(forced_job_ids[0], job_ids[0])

            deadline = time.monotonic() + 30
            forced_status = None
            last_forced_poll = None
            while time.monotonic() < deadline:
                response, session = forced[1]
                polled = httpx.get(
                    f"{replicas[1].base_url}/api/jobs/{forced_job_ids[0]}",
                    headers={"X-Session-Id": session, "X-Proxy-Secret": proxy_secret},
                    timeout=5,
                )
                last_forced_poll = (polled.status_code, polled.text)
                if polled.status_code == 200 and polled.json().get("status") in {"completed", "failed"}:
                    forced_status = polled.json()
                    break
                time.sleep(0.1)
            self.assertIsNotNone(forced_status, f"Forced reindex job did not finish: {last_forced_poll}; " + "\n".join(replica.read_logs() for replica in replicas))
            self.assertEqual(forced_status["status"], "completed", forced_status)
            self.assertEqual(inference.metrics["embed_batch_calls"], 1)
            self.assertEqual(forced_status["chunks_embedded"], 0)
            self.assertGreater(forced_status["chunks_reused"], 0)
            generations = vector_store.list_ready_generations("github:phase6corg/repo")
            self.assertEqual(len(generations), 2, generations)
        finally:
            for replica in replicas:
                replica.stop()


if __name__ == "__main__":
    unittest.main()
