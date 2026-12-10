import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

import inference_app
import server_app
from src.code_parser import CodeParser
from src.inference_client import SageMakerInferenceClient
from src.rag_system import CodebaseRAGSystem
from src.repo_fetcher import RepoFetcher
from tests.test_redis_and_incremental import _build_test_rag_system, _init_git_repo


class SecurityAndHardeningTests(unittest.TestCase):
    def test_github_url_validation_blocks_ssrf_credentials_and_git_flag_injection(self):
        fetcher = RepoFetcher(base_dir=tempfile.mkdtemp())
        bad_urls = [
            "http://169.254.169.254/latest/meta-data",
            "https://evil.com/owner/repo",
            "https://user:pass@github.com/owner/repo",
            "https://github.com/--upload-pack=id/repo",
            "https://github.com/owner/--config",
            "https://github.com/owner/repo/tree/--option",
            "https://github.com/owner/repo/tree/main..dev",
            "file:///etc/passwd",
        ]
        for url in bad_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    fetcher.parse_github_url(url)

    def test_symlinks_and_repo_size_limits_are_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            outside = Path(tmp) / "secret.txt"
            outside.write_text("SECRET=123\n", encoding="utf-8")
            (root / "safe.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
            (root / "second.py").write_text("def two():\n    return 2\n", encoding="utf-8")
            symlink_path = root / "leak.py"
            symlink_path.symlink_to(outside)

            fetcher = RepoFetcher(base_dir=tmp)
            fetcher.max_repo_files = 1
            profile = {}
            files = list(fetcher.iter_source_files(str(root), profile=profile))
            self.assertEqual(len(files), 1)
            self.assertEqual(profile["skipped_symlinks"], 1)

            # CodeParser refuses to read symlinks directly
            self.assertEqual(CodeParser().chunk_file(str(symlink_path), str(root)), [])

    def test_job_endpoint_enforces_session_isolation_and_metrics_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin = work / "origin_repo"
            _init_git_repo(origin)
            url = "https://github.com/example/sec-repo"
            rag = _build_test_rag_system(work_dir=work, url_to_local={url: origin})
            app = server_app.app
            prev_rag = getattr(app.state, "rag_system", None)
            prev_ready = getattr(app.state, "ready", False)
            app.state.rag_system = rag
            app.state.ready = True

            async def run_checks():
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://test",
                ) as client:
                    resp = await client.post(
                        "/api/repos/index",
                        json={"github_url": url, "reindex": False},
                        headers={"X-Session-Id": "owner-session-1"},
                    )
                    self.assertEqual(resp.status_code, 200)
                    job_id = resp.json()["job"]["job_id"]

                    # Different session cannot inspect owner's job
                    other_job = await client.get(
                        f"/api/jobs/{job_id}",
                        headers={"X-Session-Id": "other-session-2"},
                    )
                    self.assertEqual(other_job.status_code, 404)

                    # Owner session can inspect job
                    owner_job = await client.get(
                        f"/api/jobs/{job_id}",
                        headers={"X-Session-Id": "owner-session-1"},
                    )
                    self.assertEqual(owner_job.status_code, 200)

                    # Wait for background task so cleanup is deterministic
                    for _ in range(50):
                        st = await client.get(
                            f"/api/jobs/{job_id}",
                            headers={"X-Session-Id": "owner-session-1"},
                        )
                        if st.json()["status"] == "completed":
                            break
                        await asyncio.sleep(0.05)

                    # Metrics endpoint enforces METRICS_API_TOKEN when set
                    with patch.dict(os.environ, {"METRICS_API_TOKEN": "secret-metrics"}):
                        denied = await client.get("/api/metrics/cache")
                        self.assertEqual(denied.status_code, 403)
                        allowed = await client.get(
                            "/api/metrics/cache",
                            headers={"X-Metrics-Token": "secret-metrics"},
                        )
                        self.assertEqual(allowed.status_code, 200)
                        runtime = allowed.json()["runtime"]
                        self.assertIn("task_identity", runtime)
                        self.assertIn("active_index_jobs", runtime)
                        self.assertIn("scale_in_protection", runtime)
                        self.assertIn("runtime_api", allowed.json())

                    # Oversized Content-Length rejected with 413
                    too_big = await client.post(
                        "/api/query",
                        content=b"{}",
                        headers={
                            "X-Session-Id": "owner-session-1",
                            "Content-Type": "application/json",
                            "Content-Length": str(server_app.MAX_HTTP_REQUEST_BYTES + 1),
                        },
                    )
                    self.assertEqual(too_big.status_code, 413)

            try:
                asyncio.run(run_checks())
            finally:
                app.state.rag_system = prev_rag
                app.state.ready = prev_ready
                rag.close()

    def test_capacity_metrics_return_to_zero_after_release(self):
        semaphore = server_app.threading.BoundedSemaphore(1)
        with server_app._CAPACITY_LOCK:
            active_before = server_app._CAPACITY_METRICS["active_query_requests"]
            queued_before = server_app._CAPACITY_METRICS["queued_query_requests"]
        self.assertTrue(server_app._acquire_capacity("query", semaphore))
        with server_app._CAPACITY_LOCK:
            self.assertEqual(server_app._CAPACITY_METRICS["active_query_requests"], active_before + 1)
        server_app._release_capacity("query", semaphore)
        with server_app._CAPACITY_LOCK:
            self.assertEqual(server_app._CAPACITY_METRICS["active_query_requests"], active_before)
            self.assertEqual(server_app._CAPACITY_METRICS["queued_query_requests"], queued_before)

    def test_rate_limiter_enforces_per_session_quota(self):
        limiter = server_app._SlidingWindowRateLimiter()
        self.assertTrue(limiter.allow("query", "s1", 2))
        self.assertTrue(limiter.allow("query", "s1", 2))
        self.assertFalse(limiter.allow("query", "s1", 2))
        self.assertTrue(limiter.allow("query", "s2", 2))

    def test_error_sanitization_and_inference_shared_secret(self):
        sanitized = CodebaseRAGSystem._sanitize_error_message(
            RuntimeError("fatal: clone failed at /tmp/secret/path https://token@github.com")
        )
        self.assertNotIn("/tmp/secret", sanitized)
        self.assertNotIn("token@", sanitized)

        app = inference_app.create_app(
            model_loader=lambda: (
                type("E", (), {"get_embedding_dim": lambda self: 2})(),
                type("R", (), {})(),
            ),
            max_concurrent_requests=1,
        )

        async def check_secret():
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://test",
                ) as client:
                    with patch.dict(os.environ, {"INFERENCE_SHARED_SECRET": "top-secret"}):
                        r_unauth = await client.post(
                            "/invocations",
                            json={"action": "metadata", "payload": {}},
                        )
                        self.assertEqual(r_unauth.status_code, 403)
                        r_auth = await client.post(
                            "/invocations",
                            json={"action": "metadata", "payload": {}},
                            headers={"X-Inference-Token": "top-secret"},
                        )
                        self.assertEqual(r_auth.status_code, 200)

        asyncio.run(check_secret())

    def test_proxy_shared_secret_protects_backend_while_allowing_health(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            origin = work / "origin_repo"
            _init_git_repo(origin)
            url = "https://github.com/example/proxy-auth-repo"
            rag = _build_test_rag_system(work_dir=work, url_to_local={url: origin})
            app = server_app.app
            prev_rag = getattr(app.state, "rag_system", None)
            prev_ready = getattr(app.state, "ready", False)
            prev_secret = getattr(app.state, "proxy_shared_secret", None)
            prev_env = getattr(app.state, "app_env", None)
            prev_mode = getattr(app.state, "inference_mode", None)
            app.state.rag_system = rag
            app.state.ready = True
            app.state.proxy_shared_secret = "proxy-secret-xyz"
            app.state.app_env = "production"
            app.state.inference_mode = "sagemaker"

            async def run_checks():
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://test",
                ) as client:
                    # Health checks must stay open for ALB / Docker.
                    health = await client.get("/api/health")
                    self.assertEqual(health.status_code, 200)
                    ping = await client.get("/ping")
                    self.assertEqual(ping.status_code, 200)

                    # Missing or wrong proxy secret must be rejected.
                    no_secret = await client.get(
                        "/api/repos",
                        headers={"X-Session-Id": "session-12345678"},
                    )
                    self.assertEqual(no_secret.status_code, 403)
                    bad_secret = await client.get(
                        "/api/repos",
                        headers={
                            "X-Session-Id": "session-12345678",
                            "X-Proxy-Secret": "wrong-secret",
                        },
                    )
                    self.assertEqual(bad_secret.status_code, 403)

                    # Valid proxy secret succeeds.
                    ok_repos = await client.get(
                        "/api/repos",
                        headers={
                            "X-Session-Id": "session-12345678",
                            "X-Proxy-Secret": "proxy-secret-xyz",
                        },
                    )
                    self.assertEqual(ok_repos.status_code, 200)

                    ok_end = await client.post(
                        "/api/session/end?session_id=session-12345678",
                        headers={"X-Proxy-Secret": "proxy-secret-xyz"},
                    )
                    self.assertEqual(ok_end.status_code, 200)

                    # Fail closed if secret is unset in production sagemaker mode.
                    app.state.proxy_shared_secret = None
                    fail_closed = await client.get(
                        "/api/repos",
                        headers={"X-Session-Id": "session-12345678"},
                    )
                    self.assertEqual(fail_closed.status_code, 503)

            try:
                asyncio.run(run_checks())
            finally:
                app.state.rag_system = prev_rag
                app.state.ready = prev_ready
                app.state.proxy_shared_secret = prev_secret
                app.state.app_env = prev_env
                app.state.inference_mode = prev_mode
                rag.close()


if __name__ == "__main__":
    unittest.main()
