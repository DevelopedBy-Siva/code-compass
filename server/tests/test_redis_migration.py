import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import redis

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from src.config import Settings
from src.performance import capture_performance
from src.redis_cache import RedisCache, canonical_hash


def _redis_is_reachable(url: str) -> bool:
    try:
        client = redis.Redis.from_url(
            url,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
            decode_responses=False,
        )
        return bool(client.ping())
    except Exception:
        return False


class RedisMigrationTests(unittest.TestCase):
    def test_cache_metrics_do_not_leak_redis_credentials(self):
        cache = RedisCache(
            redis_url="redis://:super-secret-password@172.31.12.34:6379/0",
            key_prefix="cc:test",
        )
        metrics_json = repr(cache.get_metrics())
        self.assertNotIn("super-secret-password", metrics_json)
        self.assertTrue(cache.enabled)

    def test_unreachable_external_redis_falls_back_gracefully(self):
        cache = RedisCache(
            redis_url="redis://:wrong-pass@127.0.0.1:6399/0",
            key_prefix="cc:fallback",
            connect_timeout_seconds=0.2,
            operation_timeout_seconds=0.2,
        )
        with capture_performance(enabled=True):
            self.assertIsNone(cache.get_retrieval_result("missing-key"))
            cache.set_retrieval_result("missing-key", {"final_sources": [{"id": "1"}]})
            metrics = cache.get_metrics()
        self.assertGreaterEqual(metrics["namespaces"]["retrieval"]["errors"], 1)

    def test_redis_url_resolution_from_secrets_manager_in_external_mode(self):
        with patch.dict(
            os.environ,
            {
                "QDRANT_URL": "https://qdrant.example",
                "REDIS_URL_SECRET_ARN": "arn:aws:secretsmanager:us-east-2:123456789012:secret:code-compass/prod/redis-url",
            },
            clear=True,
        ), patch(
            "src.config._secret_value",
            return_value="redis://:generated-secret@172.31.10.20:6379/0",
        ):
            settings = Settings.from_env()
        self.assertEqual(
            settings.redis_url,
            "redis://:generated-secret@172.31.10.20:6379/0",
        )

    def test_live_redis_cache_hit_miss_and_invalidation(self):
        redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
        if not _redis_is_reachable(redis_url):
            self.skipTest(f"Redis server not reachable at {redis_url}")

        prefix = f"cc:migration:{canonical_hash(str(os.getpid()))[:8]}"
        cache = RedisCache(redis_url=redis_url, key_prefix=prefix)
        try:
            repo_key = "example/migration-repo"
            epoch_v1 = cache.get_repo_epoch(repo_key)
            key_v1 = cache.build_retrieval_key(
                repository_key=repo_key,
                branch="main",
                source_revision="rev-1",
                cache_generation="gen-1",
                repo_epoch=epoch_v1,
                question="where is auth",
                rewritten_query="where is auth",
                retrieval_query="where is auth",
                history=[],
                top_k=5,
                final_top_k=5,
                question_intent="implementation",
                retrieval_config={},
                model_versions={"embed": "qwen3"},
                debug_retrieval=False,
                index_schema_version="v2",
            )
            self.assertIsNone(cache.get_retrieval_result(key_v1))
            cache.set_retrieval_result(key_v1, {"final_sources": [{"id": "c1"}]})
            cached = cache.get_retrieval_result(key_v1)
            self.assertEqual(cached["final_sources"][0]["id"], "c1")

            cache.invalidate_repository(repo_key)
            epoch_v2 = cache.get_repo_epoch(repo_key)
            self.assertGreater(epoch_v2, epoch_v1)
            key_v2 = cache.build_retrieval_key(
                repository_key=repo_key,
                branch="main",
                source_revision="rev-1",
                cache_generation="gen-1",
                repo_epoch=epoch_v2,
                question="where is auth",
                rewritten_query="where is auth",
                retrieval_query="where is auth",
                history=[],
                top_k=5,
                final_top_k=5,
                question_intent="implementation",
                retrieval_config={},
                model_versions={"embed": "qwen3"},
                debug_retrieval=False,
                index_schema_version="v2",
            )
            self.assertNotEqual(key_v1, key_v2)
            self.assertIsNone(cache.get_retrieval_result(key_v2))
        finally:
            cache.close()


if __name__ == "__main__":
    unittest.main()
