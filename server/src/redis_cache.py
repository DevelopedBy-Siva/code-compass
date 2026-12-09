"""Bounded, fail-open Redis cache and temporary job-state store."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import defaultdict
from typing import Any, Dict, Optional

import numpy as np
import redis

from src.app_logging import fields, get_logger
from src.performance import profile_duration_ms, profile_increment, profile_observe


cache_logger = get_logger("error")

CACHE_SCHEMA_VERSION = "1"
_VECTOR_DTYPE = np.dtype("<f4")


def canonical_hash(payload: Any) -> str:
    """Return a deterministic SHA-256 hex digest for JSON-serializable inputs."""
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


class RedisCache:
    """Fail-open Redis cache for query embeddings, retrieval results, repo metadata, and job state."""

    def __init__(
        self,
        *,
        redis_url: Optional[str] = None,
        key_prefix: str = "cc:v2",
        connect_timeout_seconds: float = 1.0,
        operation_timeout_seconds: float = 1.0,
        query_embedding_ttl_seconds: int = 86400,
        retrieval_ttl_seconds: int = 1800,
        repo_metadata_ttl_seconds: int = 3600,
        job_ttl_seconds: int = 3600,
        max_value_bytes: int = 1_048_576,
        max_connections: int = 16,
        ssl_ca_certs: Optional[str] = None,
        client: Optional[redis.Redis] = None,
    ):
        self.redis_url = (redis_url or "").strip() or None
        self.key_prefix = (key_prefix or "cc:v2").strip().rstrip(":")
        self.namespace = f"{self.key_prefix}:{CACHE_SCHEMA_VERSION}"
        self.query_embedding_ttl_seconds = max(1, int(query_embedding_ttl_seconds))
        self.retrieval_ttl_seconds = max(1, int(retrieval_ttl_seconds))
        self.repo_metadata_ttl_seconds = max(1, int(repo_metadata_ttl_seconds))
        self.job_ttl_seconds = max(1, int(job_ttl_seconds))
        self.max_value_bytes = max(1024, int(max_value_bytes))

        self._metrics_lock = threading.Lock()
        self._metrics: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {
                "hits": 0,
                "misses": 0,
                "writes": 0,
                "skips": 0,
                "errors": 0,
                "invalidations": 0,
                "op_count": 0,
                "op_total_ms": 0.0,
            }
        )
        self._last_error_logged_at = 0.0

        if client is not None:
            self._client = client
        elif self.redis_url:
            pool_kwargs: Dict[str, Any] = {
                "socket_connect_timeout": max(0.1, float(connect_timeout_seconds)),
                "socket_timeout": max(0.1, float(operation_timeout_seconds)),
                "decode_responses": False,
                "health_check_interval": 30,
                "max_connections": max(2, int(max_connections)),
                "retry_on_timeout": False,
            }
            if self.redis_url.lower().startswith("rediss://"):
                # Enforce TLS certificate and hostname verification for managed Redis Cloud.
                pool_kwargs["ssl_cert_reqs"] = "required"
                pool_kwargs["ssl_check_hostname"] = True
                if ssl_ca_certs:
                    pool_kwargs["ssl_ca_certs"] = ssl_ca_certs
            self._client = redis.Redis.from_url(self.redis_url, **pool_kwargs)
        else:
            self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def close(self) -> None:
        if self._client is None:
            return
        close_fn = getattr(self._client, "close", None)
        if close_fn is not None:
            try:
                close_fn()
            except Exception:
                pass

    def ping(self) -> bool:
        if self._client is None:
            return False
        started = time.perf_counter()
        try:
            ok = bool(self._client.ping())
            self._record_op("health", (time.perf_counter() - started) * 1000)
            return ok
        except Exception as exc:
            self._record_error("health", "ping", exc, started)
            return False

    def build_query_embedding_key(
        self,
        *,
        prepared_query: str,
        model_id: str,
        model_revision: Optional[str],
        embedding_dim: int,
        instruction: str,
        max_length: int = 8192,
        pooling: str = "last_token",
        normalized: bool = True,
    ) -> str:
        digest = canonical_hash(
            {
                "q": prepared_query,
                "model_id": model_id,
                "model_revision": model_revision or "unknown",
                "embedding_dim": int(embedding_dim),
                "instruction": instruction,
                "max_length": int(max_length),
                "pooling": pooling,
                "normalized": bool(normalized),
            }
        )
        return f"{self.namespace}:qemb:{digest}"

    def build_retrieval_key(
        self,
        *,
        repository_key: str,
        branch: str,
        source_revision: Optional[str],
        cache_generation: Optional[str],
        repo_epoch: int,
        question: str,
        rewritten_query: str,
        retrieval_query: str,
        history: list[dict],
        top_k: int,
        final_top_k: int,
        question_intent: str,
        retrieval_config: dict,
        model_versions: dict,
        debug_retrieval: bool = False,
        index_schema_version: str = "v2",
    ) -> str:
        digest = canonical_hash(
            {
                "repository_key": repository_key,
                "branch": branch,
                "source_revision": source_revision or "",
                "cache_generation": cache_generation or "",
                "repo_epoch": int(repo_epoch),
                "question": question,
                "rewritten_query": rewritten_query,
                "retrieval_query": retrieval_query,
                "history": history,
                "top_k": int(top_k),
                "final_top_k": int(final_top_k),
                "question_intent": question_intent,
                "retrieval_config": retrieval_config,
                "model_versions": model_versions,
                "debug_retrieval": bool(debug_retrieval),
                "index_schema_version": index_schema_version,
            }
        )
        return f"{self.namespace}:ret:{digest}"

    def _repo_meta_key(self, repository_key: str) -> str:
        return f"{self.namespace}:repometa:{canonical_hash(repository_key)}"

    def _repo_epoch_key(self, repository_key: str) -> str:
        return f"{self.namespace}:repoepoch:{canonical_hash(repository_key)}"

    def _job_key(self, repository_key: str) -> str:
        return f"{self.namespace}:job:{canonical_hash(repository_key)}"

    def _lease_key(self, repository_key: str) -> str:
        return f"{self.namespace}:lease:{canonical_hash(repository_key)}"

    def get_query_embedding(
        self,
        cache_key: str,
        *,
        expected_dim: int,
    ) -> Optional[np.ndarray]:
        if self._client is None:
            return None
        started = time.perf_counter()
        try:
            raw = self._client.get(cache_key)
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._record_op("query_embedding", elapsed_ms)
            profile_duration_ms("cache.redis.get_query_embedding_ms", elapsed_ms)
            if raw is None:
                self._inc("query_embedding", "misses")
                profile_increment("cache.query_embedding.miss")
                profile_observe("cache.query_embedding.hit", False)
                return None

            vector = np.frombuffer(raw, dtype=_VECTOR_DTYPE).astype("float32", copy=True)
            if (
                vector.ndim != 1
                or (expected_dim > 0 and vector.shape[0] != expected_dim)
                or not np.isfinite(vector).all()
            ):
                self._inc("query_embedding", "misses")
                profile_increment("cache.query_embedding.miss")
                profile_observe("cache.query_embedding.hit", False)
                return None

            self._inc("query_embedding", "hits")
            profile_increment("cache.query_embedding.hit_count")
            profile_observe("cache.query_embedding.hit", True)
            return vector
        except Exception as exc:
            self._record_error("query_embedding", "get", exc, started)
            profile_observe("cache.query_embedding.hit", False)
            return None

    def set_query_embedding(self, cache_key: str, embedding: np.ndarray) -> bool:
        if self._client is None:
            return False
        vector = np.asarray(embedding, dtype=_VECTOR_DTYPE).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            self._inc("query_embedding", "skips")
            return False
        raw = vector.tobytes()
        if len(raw) > self.max_value_bytes:
            self._inc("query_embedding", "skips")
            return False
        started = time.perf_counter()
        try:
            self._client.set(cache_key, raw, ex=self.query_embedding_ttl_seconds)
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._record_op("query_embedding", elapsed_ms)
            self._inc("query_embedding", "writes")
            profile_duration_ms("cache.redis.set_query_embedding_ms", elapsed_ms)
            return True
        except Exception as exc:
            self._record_error("query_embedding", "set", exc, started)
            return False

    def get_retrieval_result(self, cache_key: str) -> Optional[dict]:
        return self._get_json("retrieval", cache_key)

    def set_retrieval_result(self, cache_key: str, payload: dict) -> bool:
        return self._set_json(
            "retrieval",
            cache_key,
            payload,
            ttl_seconds=self.retrieval_ttl_seconds,
        )

    def get_repo_metadata(self, repository_key: str) -> Optional[dict]:
        data = self._get_json("repo_metadata", self._repo_meta_key(repository_key))
        if not isinstance(data, dict):
            return None
        # Never trust cached metadata that claims an incomplete or failed index is ready.
        if data.get("status") != "indexed" or not data.get("cache_generation"):
            return None
        return data

    def set_repo_metadata(self, repository_key: str, metadata: dict) -> bool:
        if metadata.get("status") != "indexed" or not metadata.get("cache_generation"):
            self._inc("repo_metadata", "skips")
            return False
        return self._set_json(
            "repo_metadata",
            self._repo_meta_key(repository_key),
            metadata,
            ttl_seconds=self.repo_metadata_ttl_seconds,
        )

    def delete_repo_metadata(self, repository_key: str) -> bool:
        if self._client is None:
            return False
        started = time.perf_counter()
        try:
            self._client.delete(self._repo_meta_key(repository_key))
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._record_op("repo_metadata", elapsed_ms)
            self._inc("repo_metadata", "invalidations")
            return True
        except Exception as exc:
            self._record_error("repo_metadata", "delete", exc, started)
            return False

    def get_repo_epoch(self, repository_key: str) -> int:
        if self._client is None:
            return 0
        started = time.perf_counter()
        try:
            raw = self._client.get(self._repo_epoch_key(repository_key))
            self._record_op("retrieval", (time.perf_counter() - started) * 1000)
            if raw is None:
                return 0
            return int(raw)
        except Exception as exc:
            self._record_error("retrieval", "epoch_get", exc, started)
            return 0

    def invalidate_repository(self, repository_key: str) -> None:
        if self._client is None:
            return
        started = time.perf_counter()
        try:
            pipe = self._client.pipeline(transaction=False)
            pipe.delete(self._repo_meta_key(repository_key))
            epoch_key = self._repo_epoch_key(repository_key)
            pipe.incr(epoch_key)
            pipe.expire(epoch_key, max(self.retrieval_ttl_seconds, 86400))
            pipe.execute()
            self._record_op("retrieval", (time.perf_counter() - started) * 1000)
            self._inc("retrieval", "invalidations")
            self._inc("repo_metadata", "invalidations")
        except Exception as exc:
            self._record_error("retrieval", "invalidate", exc, started)

    def set_indexing_job(self, repository_key: str, job_payload: dict) -> bool:
        return self._set_json(
            "job_state",
            self._job_key(repository_key),
            job_payload,
            ttl_seconds=self.job_ttl_seconds,
        )

    def get_indexing_job(self, repository_key: str) -> Optional[dict]:
        data = self._get_json("job_state", self._job_key(repository_key))
        return data if isinstance(data, dict) else None

    def acquire_indexing_lease(
        self,
        repository_key: str,
        owner_token: str,
        *,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        if self._client is None:
            return True
        started = time.perf_counter()
        lease_ttl = max(30, int(ttl_seconds or self.job_ttl_seconds))
        try:
            acquired = bool(
                self._client.set(
                    self._lease_key(repository_key),
                    owner_token.encode("utf-8"),
                    nx=True,
                    ex=lease_ttl,
                )
            )
            self._record_op("job_state", (time.perf_counter() - started) * 1000)
            return acquired
        except Exception as exc:
            self._record_error("job_state", "acquire_lease", exc, started)
            return True

    def release_indexing_lease(self, repository_key: str, owner_token: str) -> bool:
        if self._client is None:
            return True
        started = time.perf_counter()
        key = self._lease_key(repository_key)
        try:
            current = self._client.get(key)
            if current is not None and current.decode("utf-8", errors="ignore") == owner_token:
                self._client.delete(key)
            self._record_op("job_state", (time.perf_counter() - started) * 1000)
            return True
        except Exception as exc:
            self._record_error("job_state", "release_lease", exc, started)
            return False

    def get_metrics(self) -> dict:
        with self._metrics_lock:
            snapshot = {}
            for namespace, values in self._metrics.items():
                op_count = int(values["op_count"])
                snapshot[namespace] = {
                    "hits": int(values["hits"]),
                    "misses": int(values["misses"]),
                    "writes": int(values["writes"]),
                    "skips": int(values["skips"]),
                    "errors": int(values["errors"]),
                    "invalidations": int(values["invalidations"]),
                    "op_count": op_count,
                    "op_total_ms": round(values["op_total_ms"], 3),
                    "op_mean_ms": round(
                        values["op_total_ms"] / op_count, 3
                    )
                    if op_count
                    else 0.0,
                }
        return {
            "enabled": self.enabled,
            "namespace": self.namespace,
            "namespaces": snapshot,
        }

    def _get_json(self, namespace: str, key: str) -> Optional[Any]:
        if self._client is None:
            return None
        started = time.perf_counter()
        try:
            raw = self._client.get(key)
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._record_op(namespace, elapsed_ms)
            profile_duration_ms(f"cache.redis.get_{namespace}_ms", elapsed_ms)
            if raw is None:
                self._inc(namespace, "misses")
                profile_increment(f"cache.{namespace}.miss")
                profile_observe(f"cache.{namespace}.hit", False)
                return None
            decoded = json.loads(raw.decode("utf-8"))
            self._inc(namespace, "hits")
            profile_increment(f"cache.{namespace}.hit_count")
            profile_observe(f"cache.{namespace}.hit", True)
            return decoded
        except Exception as exc:
            self._record_error(namespace, "get", exc, started)
            profile_observe(f"cache.{namespace}.hit", False)
            return None

    def _set_json(
        self,
        namespace: str,
        key: str,
        payload: Any,
        *,
        ttl_seconds: int,
    ) -> bool:
        if self._client is None:
            return False
        try:
            raw = json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError):
            self._inc(namespace, "skips")
            return False
        if len(raw) > self.max_value_bytes:
            self._inc(namespace, "skips")
            return False
        started = time.perf_counter()
        try:
            self._client.set(key, raw, ex=ttl_seconds)
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._record_op(namespace, elapsed_ms)
            self._inc(namespace, "writes")
            profile_duration_ms(f"cache.redis.set_{namespace}_ms", elapsed_ms)
            return True
        except Exception as exc:
            self._record_error(namespace, "set", exc, started)
            return False

    def _inc(self, namespace: str, field_name: str, amount: int = 1) -> None:
        with self._metrics_lock:
            self._metrics[namespace][field_name] += amount

    def _record_op(self, namespace: str, elapsed_ms: float) -> None:
        with self._metrics_lock:
            entry = self._metrics[namespace]
            entry["op_count"] += 1
            entry["op_total_ms"] += float(elapsed_ms)
        profile_increment("cache.redis.ops")

    def _record_error(
        self,
        namespace: str,
        op: str,
        exc: Exception,
        started: float,
    ) -> None:
        elapsed_ms = (time.perf_counter() - started) * 1000
        self._record_op(namespace, elapsed_ms)
        self._inc(namespace, "errors")
        profile_increment(f"cache.{namespace}.error")
        now = time.monotonic()
        if now - self._last_error_logged_at >= 10.0:
            self._last_error_logged_at = now
            cache_logger.warning(
                "%s",
                fields(
                    operation=f"redis_{namespace}_{op}",
                    error_type=type(exc).__name__,
                    message="Redis unavailable; falling back to uncached path",
                ),
            )
