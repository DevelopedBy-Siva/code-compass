"""Bounded Redis cache, temporary session/conversation store, and shared rate limiter."""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections import defaultdict
from typing import Any, Callable, Dict, Optional

import numpy as np
import redis

from src.app_logging import fields, get_logger
from src.performance import profile_duration_ms, profile_increment, profile_observe


cache_logger = get_logger("error")

CACHE_SCHEMA_VERSION = "1"
_VECTOR_DTYPE = np.dtype("<f4")
_CAS_MAX_RETRIES = 16

_LUA_RELEASE_LEASE = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('del', KEYS[1])
end
return 0
"""

_LUA_RENEW_LEASE = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('expire', KEYS[1], tonumber(ARGV[2]))
end
return 0
"""

_LUA_RESERVE_INDEXING_JOB = """
local existing_raw = redis.call('get', KEYS[1])
if existing_raw then
  local existing = cjson.decode(existing_raw)
  if existing.status == 'queued' or existing.status == 'indexing' then
    local hashes = {}
    for _, value in ipairs(existing.session_hashes or {}) do hashes[value] = true end
    local incoming = cjson.decode(ARGV[1])
    for _, value in ipairs(incoming.session_hashes or {}) do hashes[value] = true end
    local merged = {}
    for value, _ in pairs(hashes) do table.insert(merged, value) end
    existing.session_hashes = merged
    local reservation_ttl = tonumber(ARGV[3])
    redis.call('set', KEYS[1], cjson.encode(existing), 'EX', reservation_ttl)
    redis.call('set', KEYS[3], cjson.encode(existing), 'EX', tonumber(ARGV[2]))
    redis.call('set', ARGV[4] .. existing.job_id, cjson.encode(existing), 'EX', tonumber(ARGV[2]))
    return {0, cjson.encode(existing)}
  end
end
local payload = cjson.decode(ARGV[1])
local encoded = cjson.encode(payload)
redis.call('set', KEYS[1], encoded, 'EX', tonumber(ARGV[3]))
redis.call('set', KEYS[2], encoded, 'EX', tonumber(ARGV[2]))
redis.call('set', KEYS[3], encoded, 'EX', tonumber(ARGV[2]))
return {1, encoded}
"""

_LUA_UPDATE_INDEXING_JOB = """
local payload = cjson.decode(ARGV[1])
local existing_raw = redis.call('get', KEYS[2])
if existing_raw then
  local existing = cjson.decode(existing_raw)
  local hashes = {}
  for _, value in ipairs(existing.session_hashes or {}) do hashes[value] = true end
  for _, value in ipairs(payload.session_hashes or {}) do hashes[value] = true end
  local merged = {}
  for value, _ in pairs(hashes) do table.insert(merged, value) end
  payload.session_hashes = merged
end
local encoded = cjson.encode(payload)
local ttl = tonumber(ARGV[2])
redis.call('set', KEYS[1], encoded, 'EX', ttl)
redis.call('set', KEYS[2], encoded, 'EX', ttl)
if KEYS[3] ~= '-' then
  local reservation_ttl = ttl
  if payload.status == 'queued' or payload.status == 'indexing' then
    reservation_ttl = math.min(ttl, 90)
  end
  redis.call('set', KEYS[3], encoded, 'EX', reservation_ttl)
end
return encoded
"""

_LUA_SLIDING_RATE_LIMIT = """
local cur_key = KEYS[1]
local prev_key = KEYS[2]
local limit = tonumber(ARGV[1])
local elapsed_fraction = tonumber(ARGV[2])
local ttl_seconds = tonumber(ARGV[3])
local cur_count = tonumber(redis.call('get', cur_key) or '0')
local prev_count = tonumber(redis.call('get', prev_key) or '0')
local weighted = cur_count + prev_count * (1.0 - elapsed_fraction)
if weighted >= limit then
  return 0
end
local next_count = redis.call('incr', cur_key)
if next_count == 1 then
  redis.call('expire', cur_key, ttl_seconds)
end
return 1
"""


class RedisUnavailableError(RuntimeError):
    """Raised when a state-dependent Redis operation fails due to Redis outage/timeout."""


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
        session_ttl_seconds: int = 3600,
        session_max_lifetime_seconds: int = 86400,
        conversation_max_turns: int = 10,
        conversation_max_chars: int = 24000,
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
        self.session_ttl_seconds = max(1, int(session_ttl_seconds))
        self.session_max_lifetime_seconds = max(
            self.session_ttl_seconds, int(session_max_lifetime_seconds)
        )
        self.conversation_max_turns = max(1, int(conversation_max_turns))
        self.conversation_max_chars = max(512, int(conversation_max_chars))
        self.max_value_bytes = max(1024, int(max_value_bytes))
        self._cas_local_lock = threading.Lock()
        self._reservation_local_lock = threading.Lock()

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

    def _job_id_key(self, job_id: str) -> str:
        # Job IDs are UUIDs; keeping them in the Redis key lets Lua atomically
        # update the shared record after a join without a client-side read race.
        return f"{self.namespace}:job:id:{job_id}"

    def _lease_key(self, repository_key: str) -> str:
        return f"{self.namespace}:lease:{canonical_hash(repository_key)}"

    def _job_reservation_key(self, identity: dict) -> str:
        return f"{self.namespace}:job:reservation:{canonical_hash(identity)}"

    def _session_key(self, session_key: str) -> str:
        return f"{self.namespace}:sess:{canonical_hash(session_key)}"

    def _conversation_key(self, session_key: str, repo_id: int) -> str:
        return f"{self.namespace}:conv:{canonical_hash(session_key)}:{int(repo_id)}"

    def _rate_limit_key(self, bucket: str, key: str, window_id: int) -> str:
        return f"{self.namespace}:rl:{bucket}:{canonical_hash(key)}:{window_id}"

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
        job_id = str(job_payload.get("job_id") or "").strip()
        reservation_key = str(job_payload.get("reservation_key") or "")
        if self._client is None:
            return True
        eval_fn = getattr(self._client, "eval", None)
        if not callable(eval_fn):
            ok = self._set_json(
                "job_state", self._job_key(repository_key), job_payload,
                ttl_seconds=self.job_ttl_seconds,
            )
            if job_id:
                self._set_json(
                    "job_state", self._job_id_key(job_id), job_payload,
                    ttl_seconds=self.job_ttl_seconds,
                )
            if reservation_key:
                active = job_payload.get("status") in {"queued", "indexing"}
                self._set_json(
                    "job_state", reservation_key, job_payload,
                    ttl_seconds=min(self.job_ttl_seconds, 90) if active else self.job_ttl_seconds,
                )
            return ok
        started = time.perf_counter()
        try:
            eval_fn(
                _LUA_UPDATE_INDEXING_JOB,
                3,
                self._job_key(repository_key),
                self._job_id_key(job_id),
                reservation_key or "-",
                json.dumps(job_payload, sort_keys=True, separators=(",", ":")),
                str(self.job_ttl_seconds),
            )
            self._record_op("job_state", (time.perf_counter() - started) * 1000)
            return True
        except Exception as exc:
            if isinstance(exc, redis.exceptions.ResponseError):
                ok = self._set_json(
                    "job_state", self._job_key(repository_key), job_payload,
                    ttl_seconds=self.job_ttl_seconds,
                )
                if job_id:
                    self._set_json(
                        "job_state", self._job_id_key(job_id), job_payload,
                        ttl_seconds=self.job_ttl_seconds,
                    )
                if reservation_key:
                    active = job_payload.get("status") in {"queued", "indexing"}
                    self._set_json(
                        "job_state", reservation_key, job_payload,
                        ttl_seconds=min(self.job_ttl_seconds, 90) if active else self.job_ttl_seconds,
                    )
                return ok
            self._record_error("job_state", "update_job", exc, started)
            return False

    def reserve_indexing_job(
        self, identity: dict, repository_key: str, job_payload: dict
    ) -> tuple[bool, dict]:
        """Atomically publish a new shared job or join its queued/running reservation."""
        if self._client is None:
            return True, dict(job_payload)
        eval_fn = getattr(self._client, "eval", None)
        if not callable(eval_fn):
            with self._reservation_local_lock:
                reservation_key = self._job_reservation_key(identity)
                existing = self._get_json("job_state", reservation_key)
                if isinstance(existing, dict) and existing.get("status") in {"queued", "indexing"}:
                    merged = dict(existing)
                    merged["session_hashes"] = sorted(
                        set(existing.get("session_hashes") or ())
                        | set(job_payload.get("session_hashes") or ())
                    )
                    self._set_json("job_state", reservation_key, merged, ttl_seconds=min(self.job_ttl_seconds, 90))
                    self._set_json("job_state", self._job_key(repository_key), merged, ttl_seconds=self.job_ttl_seconds)
                    return False, merged
                self._set_json("job_state", reservation_key, job_payload, ttl_seconds=min(self.job_ttl_seconds, 90))
                self._set_json("job_state", self._job_id_key(str(job_payload["job_id"])), job_payload, ttl_seconds=self.job_ttl_seconds)
                self._set_json("job_state", self._job_key(repository_key), job_payload, ttl_seconds=self.job_ttl_seconds)
                return True, dict(job_payload)
        started = time.perf_counter()
        try:
            result = eval_fn(
                _LUA_RESERVE_INDEXING_JOB,
                3,
                self._job_reservation_key(identity),
                self._job_id_key(str(job_payload["job_id"])),
                self._job_key(repository_key),
                json.dumps(job_payload, sort_keys=True, separators=(",", ":")),
                str(self.job_ttl_seconds),
                str(min(self.job_ttl_seconds, 90)),
                f"{self.namespace}:job:id:",
            )
            owner = bool(int(result[0]))
            raw_payload = result[1]
            if isinstance(raw_payload, bytes):
                raw_payload = raw_payload.decode("utf-8")
            payload = json.loads(raw_payload)
            self._record_op("job_state", (time.perf_counter() - started) * 1000)
            return owner, payload
        except Exception as exc:
            if isinstance(exc, redis.exceptions.ResponseError):
                with self._reservation_local_lock:
                    reservation_key = self._job_reservation_key(identity)
                    existing = self._get_json("job_state", reservation_key)
                    if isinstance(existing, dict) and existing.get("status") in {"queued", "indexing"}:
                        merged = dict(existing)
                        merged["session_hashes"] = sorted(
                            set(existing.get("session_hashes") or ())
                            | set(job_payload.get("session_hashes") or ())
                        )
                        self._set_json("job_state", reservation_key, merged, ttl_seconds=min(self.job_ttl_seconds, 90))
                        self._set_json("job_state", self._job_key(repository_key), merged, ttl_seconds=self.job_ttl_seconds)
                        self._set_json("job_state", self._job_id_key(str(merged["job_id"])), merged, ttl_seconds=self.job_ttl_seconds)
                        return False, merged
                    self._set_json("job_state", reservation_key, job_payload, ttl_seconds=min(self.job_ttl_seconds, 90))
                    self._set_json("job_state", self._job_id_key(str(job_payload["job_id"])), job_payload, ttl_seconds=self.job_ttl_seconds)
                    self._set_json("job_state", self._job_key(repository_key), job_payload, ttl_seconds=self.job_ttl_seconds)
                    return True, dict(job_payload)
            self._record_error("job_state", "reserve_job", exc, started)
            # Coordination failure must not claim deduplication. The caller may
            # continue with a fresh job; immutable snapshot publication remains fenced.
            return True, dict(job_payload)

    def get_indexing_job(self, repository_key: str) -> Optional[dict]:
        data = self._get_json("job_state", self._job_key(repository_key))
        return data if isinstance(data, dict) else None

    def get_indexing_job_by_id(self, job_id: str) -> Optional[dict]:
        data = self._get_json("job_state", self._job_id_key(job_id))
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

    def renew_indexing_lease(
        self,
        repository_key: str,
        owner_token: str,
        *,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        if self._client is None:
            return True
        started = time.perf_counter()
        key = self._lease_key(repository_key)
        lease_ttl = max(30, int(ttl_seconds or self.job_ttl_seconds))
        try:
            eval_fn = getattr(self._client, "eval", None)
            if callable(eval_fn):
                res = int(eval_fn(_LUA_RENEW_LEASE, 1, key, owner_token, str(lease_ttl)) or 0)
            else:
                current = self._client.get(key)
                if current is not None and current.decode("utf-8", errors="ignore") == owner_token:
                    res = 1 if self._client.expire(key, lease_ttl) else 0
                else:
                    res = 0
            self._record_op("job_state", (time.perf_counter() - started) * 1000)
            return bool(res)
        except Exception as exc:
            self._record_error("job_state", "renew_lease", exc, started)
            return False

    def release_indexing_lease(self, repository_key: str, owner_token: str) -> bool:
        if self._client is None:
            return True
        started = time.perf_counter()
        key = self._lease_key(repository_key)
        try:
            eval_fn = getattr(self._client, "eval", None)
            if callable(eval_fn):
                eval_fn(_LUA_RELEASE_LEASE, 1, key, owner_token)
            else:
                current = self._client.get(key)
                if current is not None and current.decode("utf-8", errors="ignore") == owner_token:
                    self._client.delete(key)
            self._record_op("job_state", (time.perf_counter() - started) * 1000)
            return True
        except Exception as exc:
            self._record_error("job_state", "release_lease", exc, started)
            return False

    def get_indexing_lease_owner(self, repository_key: str) -> Optional[str]:
        if self._client is None:
            return None
        try:
            raw = self._client.get(self._lease_key(repository_key))
            if raw is None:
                return None
            if isinstance(raw, bytes):
                return raw.decode("utf-8", errors="ignore")
            return str(raw)
        except Exception:
            return None

    def _effective_session_ttl(self, payload: dict, now: float) -> int:
        hard_exp = float(payload.get("hard_expires_at") or (now + self.session_max_lifetime_seconds))
        remaining = int(hard_exp - now)
        if remaining <= 0:
            return 0
        return max(1, min(self.session_ttl_seconds, remaining))

    def _cas_json_update(
        self,
        namespace: str,
        key: str,
        mutator: Callable[[Optional[dict], float], Optional[dict]],
    ) -> Optional[dict]:
        """Atomically read-modify-write a JSON object using WATCH/MULTI/EXEC."""
        if self._client is None:
            return None
        pipeline_fn = getattr(self._client, "pipeline", None)
        supports_watch = callable(pipeline_fn) and hasattr(self._client, "watch")

        started = time.perf_counter()
        try:
            if supports_watch:
                for _attempt in range(_CAS_MAX_RETRIES):
                    now = time.time()
                    pipe = self._client.pipeline(transaction=True)
                    try:
                        pipe.watch(key)
                        raw = pipe.get(key)
                        current = json.loads(raw.decode("utf-8")) if raw is not None else None
                        if isinstance(current, dict):
                            hard_exp = current.get("hard_expires_at")
                            if hard_exp is not None and now >= float(hard_exp):
                                current = None
                        updated = mutator(current, now)
                        if updated is None:
                            pipe.unwatch()
                            self._record_op(namespace, (time.perf_counter() - started) * 1000)
                            return None
                        ttl = self._effective_session_ttl(updated, now)
                        if ttl <= 0:
                            pipe.multi()
                            pipe.delete(key)
                            pipe.execute()
                            self._record_op(namespace, (time.perf_counter() - started) * 1000)
                            return None
                        encoded = json.dumps(
                            updated, ensure_ascii=False, separators=(",", ":")
                        ).encode("utf-8")
                        if len(encoded) > self.max_value_bytes:
                            pipe.unwatch()
                            self._inc(namespace, "skips")
                            raise ValueError(
                                f"State payload for {namespace} exceeds {self.max_value_bytes} bytes"
                            )
                        pipe.multi()
                        pipe.set(key, encoded, ex=ttl)
                        pipe.execute()
                        elapsed_ms = (time.perf_counter() - started) * 1000
                        self._record_op(namespace, elapsed_ms)
                        self._inc(namespace, "writes")
                        profile_duration_ms(f"cache.redis.set_{namespace}_ms", elapsed_ms)
                        return updated
                    except redis.exceptions.WatchError:
                        time.sleep(random.uniform(0.001, min(0.03, 0.002 * (2 ** min(_attempt, 4)))))
                        continue
                    finally:
                        try:
                            pipe.reset()
                        except Exception:
                            pass
                raise RedisUnavailableError(
                    f"Concurrent update contention exceeded retries for {namespace}"
                )

            # Fallback for minimal fake clients without WATCH/MULTI (test doubles only).
            with self._cas_local_lock:
                now = time.time()
                raw = self._client.get(key)
                current = json.loads(raw.decode("utf-8")) if raw is not None else None
                if isinstance(current, dict):
                    hard_exp = current.get("hard_expires_at")
                    if hard_exp is not None and now >= float(hard_exp):
                        current = None
                updated = mutator(current, now)
                if updated is None:
                    self._record_op(namespace, (time.perf_counter() - started) * 1000)
                    return None
                ttl = self._effective_session_ttl(updated, now)
                if ttl <= 0:
                    self._client.delete(key)
                    self._record_op(namespace, (time.perf_counter() - started) * 1000)
                    return None
                encoded = json.dumps(
                    updated, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
                if len(encoded) > self.max_value_bytes:
                    self._inc(namespace, "skips")
                    raise ValueError(
                        f"State payload for {namespace} exceeds {self.max_value_bytes} bytes"
                    )
                self._client.set(key, encoded, ex=ttl)
                elapsed_ms = (time.perf_counter() - started) * 1000
                self._record_op(namespace, elapsed_ms)
                self._inc(namespace, "writes")
                return updated
        except (RedisUnavailableError, ValueError):
            raise
        except Exception as exc:
            self._record_error(namespace, "cas", exc, started)
            raise RedisUnavailableError(f"Redis unavailable during {namespace} update") from exc

    def get_session(self, session_key: str, *, touch: bool = True) -> Optional[dict]:
        """Read temporary session metadata, refreshing sliding TTL while respecting hard cap."""
        if self._client is None:
            return None
        key = self._session_key(session_key)
        started = time.perf_counter()
        try:
            raw = self._client.get(key)
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._record_op("session", elapsed_ms)
            profile_duration_ms("cache.redis.get_session_ms", elapsed_ms)
            if raw is None:
                self._inc("session", "misses")
                return None
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                self._inc("session", "misses")
                return None
            now = time.time()
            hard_exp = data.get("hard_expires_at")
            if hard_exp is not None and now >= float(hard_exp):
                try:
                    self._client.delete(key)
                except Exception:
                    pass
                self._inc("session", "misses")
                return None
            self._inc("session", "hits")
            if not touch:
                return data
            # Refresh sliding TTL without overwriting concurrent mutations.
            ttl = self._effective_session_ttl(data, now)
            if ttl > 0:
                try:
                    self._client.expire(key, ttl)
                except Exception:
                    pass
            return data
        except Exception as exc:
            self._record_error("session", "get", exc, started)
            raise RedisUnavailableError("Redis unavailable during session lookup") from exc

    def mutate_session(
        self,
        session_key: str,
        mutator: Callable[[dict, float], dict],
    ) -> dict:
        """Atomically create or update temporary session metadata in Redis."""
        if self._client is None:
            raise RedisUnavailableError("Redis client is not configured")
        session_hash = canonical_hash(session_key)
        key = self._session_key(session_key)

        def _apply(current: Optional[dict], now: float) -> Optional[dict]:
            if current is None:
                base = {
                    "version": 0,
                    "session_hash": session_hash,
                    "created_at": now,
                    "last_activity_at": now,
                    "hard_expires_at": now + self.session_max_lifetime_seconds,
                    "next_repo_id": 1,
                    "repos": {},
                }
            else:
                base = dict(current)
                base.setdefault("created_at", now)
                base.setdefault(
                    "hard_expires_at",
                    float(base["created_at"]) + self.session_max_lifetime_seconds,
                )
                base.setdefault("next_repo_id", 1)
                base["repos"] = dict(base.get("repos") or {})
            updated = dict(mutator(base, now))
            updated["session_hash"] = session_hash
            updated["last_activity_at"] = now
            updated["version"] = int(base.get("version") or 0) + 1
            return updated

        result = self._cas_json_update("session", key, _apply)
        if result is None:
            raise RedisUnavailableError("Session expired before update could complete")
        return result

    def delete_session(self, session_key: str) -> bool:
        """Delete temporary session metadata and any bound conversation histories."""
        if self._client is None:
            return False
        key = self._session_key(session_key)
        started = time.perf_counter()
        try:
            raw = self._client.get(key)
            keys_to_delete = [key]
            if raw is not None:
                try:
                    data = json.loads(raw.decode("utf-8"))
                    repos = data.get("repos") or {}
                    for repo_id_str in repos:
                        try:
                            keys_to_delete.append(
                                self._conversation_key(session_key, int(repo_id_str))
                            )
                        except (TypeError, ValueError):
                            pass
                except Exception:
                    pass
            self._client.delete(*keys_to_delete)
            self._record_op("session", (time.perf_counter() - started) * 1000)
            self._inc("session", "invalidations")
            return True
        except Exception as exc:
            self._record_error("session", "delete", exc, started)
            raise RedisUnavailableError("Redis unavailable during session deletion") from exc

    def get_conversation(
        self,
        session_key: str,
        repo_id: int,
        *,
        touch: bool = False,
    ) -> Optional[dict]:
        """Read bounded conversation history for (session, repo_id) from Redis."""
        if self._client is None:
            return None
        key = self._conversation_key(session_key, repo_id)
        started = time.perf_counter()
        try:
            raw = self._client.get(key)
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._record_op("conversation", elapsed_ms)
            profile_duration_ms("cache.redis.get_conversation_ms", elapsed_ms)
            if raw is None:
                self._inc("conversation", "misses")
                return None
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                self._inc("conversation", "misses")
                return None
            now = time.time()
            hard_exp = data.get("hard_expires_at")
            if hard_exp is not None and now >= float(hard_exp):
                try:
                    self._client.delete(key)
                except Exception:
                    pass
                self._inc("conversation", "misses")
                return None
            self._inc("conversation", "hits")
            if touch:
                ttl = self._effective_session_ttl(data, now)
                if ttl > 0:
                    try:
                        self._client.expire(key, ttl)
                    except Exception:
                        pass
            return data
        except Exception as exc:
            self._record_error("conversation", "get", exc, started)
            raise RedisUnavailableError("Redis unavailable during conversation lookup") from exc

    def append_conversation_turn(
        self,
        session_key: str,
        repo_id: int,
        *,
        request_id: Optional[str],
        user_text: str,
        assistant_text: str,
        repository_key: str,
        branch: str,
        source_revision: Optional[str],
        cache_generation: Optional[str],
        session_hard_expires_at: Optional[float] = None,
        max_turns: Optional[int] = None,
        max_chars: Optional[int] = None,
    ) -> Optional[dict]:
        """Atomically append one finalized turn to temporary Redis conversation history."""
        if self._client is None:
            return None
        key = self._conversation_key(session_key, repo_id)
        session_hash = canonical_hash(session_key)
        turn_cap = max(1, int(max_turns or self.conversation_max_turns))
        char_cap = max(512, int(max_chars or self.conversation_max_chars))
        req_id = (request_id or "").strip() or None
        u_text = (user_text or "").strip()[:4000]
        a_text = (assistant_text or "").strip()[:8000]
        if not u_text or not a_text:
            return None

        def _apply(current: Optional[dict], now: float) -> Optional[dict]:
            if current is None:
                hard_exp = (
                    float(session_hard_expires_at)
                    if session_hard_expires_at is not None
                    else now + self.session_max_lifetime_seconds
                )
                state = {
                    "version": 0,
                    "session_hash": session_hash,
                    "repo_id": int(repo_id),
                    "repository_key": repository_key,
                    "branch": branch,
                    "source_revision": source_revision,
                    "cache_generation": cache_generation,
                    "created_at": now,
                    "last_activity_at": now,
                    "hard_expires_at": hard_exp,
                    "processed_request_ids": [],
                    "turns": [],
                }
            else:
                state = dict(current)
                state["turns"] = list(state.get("turns") or [])
                state["processed_request_ids"] = list(
                    state.get("processed_request_ids") or []
                )
                if session_hard_expires_at is not None:
                    state["hard_expires_at"] = min(
                        float(state.get("hard_expires_at") or session_hard_expires_at),
                        float(session_hard_expires_at),
                    )

            if req_id and req_id in state["processed_request_ids"]:
                # Idempotent retry: do not duplicate an already committed turn.
                state["last_activity_at"] = now
                return state

            turns = list(state["turns"])
            turns.append(
                {
                    "turn_id": req_id or f"turn-{int(now * 1000)}-{len(turns) + 1}",
                    "user": u_text,
                    "assistant": a_text,
                    "completed_at": now,
                    "source_revision": source_revision,
                    "cache_generation": cache_generation,
                }
            )
            turns = turns[-turn_cap:]
            while len(turns) > 1 and sum(
                len(t.get("user", "")) + len(t.get("assistant", "")) for t in turns
            ) > char_cap:
                turns.pop(0)

            processed = list(state["processed_request_ids"])
            if req_id:
                processed.append(req_id)
                processed = processed[-32:]

            state["turns"] = turns
            state["processed_request_ids"] = processed
            state["repository_key"] = repository_key
            state["branch"] = branch
            state["source_revision"] = source_revision
            state["cache_generation"] = cache_generation
            state["last_activity_at"] = now
            state["version"] = int(state.get("version") or 0) + 1
            return state

        return self._cas_json_update("conversation", key, _apply)

    def reset_conversation(
        self,
        session_key: str,
        *,
        repo_id: Optional[int] = None,
        repo_ids: Optional[list[int]] = None,
    ) -> bool:
        """Clear temporary conversation turns for New Chat without deleting repo data."""
        if self._client is None:
            return False
        targets: list[int] = []
        if repo_id is not None:
            targets.append(int(repo_id))
        if repo_ids:
            targets.extend(int(rid) for rid in repo_ids)
        if not targets:
            sess = self.get_session(session_key, touch=False)
            if sess and isinstance(sess.get("repos"), dict):
                for rid_str in sess["repos"]:
                    try:
                        targets.append(int(rid_str))
                    except (TypeError, ValueError):
                        pass
        if not targets:
            return True
        keys = [self._conversation_key(session_key, rid) for rid in set(targets)]
        started = time.perf_counter()
        try:
            self._client.delete(*keys)
            self._record_op("conversation", (time.perf_counter() - started) * 1000)
            self._inc("conversation", "invalidations")
            return True
        except Exception as exc:
            self._record_error("conversation", "reset", exc, started)
            raise RedisUnavailableError("Redis unavailable during conversation reset") from exc

    def check_rate_limit(
        self,
        bucket: str,
        key: str,
        limit_per_minute: int,
    ) -> tuple[str, bool]:
        """Atomic shared 60s sliding-window counter. Returns (backend_status, allowed)."""
        if limit_per_minute <= 0:
            return "ok", True
        if self._client is None:
            return "disabled", False

        now = time.time()
        window_size = 60
        cur_win = int(now // window_size)
        prev_win = cur_win - 1
        elapsed_fraction = (now % window_size) / float(window_size)
        cur_key = self._rate_limit_key(bucket, key, cur_win)
        prev_key = self._rate_limit_key(bucket, key, prev_win)
        ttl_seconds = window_size * 2 + 10

        started = time.perf_counter()
        try:
            eval_fn = getattr(self._client, "eval", None)
            if callable(eval_fn):
                allowed = bool(
                    int(
                        eval_fn(
                            _LUA_SLIDING_RATE_LIMIT,
                            2,
                            cur_key,
                            prev_key,
                            str(int(limit_per_minute)),
                            f"{elapsed_fraction:.6f}",
                            str(ttl_seconds),
                        )
                        or 0
                    )
                )
            else:
                # Minimal test client fallback without EVAL.
                cur_raw = self._client.get(cur_key)
                prev_raw = self._client.get(prev_key)
                cur_val = int(cur_raw) if cur_raw is not None else 0
                prev_val = int(prev_raw) if prev_raw is not None else 0
                weighted = cur_val + prev_val * (1.0 - elapsed_fraction)
                if weighted >= limit_per_minute:
                    allowed = False
                else:
                    nxt = self._client.incr(cur_key)
                    if nxt == 1:
                        self._client.expire(cur_key, ttl_seconds)
                    allowed = True
            self._record_op("rate_limit", (time.perf_counter() - started) * 1000)
            return "ok", allowed
        except Exception as exc:
            self._record_error("rate_limit", "check", exc, started)
            return "unavailable", False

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
