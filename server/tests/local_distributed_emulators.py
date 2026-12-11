"""Pure-Python localhost TCP/HTTP emulators for distributed Phase 5 integration tests.

IMPORTANT: These are deterministic local test servers (RESP2 Redis subset, Qdrant REST subset,
S3 REST/XML subset, and SageMaker HTTP runtime subset) used to validate multi-process replicas,
concurrency, snapshot publication, and failure injection without touching production AWS/Qdrant/Redis.
"""

from __future__ import annotations

import hashlib
import heapq
import html
import json
import math
import socket
import socketserver
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np


# ---------------------------------------------------------------------------
# Pure-Python TCP RESP2 Redis Emulator (with WATCH/MULTI/EXEC + Phase 5 Lua)
# ---------------------------------------------------------------------------


def _encode_resp(value: Any) -> bytes:
    if value is None:
        return b"$-1\r\n"
    if isinstance(value, Exception):
        return f"-{value}\r\n".encode("utf-8")
    if isinstance(value, bool):
        return f":{1 if value else 0}\r\n".encode("utf-8")
    if isinstance(value, int):
        return f":{value}\r\n".encode("utf-8")
    if isinstance(value, bytes):
        return f"${len(value)}\r\n".encode("utf-8") + value + b"\r\n"
    if isinstance(value, str):
        raw = value.encode("utf-8")
        return f"${len(raw)}\r\n".encode("utf-8") + raw + b"\r\n"
    if isinstance(value, list):
        parts = [f"*{len(value)}\r\n".encode("utf-8")]
        for item in value:
            parts.append(_encode_resp(item))
        return b"".join(parts)
    raw = str(value).encode("utf-8")
    return f"${len(raw)}\r\n".encode("utf-8") + raw + b"\r\n"


class _SimpleStatus(str):
    pass


def _encode_status(status: str) -> bytes:
    return f"+{status}\r\n".encode("utf-8")


class _RespReader:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buf = bytearray()

    def _read_more(self) -> None:
        chunk = self.sock.recv(65536)
        if not chunk:
            raise EOFError("Client closed connection")
        self.buf.extend(chunk)

    def read_line(self) -> bytes:
        while True:
            idx = self.buf.find(b"\r\n")
            if idx != -1:
                line = bytes(self.buf[:idx])
                del self.buf[: idx + 2]
                return line
            self._read_more()

    def read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            self._read_more()
        data = bytes(self.buf[:n])
        del self.buf[:n]
        return data

    def read_command(self) -> Optional[List[bytes]]:
        try:
            first = self.read_line()
        except EOFError:
            return None
        if not first:
            return None
        if first.startswith(b"*"):
            count = int(first[1:])
            if count <= 0:
                return []
            args: List[bytes] = []
            for _ in range(count):
                hdr = self.read_line()
                if not hdr.startswith(b"$"):
                    raise ValueError(f"Expected bulk string, got {hdr!r}")
                length = int(hdr[1:])
                if length < 0:
                    args.append(b"")
                else:
                    payload = self.read_exact(length)
                    crlf = self.read_exact(2)
                    if crlf != b"\r\n":
                        raise ValueError("Invalid bulk terminator")
                    args.append(payload)
            return args
        # Inline command fallback
        return [tok for tok in first.split()]


class LocalRedisServer:
    """Thread-safe RESP2 TCP server supporting CAS WATCH/MULTI/EXEC and fault injection."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.host = host
        self._lock = threading.RLock()
        self._data: Dict[str, Tuple[bytes, Optional[float]]] = {}
        self._key_versions: Dict[str, int] = {}
        self._outage = False
        self._active_sockets: List[socket.socket] = []
        self._commands_executed = 0

        server_ref = self

        class _Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                with server_ref._lock:
                    server_ref._active_sockets.append(self.request)
                reader = _RespReader(self.request)
                watched: Dict[str, int] = {}
                in_multi = False
                queued: List[List[bytes]] = []
                dirty_watch = False
                try:
                    while True:
                        cmd = reader.read_command()
                        if cmd is None:
                            break
                        if not cmd:
                            continue
                        if server_ref._outage:
                            self.request.sendall(b"-ERR Redis outage simulated\r\n")
                            continue

                        op = cmd[0].decode("utf-8", errors="replace").upper()
                        if op == "MULTI":
                            in_multi = True
                            queued = []
                            self.request.sendall(_encode_status("OK"))
                            continue
                        if op == "DISCARD":
                            in_multi = False
                            queued = []
                            watched.clear()
                            dirty_watch = False
                            self.request.sendall(_encode_status("OK"))
                            continue
                        if op == "EXEC":
                            if not in_multi:
                                self.request.sendall(b"-ERR EXEC without MULTI\r\n")
                                continue
                            with server_ref._lock:
                                if dirty_watch or any(
                                    server_ref._current_version(k) != v
                                    for k, v in watched.items()
                                ):
                                    in_multi = False
                                    queued = []
                                    watched.clear()
                                    dirty_watch = False
                                    self.request.sendall(b"*-1\r\n")
                                    continue
                                results = [
                                    server_ref._execute_unlocked(q) for q in queued
                                ]
                                in_multi = False
                                queued = []
                                watched.clear()
                                dirty_watch = False
                            self.request.sendall(server_ref._encode_multi_results(results))
                            continue

                        if in_multi and op not in {"WATCH", "UNWATCH", "QUIT"}:
                            queued.append(cmd)
                            self.request.sendall(_encode_status("QUEUED"))
                            continue

                        if op == "WATCH":
                            with server_ref._lock:
                                for raw_key in cmd[1:]:
                                    key = raw_key.decode("utf-8", errors="replace")
                                    watched[key] = server_ref._current_version(key)
                            self.request.sendall(_encode_status("OK"))
                            continue
                        if op == "UNWATCH":
                            watched.clear()
                            dirty_watch = False
                            self.request.sendall(_encode_status("OK"))
                            continue

                        resp = server_ref._dispatch(cmd)
                        if isinstance(resp, _SimpleStatus):
                            self.request.sendall(_encode_status(str(resp)))
                        else:
                            self.request.sendall(_encode_resp(resp))
                        if op == "QUIT":
                            break
                except (EOFError, OSError):
                    pass
                finally:
                    with server_ref._lock:
                        if self.request in server_ref._active_sockets:
                            server_ref._active_sockets.remove(self.request)

        class _ThreadedTCP(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._tcp = _ThreadedTCP((host, port), _Handler)
        self.port = self._tcp.server_address[1]
        self.url = f"redis://{self.host}:{self.port}/0"
        self._thread = threading.Thread(target=self._tcp.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._close_all_clients()
        self._tcp.shutdown()
        self._tcp.server_close()

    def _close_all_clients(self) -> None:
        with self._lock:
            socks = list(self._active_sockets)
        for s in socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass

    def set_outage(self, active: bool) -> None:
        with self._lock:
            self._outage = bool(active)
        if active:
            self._close_all_clients()

    def simulate_restart(self, *, clear: bool = True) -> None:
        self._close_all_clients()
        with self._lock:
            if clear:
                self._data.clear()
                self._key_versions.clear()

    def evict_keys_with_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in list(self._data.keys()) if prefix in k]
            for k in keys:
                self._data.pop(k, None)
                self._bump_version(k)
            return len(keys)

    def count_keys(self, substring: Optional[str] = None) -> int:
        with self._lock:
            self._purge_expired_all()
            if not substring:
                return len(self._data)
            return sum(1 for k in self._data if substring in k)

    def dump_keys(self) -> Dict[str, bytes]:
        with self._lock:
            self._purge_expired_all()
            return {k: v[0] for k, v in self._data.items()}

    def _current_version(self, key: str) -> int:
        self._purge_if_expired(key)
        return self._key_versions.get(key, 0)

    def _bump_version(self, key: str) -> None:
        self._key_versions[key] = self._key_versions.get(key, 0) + 1

    def _purge_if_expired(self, key: str) -> None:
        entry = self._data.get(key)
        if entry is None:
            return
        _, exp = entry
        if exp is not None and time.time() >= exp:
            self._data.pop(key, None)
            self._bump_version(key)

    def _purge_expired_all(self) -> None:
        now = time.time()
        for k in list(self._data.keys()):
            _, exp = self._data[k]
            if exp is not None and now >= exp:
                self._data.pop(k, None)
                self._bump_version(k)

    def _encode_multi_results(self, results: List[Any]) -> bytes:
        parts = [f"*{len(results)}\r\n".encode("utf-8")]
        for item in results:
            if isinstance(item, _SimpleStatus):
                parts.append(_encode_status(str(item)))
            else:
                parts.append(_encode_resp(item))
        return b"".join(parts)

    def _dispatch(self, cmd: List[bytes]) -> Any:
        with self._lock:
            return self._execute_unlocked(cmd)

    @staticmethod
    def _s(raw: bytes) -> str:
        return raw.decode("utf-8", errors="replace")

    def _execute_unlocked(self, cmd: List[bytes]) -> Any:
        self._commands_executed += 1
        op = self._s(cmd[0]).upper()
        if op == "PING":
            return _SimpleStatus("PONG") if len(cmd) == 1 else cmd[1]
        if op == "QUIT":
            return _SimpleStatus("OK")
        if op in {"CLIENT", "SELECT"}:
            return _SimpleStatus("OK")
        if op == "HELLO":
            return RuntimeError("ERR unknown command 'HELLO'")
        if op == "INFO":
            return "redis_version:7.2.0\r\nmaxmemory_policy:allkeys-lru\r\n"
        if op == "FLUSHDB" or op == "FLUSHALL":
            for k in list(self._data.keys()):
                self._bump_version(k)
            self._data.clear()
            return _SimpleStatus("OK")
        if op == "GET":
            key = self._s(cmd[1])
            self._purge_if_expired(key)
            entry = self._data.get(key)
            return None if entry is None else entry[0]
        if op == "MGET":
            out = []
            for raw_k in cmd[1:]:
                key = self._s(raw_k)
                self._purge_if_expired(key)
                entry = self._data.get(key)
                out.append(None if entry is None else entry[0])
            return out
        if op == "SET":
            key, val = self._s(cmd[1]), cmd[2]
            self._purge_if_expired(key)
            opts = [self._s(x) for x in cmd[3:]]
            nx = False
            xx = False
            exp_ts: Optional[float] = None
            i = 0
            while i < len(opts):
                opt = opts[i].upper()
                if opt == "NX":
                    nx = True
                elif opt == "XX":
                    xx = True
                elif opt == "EX":
                    i += 1
                    exp_ts = time.time() + max(0.0, float(opts[i]))
                elif opt == "PX":
                    i += 1
                    exp_ts = time.time() + max(0.0, float(opts[i]) / 1000.0)
                elif opt == "KEEPTTL":
                    prev = self._data.get(key)
                    if prev is not None:
                        exp_ts = prev[1]
                i += 1
            exists = key in self._data
            if nx and exists:
                return None
            if xx and not exists:
                return None
            self._data[key] = (val, exp_ts)
            self._bump_version(key)
            return _SimpleStatus("OK")
        if op in {"DEL", "UNLINK"}:
            deleted = 0
            for raw_k in cmd[1:]:
                key = self._s(raw_k)
                self._purge_if_expired(key)
                if key in self._data:
                    self._data.pop(key, None)
                    self._bump_version(key)
                    deleted += 1
            return deleted
        if op == "EXISTS":
            count = 0
            for raw_k in cmd[1:]:
                key = self._s(raw_k)
                self._purge_if_expired(key)
                if key in self._data:
                    count += 1
            return count
        if op in {"EXPIRE", "PEXPIRE"}:
            key = self._s(cmd[1])
            self._purge_if_expired(key)
            entry = self._data.get(key)
            if entry is None:
                return 0
            ttl = float(self._s(cmd[2]))
            if op == "PEXPIRE":
                ttl /= 1000.0
            self._data[key] = (entry[0], time.time() + max(0.0, ttl))
            self._bump_version(key)
            return 1
        if op in {"TTL", "PTTL"}:
            key = self._s(cmd[1])
            self._purge_if_expired(key)
            entry = self._data.get(key)
            if entry is None:
                return -2
            if entry[1] is None:
                return -1
            rem = max(0.0, entry[1] - time.time())
            return int(rem * 1000.0) if op == "PTTL" else int(math.ceil(rem))
        if op in {"INCR", "DECR"}:
            key = self._s(cmd[1])
            self._purge_if_expired(key)
            entry = self._data.get(key)
            cur = int(entry[0]) if entry is not None else 0
            nxt = cur + (1 if op == "INCR" else -1)
            self._data[key] = (str(nxt).encode("utf-8"), entry[1] if entry is not None else None)
            self._bump_version(key)
            return nxt
        if op == "KEYS":
            self._purge_expired_all()
            pattern = self._s(cmd[1])
            if pattern == "*":
                return sorted(self._data.keys())
            sub = pattern.strip("*")
            return sorted(k for k in self._data.keys() if sub in k)
        if op == "EVALSHA":
            return RuntimeError("NOSCRIPT No matching script")
        if op == "EVAL":
            script = self._s(cmd[1])
            numkeys = int(self._s(cmd[2]))
            keys = [self._s(k) for k in cmd[3 : 3 + numkeys]]
            argv = [self._s(a) for a in cmd[3 + numkeys :]]
            if "redis.call('del', KEYS[1])" in script:
                k, owner = keys[0], argv[0]
                self._purge_if_expired(k)
                cur = self._data.get(k)
                if cur is not None and cur[0] == owner.encode("utf-8"):
                    self._data.pop(k, None)
                    self._bump_version(k)
                    return 1
                return 0
            if "redis.call('expire', KEYS[1], tonumber(ARGV[2]))" in script:
                k, owner, ttl = keys[0], argv[0], float(argv[1])
                self._purge_if_expired(k)
                cur = self._data.get(k)
                if cur is not None and cur[0] == owner.encode("utf-8"):
                    self._data[k] = (cur[0], time.time() + ttl)
                    self._bump_version(k)
                    return 1
                return 0
            if "elapsed_fraction" in script:
                cur_key, prev_key = keys[0], keys[1]
                limit = float(argv[0])
                elapsed_fraction = float(argv[1])
                ttl_seconds = float(argv[2])
                self._purge_if_expired(cur_key)
                self._purge_if_expired(prev_key)
                cur_val = self._data.get(cur_key)
                prev_val = self._data.get(prev_key)
                cur_count = int(cur_val[0]) if cur_val is not None else 0
                prev_count = int(prev_val[0]) if prev_val is not None else 0
                weighted = cur_count + prev_count * (1.0 - elapsed_fraction)
                if weighted >= limit:
                    return 0
                nxt = cur_count + 1
                exp = (time.time() + ttl_seconds) if cur_val is None else cur_val[1]
                self._data[cur_key] = (str(nxt).encode("utf-8"), exp)
                self._bump_version(cur_key)
                return 1
            if "payload.owner_expires_at = now_s + tonumber(ARGV[3])" in script:
                import json

                identity_key = keys[0]
                payload_raw, job_ttl, owner_ttl, reuse_completed, prefix, source_revision, config_sig = argv
                now = time.time()
                self._purge_if_expired(identity_key)
                current_id_entry = self._data.get(identity_key)
                if current_id_entry is not None:
                    current_id = current_id_entry[0].decode("utf-8")
                    current_key = prefix + current_id
                    self._purge_if_expired(current_key)
                    current_entry = self._data.get(current_key)
                    if current_entry is not None:
                        current = json.loads(current_entry[0].decode("utf-8"))
                        active = current.get("status") in {"queued", "indexing"} and float(current.get("owner_expires_at") or 0) > now
                        reusable = (reuse_completed == "1" and current.get("status") == "completed"
                                    and current.get("cache_generation")
                                    and current.get("source_revision") == source_revision
                                    and current.get("index_config_signature") == config_sig)
                        if active or reusable:
                            incoming = json.loads(payload_raw)
                            current["session_hashes"] = sorted(set(current.get("session_hashes", [])) | set(incoming.get("session_hashes", [])))
                            if active:
                                self._data[current_key] = (json.dumps(current, separators=(",", ":")).encode(), now + float(job_ttl))
                                self._bump_version(current_key)
                            return [0, json.dumps(current, separators=(",", ":")).encode()]
                payload = json.loads(payload_raw)
                payload.setdefault("created_at", str(now))
                payload["updated_at"] = str(now)
                payload["owner_expires_at"] = now + float(owner_ttl)
                encoded = json.dumps(payload, separators=(",", ":")).encode()
                self._data[prefix + payload["job_id"]] = (encoded, now + float(job_ttl))
                self._bump_version(prefix + payload["job_id"])
                self._data[identity_key] = (str(payload["job_id"]).encode(), now + float(job_ttl))
                self._bump_version(identity_key)
                return [1, encoded]
            if "job.owner_expires_at = now_s + tonumber(ARGV[5])" in script:
                import json

                job_key = keys[0]
                job_id, owner_token, updates_raw, renew_mode, renew_ttl, job_ttl = argv
                now = time.time()
                self._purge_if_expired(job_key)
                current_entry = self._data.get(job_key)
                if current_entry is None:
                    return [0, b""]
                job = json.loads(current_entry[0].decode("utf-8"))
                if (job.get("job_id") != job_id or job.get("owner_token") != owner_token
                        or float(job.get("owner_expires_at") or 0) <= now
                        or job.get("status") not in {"queued", "indexing"}):
                    return [0, current_entry[0]]
                job.update(json.loads(updates_raw))
                job["updated_at"] = str(now)
                if renew_mode == "renew":
                    job["owner_expires_at"] = now + float(renew_ttl)
                if job.get("status") in {"completed", "failed", "interrupted"}:
                    job["owner_expires_at"] = 0
                encoded = json.dumps(job, separators=(",", ":")).encode()
                self._data[job_key] = (encoded, now + float(job_ttl))
                self._bump_version(job_key)
                return [1, encoded]
            return RuntimeError("ERR unsupported test Lua script")
        return RuntimeError(f"ERR unsupported test command '{op}'")


# ---------------------------------------------------------------------------
# Pure-Python HTTP Qdrant REST Emulator
# ---------------------------------------------------------------------------


def _matches_condition(payload: dict, cond: dict) -> bool:
    if "is_null" in cond and isinstance(cond["is_null"], dict):
        key = cond["is_null"].get("key")
        return payload.get(key) is None
    if "must" in cond or "should" in cond or "must_not" in cond:
        return _matches_filter(payload, cond)
    key = cond.get("key")
    match = cond.get("match") or {}
    val = payload.get(key)
    if "value" in match:
        return val == match["value"]
    if "any" in match:
        return val in match["any"]
    return True


def _matches_filter(payload: dict, flt: Optional[dict]) -> bool:
    if not flt:
        return True
    for cond in flt.get("must") or []:
        if not _matches_condition(payload, cond):
            return False
    should = flt.get("should") or []
    if should and not any(_matches_condition(payload, cond) for cond in should):
        return False
    for cond in flt.get("must_not") or []:
        if _matches_condition(payload, cond):
            return False
    return True


class LocalQdrantServer:
    """Thread-safe HTTP Qdrant emulator implementing exact REST routes used by QdrantVectorStore."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.host = host
        self._lock = threading.RLock()
        self._collections: Dict[str, Dict[str, Any]] = {}
        self._outage = False
        self._fail_upsert_after_calls: Optional[int] = None
        self.metrics: Dict[str, int] = {
            "scroll_calls": 0,
            "upsert_calls": 0,
            "query_calls": 0,
            "delete_calls": 0,
            "set_payload_calls": 0,
            "count_calls": 0,
        }

        srv_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, payload: dict) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict:
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 0:
                    return {}
                return json.loads(self.rfile.read(n).decode("utf-8"))

            def do_GET(self) -> None:
                if srv_ref._outage:
                    self._send_json(503, {"status": {"error": "Qdrant outage simulated"}})
                    return
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/")
                if path == "/collections":
                    with srv_ref._lock:
                        cols = [{"name": name} for name in sorted(srv_ref._collections)]
                    self._send_json(200, {"result": {"collections": cols}, "status": "ok", "time": 0.0})
                    return
                if path.startswith("/collections/") and path.endswith("/exists"):
                    col = unquote(path.split("/collections/", 1)[1].rsplit("/exists", 1)[0])
                    with srv_ref._lock:
                        exists = col in srv_ref._collections
                    self._send_json(200, {"result": {"exists": exists}, "status": "ok", "time": 0.0})
                    return
                if path.startswith("/collections/"):
                    col = unquote(path.split("/collections/", 1)[1])
                    with srv_ref._lock:
                        c = srv_ref._collections.get(col)
                        if c is None:
                            self._send_json(404, {"status": {"error": "Collection not found"}})
                            return
                        pts_count = len(c["points"])
                        vec_size = c["vector_size"]
                    self._send_json(
                        200,
                        {
                            "result": {
                                "status": "green",
                                "optimizer_status": "ok",
                                "vectors_count": pts_count,
                                "points_count": pts_count,
                                "indexed_vectors_count": pts_count,
                                "segments_count": 1,
                                "payload_schema": {
                                    field: {"data_type": "keyword", "points": pts_count}
                                    for field in sorted(c["indexes"])
                                },
                                "config": {
                                    "params": {
                                        "vectors": {"size": vec_size, "distance": "Cosine"}
                                    },
                                    "hnsw_config": {"m": 16, "ef_construct": 100, "full_scan_threshold": 10000},
                                    "optimizer_config": {
                                        "deleted_threshold": 0.2,
                                        "vacuum_min_vector_number": 1000,
                                        "default_segment_number": 0,
                                        "flush_interval_sec": 5,
                                    },
                                    "wal_config": {"wal_capacity_mb": 32, "wal_segments_ahead": 0},
                                },
                            },
                            "status": "ok",
                            "time": 0.0,
                        },
                    )
                    return
                self._send_json(404, {"status": {"error": f"Unknown path {path}"}})

            def do_PUT(self) -> None:
                if srv_ref._outage:
                    self._send_json(503, {"status": {"error": "Qdrant outage simulated"}})
                    return
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/")
                body = self._read_json()

                if path.endswith("/index"):
                    col = unquote(path.split("/collections/", 1)[1].rsplit("/index", 1)[0])
                    field = body.get("field_name")
                    with srv_ref._lock:
                        c = srv_ref._collections.get(col)
                        if c is not None and field:
                            c["indexes"].add(field)
                    self._send_json(
                        200,
                        {"result": {"operation_id": 1, "status": "completed"}, "status": "ok", "time": 0.0},
                    )
                    return

                if path.endswith("/points"):
                    col = unquote(path.split("/collections/", 1)[1].rsplit("/points", 1)[0])
                    with srv_ref._lock:
                        srv_ref.metrics["upsert_calls"] += 1
                        if srv_ref._fail_upsert_after_calls is not None:
                            if srv_ref._fail_upsert_after_calls <= 0:
                                self._send_json(500, {"status": {"error": "Injected Qdrant write failure"}})
                                return
                            srv_ref._fail_upsert_after_calls -= 1
                        c = srv_ref._collections.get(col)
                        if c is None:
                            self._send_json(404, {"status": {"error": "Collection not found"}})
                            return
                        for pt in body.get("points") or []:
                            pid = str(pt["id"])
                            vec = np.asarray(pt["vector"], dtype="float32")
                            norm = float(np.linalg.norm(vec))
                            if norm > 0:
                                vec = vec / norm
                            c["points"][pid] = {
                                "id": pid,
                                "vector": vec,
                                "payload": dict(pt.get("payload") or {}),
                            }
                    self._send_json(
                        200,
                        {"result": {"operation_id": 1, "status": "completed"}, "status": "ok", "time": 0.0},
                    )
                    return

                if path.startswith("/collections/") and path.endswith("/exists"):
                    col = unquote(path.split("/collections/", 1)[1].rsplit("/exists", 1)[0])
                    with srv_ref._lock:
                        exists = col in srv_ref._collections
                    self._send_json(200, {"result": {"exists": exists}, "status": "ok", "time": 0.0})
                    return
                if path.startswith("/collections/"):
                    col = unquote(path.split("/collections/", 1)[1])
                    vectors = body.get("vectors") or {}
                    size = int(vectors.get("size") or 64)
                    with srv_ref._lock:
                        srv_ref._collections.setdefault(
                            col,
                            {"vector_size": size, "points": {}, "indexes": set()},
                        )
                    self._send_json(200, {"result": True, "status": "ok", "time": 0.0})
                    return

                self._send_json(404, {"status": {"error": f"Unknown path {path}"}})

            def do_POST(self) -> None:
                if srv_ref._outage:
                    self._send_json(503, {"status": {"error": "Qdrant outage simulated"}})
                    return
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/")
                body = self._read_json()
                parts = path.split("/")
                if len(parts) < 3 or parts[1] != "collections":
                    self._send_json(404, {"status": {"error": f"Unknown path {path}"}})
                    return
                col = unquote(parts[2])

                with srv_ref._lock:
                    c = srv_ref._collections.get(col)
                    if c is None:
                        self._send_json(404, {"status": {"error": "Collection not found"}})
                        return

                    if path.endswith("/points"):
                        ids = [str(pid) for pid in (body.get("ids") or [])]
                        with_vector = bool(body.get("with_vector", False))
                        with_payload = body.get("with_payload", True)
                        pts_out = []
                        for pid in ids:
                            pt = c["points"].get(pid)
                            if pt is None:
                                continue
                            item = {"id": pid}
                            if with_payload:
                                item["payload"] = dict(pt["payload"])
                            if with_vector:
                                item["vector"] = pt["vector"].tolist()
                            pts_out.append(item)
                        self._send_json(200, {"result": pts_out, "status": "ok", "time": 0.0})
                        return

                    if path.endswith("/points/scroll"):
                        srv_ref.metrics["scroll_calls"] += 1
                        flt = body.get("filter")
                        limit = int(body.get("limit") or 10)
                        offset_id = body.get("offset")
                        with_vector = bool(body.get("with_vector", False))
                        with_payload = body.get("with_payload", True)
                        matched_ids = sorted(
                            pid
                            for pid, pt in c["points"].items()
                            if _matches_filter(pt["payload"], flt)
                        )
                        start_idx = 0
                        if offset_id is not None:
                            offset_str = str(offset_id)
                            for i, pid in enumerate(matched_ids):
                                if pid >= offset_str:
                                    start_idx = i
                                    break
                            else:
                                start_idx = len(matched_ids)
                        page_ids = matched_ids[start_idx : start_idx + limit]
                        next_off = (
                            matched_ids[start_idx + limit]
                            if start_idx + limit < len(matched_ids)
                            else None
                        )
                        pts_out = []
                        for pid in page_ids:
                            pt = c["points"][pid]
                            item: Dict[str, Any] = {"id": pid}
                            if with_payload:
                                item["payload"] = dict(pt["payload"])
                            if with_vector:
                                item["vector"] = pt["vector"].tolist()
                            pts_out.append(item)
                        self._send_json(
                            200,
                            {
                                "result": {"points": pts_out, "next_page_offset": next_off},
                                "status": "ok",
                                "time": 0.0,
                            },
                        )
                        return

                    if path.endswith("/points/query"):
                        srv_ref.metrics["query_calls"] += 1
                        q = body.get("query") or {}
                        q_vec_raw = q.get("nearest") if isinstance(q, dict) else q
                        q_vec = np.asarray(q_vec_raw, dtype="float32")
                        q_norm = float(np.linalg.norm(q_vec))
                        if q_norm > 0:
                            q_vec = q_vec / q_norm
                        flt = body.get("filter")
                        limit = int(body.get("limit") or 10)
                        score_threshold = body.get("score_threshold")
                        scored: List[Tuple[float, str, dict]] = []
                        for pid, pt in c["points"].items():
                            if not _matches_filter(pt["payload"], flt):
                                continue
                            sim = float(np.dot(q_vec, pt["vector"]))
                            if score_threshold is not None and sim < float(score_threshold):
                                continue
                            scored.append((sim, pid, pt))
                        top = heapq.nlargest(limit, scored, key=lambda x: x[0])
                        pts_out = [
                            {
                                "id": pid,
                                "version": 1,
                                "score": sim,
                                "payload": dict(pt["payload"]),
                            }
                            for sim, pid, pt in top
                        ]
                        self._send_json(200, {"result": {"points": pts_out}, "status": "ok", "time": 0.0})
                        return

                    if path.endswith("/points/payload"):
                        srv_ref.metrics["set_payload_calls"] += 1
                        updates = dict(body.get("payload") or {})
                        target_ids = body.get("points")
                        flt = body.get("filter")
                        if target_ids is not None:
                            for pid in target_ids:
                                pt = c["points"].get(str(pid))
                                if pt is not None:
                                    pt["payload"].update(updates)
                        elif flt is not None:
                            for pt in c["points"].values():
                                if _matches_filter(pt["payload"], flt):
                                    pt["payload"].update(updates)
                        self._send_json(
                            200,
                            {"result": {"operation_id": 1, "status": "completed"}, "status": "ok", "time": 0.0},
                        )
                        return

                    if path.endswith("/points/count"):
                        srv_ref.metrics["count_calls"] += 1
                        flt = body.get("filter")
                        cnt = sum(
                            1
                            for pt in c["points"].values()
                            if _matches_filter(pt["payload"], flt)
                        )
                        self._send_json(200, {"result": {"count": cnt}, "status": "ok", "time": 0.0})
                        return

                    if path.endswith("/points/delete"):
                        srv_ref.metrics["delete_calls"] += 1
                        flt = body.get("filter")
                        target_ids = body.get("points")
                        if target_ids is not None:
                            for pid in target_ids:
                                c["points"].pop(str(pid), None)
                        elif flt is not None:
                            for pid in list(c["points"].keys()):
                                if _matches_filter(c["points"][pid]["payload"], flt):
                                    c["points"].pop(pid, None)
                        self._send_json(
                            200,
                            {"result": {"operation_id": 1, "status": "completed"}, "status": "ok", "time": 0.0},
                        )
                        return

                self._send_json(404, {"status": {"error": f"Unknown path {path}"}})

        self._http = ThreadingHTTPServer((host, port), _Handler)
        self.port = self._http.server_address[1]
        self.url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()

    def set_outage(self, active: bool) -> None:
        with self._lock:
            self._outage = bool(active)

    def fail_next_upsert(self, after_calls: int = 0) -> None:
        with self._lock:
            self._fail_upsert_after_calls = max(0, int(after_calls))

    def clear_upsert_failure(self) -> None:
        with self._lock:
            self._fail_upsert_after_calls = None

    def get_points(self, collection: str) -> List[dict]:
        with self._lock:
            c = self._collections.get(collection)
            if c is None:
                return []
            return [
                {"id": pid, "payload": dict(pt["payload"])}
                for pid, pt in c["points"].items()
            ]


# ---------------------------------------------------------------------------
# Pure-Python HTTP S3-Compatible REST/XML Emulator
# ---------------------------------------------------------------------------


class LocalS3Server:
    """Thread-safe S3 HTTP path-style server supporting PutObject IfNoneMatch='*' & fault injection."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.host = host
        self._lock = threading.RLock()
        self._objects: Dict[Tuple[str, str], bytes] = {}
        self._outage = False
        self.metrics: Dict[str, int] = {
            "puts": 0,
            "gets": 0,
            "heads": 0,
            "deletes": 0,
            "lists": 0,
            "precondition_failures": 0,
        }

        srv_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _parse_bucket_key(self) -> Tuple[str, str]:
                parsed = urlparse(self.path)
                trimmed = parsed.path.lstrip("/")
                if "/" in trimmed:
                    bucket, key = trimmed.split("/", 1)
                else:
                    bucket, key = trimmed, ""
                return unquote(bucket), unquote(key)

            def _send_bytes(self, status: int, body: bytes, content_type: str = "application/octet-stream", etag: Optional[str] = None) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if etag:
                    self.send_header("ETag", etag)
                self.end_headers()
                if self.command != "HEAD" and body:
                    self.wfile.write(body)

            def _send_error(self, status: int, code: str, message: str) -> None:
                xml = (
                    f"<Error><Code>{html.escape(code)}</Code>"
                    f"<Message>{html.escape(message)}</Message></Error>"
                ).encode("utf-8")
                self._send_bytes(status, xml, "application/xml")

            def _read_body(self) -> bytes:
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    chunks = bytearray()
                    while True:
                        line = self.rfile.readline().strip()
                        if not line:
                            break
                        size = int(line.split(b";", 1)[0], 16)
                        if size == 0:
                            self.rfile.readline()
                            break
                        chunks.extend(self.rfile.read(size))
                        self.rfile.read(2)
                    return bytes(chunks)
                n = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(n) if n > 0 else b""

            def do_HEAD(self) -> None:
                if srv_ref._outage:
                    self._send_error(503, "ServiceUnavailable", "S3 outage simulated")
                    return
                bucket, key = self._parse_bucket_key()
                with srv_ref._lock:
                    srv_ref.metrics["heads"] += 1
                    data = srv_ref._objects.get((bucket, key))
                if data is None:
                    self._send_bytes(404, b"")
                    return
                etag = hashlib.md5(data).hexdigest()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("ETag", f'"{etag}"')
                self.end_headers()

            def do_GET(self) -> None:
                if srv_ref._outage:
                    self._send_error(503, "ServiceUnavailable", "S3 outage simulated")
                    return
                parsed = urlparse(self.path)
                bucket, key = self._parse_bucket_key()
                if not key:
                    qs = parse_qs(parsed.query)
                    prefix = (qs.get("prefix") or [""])[0]
                    with srv_ref._lock:
                        srv_ref.metrics["lists"] += 1
                        keys = sorted(
                            k for (b, k) in srv_ref._objects.keys() if b == bucket and k.startswith(prefix)
                        )
                    items = "".join(
                        f"<Contents><Key>{html.escape(k)}</Key></Contents>" for k in keys
                    )
                    xml = (
                        f"<ListBucketResult xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\">"
                        f"<Name>{html.escape(bucket)}</Name><KeyCount>{len(keys)}</KeyCount>"
                        f"{items}</ListBucketResult>"
                    ).encode("utf-8")
                    self._send_bytes(200, xml, "application/xml")
                    return
                with srv_ref._lock:
                    srv_ref.metrics["gets"] += 1
                    data = srv_ref._objects.get((bucket, key))
                if data is None:
                    self._send_error(404, "NoSuchKey", "Key does not exist")
                    return
                etag = f'"{hashlib.md5(data).hexdigest()}"'
                self._send_bytes(200, data, "application/octet-stream", etag=etag)

            def do_PUT(self) -> None:
                if srv_ref._outage:
                    self._send_error(503, "ServiceUnavailable", "S3 outage simulated")
                    return
                data = self._read_body()
                bucket, key = self._parse_bucket_key()
                if_none_match = self.headers.get("If-None-Match")
                with srv_ref._lock:
                    if if_none_match == "*" and (bucket, key) in srv_ref._objects:
                        srv_ref.metrics["precondition_failures"] += 1
                        self._send_error(412, "PreconditionFailed", "Object already exists")
                        return
                    srv_ref.metrics["puts"] += 1
                    srv_ref._objects[(bucket, key)] = data
                etag = f'"{hashlib.md5(data).hexdigest()}"'
                self._send_bytes(200, b"", etag=etag)

            def do_DELETE(self) -> None:
                if srv_ref._outage:
                    self._send_error(503, "ServiceUnavailable", "S3 outage simulated")
                    return
                bucket, key = self._parse_bucket_key()
                with srv_ref._lock:
                    srv_ref.metrics["deletes"] += 1
                    srv_ref._objects.pop((bucket, key), None)
                self._send_bytes(204, b"")

        self._http = ThreadingHTTPServer((host, port), _Handler)
        self.port = self._http.server_address[1]
        self.url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()

    def set_outage(self, active: bool) -> None:
        with self._lock:
            self._outage = bool(active)

    def list_keys(self, bucket: str) -> List[str]:
        with self._lock:
            return sorted(k for (b, k) in self._objects if b == bucket)

    def get_object_bytes(self, bucket: str, key: str) -> Optional[bytes]:
        with self._lock:
            return self._objects.get((bucket, key))

    def put_object_bytes(self, bucket: str, key: str, data: bytes) -> None:
        with self._lock:
            self._objects[(bucket, key)] = data

    def delete_object(self, bucket: str, key: str) -> None:
        with self._lock:
            self._objects.pop((bucket, key), None)


# ---------------------------------------------------------------------------
# Pure-Python HTTP Inference Runtime Emulator (/invocations)
# ---------------------------------------------------------------------------


def _deterministic_embed(text: str, dim: int = 64) -> List[float]:
    vec = np.zeros(dim, dtype="float32")
    tokens = [tok for tok in text.lower().split() if tok]
    if not tokens:
        vec[0] = 1.0
        return vec.tolist()
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    else:
        vec[0] = 1.0
    return vec.tolist()


class LocalInferenceServer:
    """Thread-safe /invocations HTTP server providing deterministic embeddings and reranking."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, dim: int = 64):
        self.host = host
        self.dim = dim
        self._lock = threading.RLock()
        self.metrics: Dict[str, int] = {
            "embed_text_calls": 0,
            "embed_batch_calls": 0,
            "embed_batch_texts": 0,
            "rerank_calls": 0,
        }

        srv_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                action = req.get("action")
                payload = req.get("payload") or {}
                if action == "metadata":
                    out = {"embedding_dim": srv_ref.dim}
                elif action == "embed_text":
                    with srv_ref._lock:
                        srv_ref.metrics["embed_text_calls"] += 1
                    out = {"embedding": _deterministic_embed(str(payload.get("text") or ""), srv_ref.dim)}
                elif action == "embed_batch":
                    texts = list(payload.get("texts") or [])
                    with srv_ref._lock:
                        srv_ref.metrics["embed_batch_calls"] += 1
                        srv_ref.metrics["embed_batch_texts"] += len(texts)
                    out = {
                        "embeddings": [_deterministic_embed(str(t), srv_ref.dim) for t in texts],
                        "profile": {"mock_ms": 0.1},
                    }
                elif action == "score_relevance_batch":
                    with srv_ref._lock:
                        srv_ref.metrics["rerank_calls"] += 1
                    query_tokens = set(str(payload.get("query") or "").lower().split())
                    docs = list(payload.get("documents") or [])
                    scores = []
                    for doc in docs:
                        dtoks = set(str(doc).lower().split())
                        overlap = len(query_tokens & dtoks)
                        scores.append(min(0.99, 0.25 + 0.15 * overlap))
                    out = {"scores": scores}
                else:
                    self.send_response(400)
                    self.end_headers()
                    return
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._http = ThreadingHTTPServer((host, port), _Handler)
        self.port = self._http.server_address[1]
        self.url = f"http://{self.host}:{self.port}/invocations"
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()
