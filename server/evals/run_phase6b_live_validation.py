"""Phase 6B live single-task AWS functional, hydration, and ECS replacement validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import boto3
import httpx

EVALS_DIR = Path(__file__).resolve().parent
SERVER_DIR = EVALS_DIR.parent
RESULTS_DIR = EVALS_DIR / "results"
if str(EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR))
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from run_aws_baseline_benchmark import (  # noqa: E402
    DEFAULT_BACKEND_URL,
    DEFAULT_ECS_CLUSTER,
    DEFAULT_ECS_SERVICE,
    DEFAULT_FRONTEND_URL,
    _ensure_repo_indexed,
    _git_commit_sha,
    _load_secrets,
    _stream_sse_query,
    collect_aws_deployment_metadata,
    collect_cloudwatch_window,
    collect_redis_ssm_snapshot,
    fetch_cache_metrics,
)
from src.redis_cache import canonical_hash  # noqa: E402

DEFAULT_S3_BUCKET = "code-compass-prod-index-artifacts-592937488537"
DEFAULT_S3_PREFIX = "index-artifacts"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _save_json(filename: str, payload: dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _cache_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"namespaces": {}, "s3_artifacts": {}, "local_indexes": {}}
    ns_before = before.get("namespaces") or {}
    ns_after = after.get("namespaces") or {}
    for ns in sorted(set(ns_before) | set(ns_after)):
        b = ns_before.get(ns) or {}
        a = ns_after.get(ns) or {}
        delta = {}
        for k in ("hits", "misses", "writes", "skips", "errors", "ops"):
            d = (a.get(k) or 0) - (b.get(k) or 0)
            if d:
                delta[k] = d
        if "mean_ms" in a:
            delta["after_mean_ms"] = a.get("mean_ms")
            delta["after_max_ms"] = a.get("max_ms")
        if delta:
            out["namespaces"][ns] = delta

    sb = before.get("s3_artifacts") or {}
    sa = after.get("s3_artifacts") or {}
    for k in ("hits", "misses", "writes", "skips", "corrupt_or_incompatible", "errors", "bytes_uploaded", "bytes_downloaded"):
        out["s3_artifacts"][k] = (sa.get(k) or 0) - (sb.get(k) or 0)

    lb = before.get("local_indexes") or {}
    la = after.get("local_indexes") or {}
    for k in ("cached_snapshots", "total_estimated_bytes", "hits", "misses", "evictions", "deduped_hydrations"):
        out["local_indexes"][k] = (la.get(k) or 0) - (lb.get(k) or 0)
    out["local_indexes_after"] = la
    return out


def _wait_for_s3_generation_artifact(
    s3_client: Any,
    bucket: str,
    prefix: str,
    cache_generation: str,
    timeout_s: float = 20.0,
) -> Optional[dict[str, Any]]:
    deadline = time.perf_counter() + timeout_s
    needle = f"/{cache_generation}/"
    while time.perf_counter() < deadline:
        resp = s3_client.list_objects_v2(Bucket=bucket, Prefix=prefix)
        keys = [obj["Key"] for obj in resp.get("Contents", []) if needle in obj["Key"]]
        manifest_keys = [k for k in keys if k.endswith("/manifest.json")]
        bundle_keys = [k for k in keys if k.endswith("/bundle.zip")]
        if manifest_keys and bundle_keys:
            m_key = manifest_keys[0]
            b_key = bundle_keys[0]
            m_bytes = s3_client.get_object(Bucket=bucket, Key=m_key)["Body"].read()
            b_bytes = s3_client.get_object(Bucket=bucket, Key=b_key)["Body"].read()
            manifest = json.loads(m_bytes.decode("utf-8"))
            actual_sha = hashlib.sha256(b_bytes).hexdigest()
            return {
                "manifest_key": m_key,
                "bundle_key": b_key,
                "manifest_bytes": len(m_bytes),
                "bundle_bytes": len(b_bytes),
                "actual_bundle_sha256": actual_sha,
                "manifest_bundle_sha256": manifest.get("bundle_sha256"),
                "sha256_valid": actual_sha == manifest.get("bundle_sha256"),
                "manifest": manifest,
            }
        time.sleep(0.5)
    return None


def _run_ssm_redis_cmd(ssm_client: Any, instance_id: str, shell_cmd: str) -> dict[str, Any]:
    res = ssm_client.send_command(
        InstanceIds=[instance_id],
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": [shell_cmd]},
    )
    cid = res["Command"]["CommandId"]
    inv: dict[str, Any] = {}
    for _ in range(30):
        time.sleep(1.0)
        inv = ssm_client.get_command_invocation(CommandId=cid, InstanceId=instance_id)
        if inv.get("Status") in {"Success", "Failed", "Cancelled", "TimedOut"}:
            break
    return {
        "status": inv.get("Status"),
        "stdout": (inv.get("StandardOutputContent") or "").strip(),
        "stderr": (inv.get("StandardErrorContent") or "").strip(),
    }


def _get_running_task_arn(region: str) -> str:
    ecs = boto3.client("ecs", region_name=region)
    tasks = ecs.list_tasks(cluster=DEFAULT_ECS_CLUSTER, serviceName=DEFAULT_ECS_SERVICE)["taskArns"]
    if not tasks:
        raise RuntimeError("No running ECS task found")
    return tasks[0]


def _stream_sse_with_id(
    client: httpx.Client,
    *,
    base_url: str,
    via_vercel: bool,
    session_id: str,
    proxy_secret: Optional[str],
    repo_id: int,
    question: str,
    request_id: Optional[str] = None,
    top_k: int = 8,
    history: Optional[list[dict]] = None,
    cancel_after_first_delta: bool = False,
) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-Session-Id": session_id,
    }
    if not via_vercel and proxy_secret:
        headers["X-Proxy-Secret"] = proxy_secret

    payload: dict[str, Any] = {
        "repo_id": repo_id,
        "question": question,
        "top_k": top_k,
        "history": history or [],
    }
    if request_id:
        payload["request_id"] = request_id

    started = time.perf_counter()
    first_byte_ms: Optional[float] = None
    first_delta_ms: Optional[float] = None
    event_counts: dict[str, int] = {}
    done_payload: Optional[dict[str, Any]] = None
    error_payload: Optional[dict[str, Any]] = None
    delta_chars = 0
    answer_chunks: list[str] = []
    cancelled = False

    with client.stream(
        "POST",
        f"{base_url.rstrip('/')}/api/query/stream",
        headers=headers,
        json=payload,
        timeout=125.0,
    ) as resp:
        status_code = resp.status_code
        if status_code != 200:
            body_text = resp.read().decode("utf-8", errors="replace")[:300]
            return {
                "ok": False,
                "status_code": status_code,
                "error_class": "rate_limit" if status_code == 429 else "http_error",
                "error_detail": body_text,
                "client_total_ms": round((time.perf_counter() - started) * 1000, 2),
            }

        event_name = "message"
        data_lines: list[str] = []
        for line in resp.iter_lines():
            if first_byte_ms is None:
                first_byte_ms = round((time.perf_counter() - started) * 1000, 2)
            if line == "":
                if data_lines:
                    raw_data = "\n".join(data_lines)
                    data_lines = []
                    try:
                        parsed = json.loads(raw_data)
                    except Exception:
                        parsed = {"raw": raw_data}
                    event_counts[event_name] = event_counts.get(event_name, 0) + 1
                    if event_name == "delta":
                        if first_delta_ms is None:
                            first_delta_ms = round((time.perf_counter() - started) * 1000, 2)
                        txt = str(parsed.get("text") or parsed.get("delta") or "")
                        delta_chars += len(txt)
                        answer_chunks.append(txt)
                        if cancel_after_first_delta:
                            cancelled = True
                            break
                    elif event_name == "done":
                        done_payload = parsed
                    elif event_name == "error":
                        error_payload = parsed
                    event_name = "message"
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())

    total_ms = round((time.perf_counter() - started) * 1000, 2)
    server_metrics = (done_payload or {}).get("metrics") or {}
    return {
        "ok": (cancelled or (done_payload is not None and error_payload is None)),
        "status_code": status_code,
        "cancelled_by_client": cancelled,
        "client_first_byte_ms": first_byte_ms,
        "client_first_delta_ms": first_delta_ms,
        "client_total_ms": total_ms,
        "delta_chars": delta_chars,
        "event_counts": event_counts,
        "server_metrics": server_metrics,
        "citations_count": len((done_payload or {}).get("citations", [])),
        "sources_count": len((done_payload or {}).get("sources", [])),
        "_has_native_keyword": ("_native" in "".join(answer_chunks)),
        "error_class": (
            None if (cancelled or (done_payload is not None and error_payload is None))
            else (error_payload or {}).get("code", "stream_error")
        ),
    }


def cmd_functional(args: argparse.Namespace) -> dict[str, Any]:
    secrets = _load_secrets(args.region)
    metadata = collect_aws_deployment_metadata(args.region)
    s3 = boto3.client("s3", region_name=args.region)
    ssm = boto3.client("ssm", region_name=args.region)
    logs_client = boto3.client("logs", region_name=args.region)
    redis_instance_id = metadata["redis_ec2"]["instance_id"]
    started_at = _utc_now()
    redis_before = collect_redis_ssm_snapshot(args.region, redis_instance_id)

    checks: dict[str, Any] = {}
    session_a = f"p6b-func-{uuid.uuid4().hex[:16]}"
    session_hash = canonical_hash(session_a)
    stream_name = f"api/code-compass-api/{_get_running_task_arn(args.region).split('/')[-1]}"

    with httpx.Client(timeout=30.0) as client:
        metrics_start = fetch_cache_metrics(client, args.backend_url, secrets)

        # 1. Health through CloudFront and Vercel
        cf_h = client.get(f"{args.backend_url.rstrip('/')}/api/health")
        vc_h = client.get(f"{args.frontend_url.rstrip('/')}/api/health")
        checks["health"] = {
            "passed": cf_h.status_code == 200 and vc_h.status_code == 200,
            "cloudfront_status": cf_h.status_code,
            "vercel_status": vc_h.status_code,
        }

        # 2. Existing repo reopen (Markupsafe) + lazy S3 artifact backfill
        m_pre = fetch_cache_metrics(client, args.backend_url, secrets)
        reopen = _ensure_repo_indexed(
            client,
            args.backend_url,
            secrets,
            session_a,
            "https://github.com/pallets/markupsafe",
            reindex=False,
        )
        m_post_reopen = fetch_cache_metrics(client, args.backend_url, secrets)
        repo = reopen["repo"]
        repo_id = repo["id"]
        gen_markup = repo["cache_generation"]
        s3_backfill = _wait_for_s3_generation_artifact(
            s3, args.s3_bucket, args.s3_prefix, gen_markup, timeout_s=20.0
        )
        m_after_backfill = fetch_cache_metrics(client, args.backend_url, secrets)
        checks["existing_repo_reopen_and_lazy_s3_backfill"] = {
            "passed": (
                repo["status"] == "indexed"
                and bool(repo.get("cache_hit"))
                and s3_backfill is not None
                and bool(s3_backfill["sha256_valid"])
            ),
            "repo_id": repo_id,
            "cache_generation": gen_markup,
            "chunk_count": repo.get("chunk_count"),
            "cache_hit": repo.get("cache_hit"),
            "reopen_duration_ms": reopen["total_duration_ms"],
            "cache_delta_during_reopen": _cache_delta(m_pre, m_post_reopen),
            "cache_delta_after_backfill": _cache_delta(m_pre, m_after_backfill),
            "s3_artifact": (
                {k: v for k, v in s3_backfill.items() if k != "manifest"} | {"manifest_format": s3_backfill["manifest"].get("format_version"), "manifest_chunk_count": s3_backfill["manifest"].get("chunk_count")}
                if s3_backfill
                else None
            ),
        }

        # 3. CloudFront SSE query + Citations + Zero S3 writes/reads on warm queries
        req_1 = f"p6b-req1-{uuid.uuid4().hex[:12]}"
        q1 = "How does MarkupSafe escape HTML special characters, and where is it implemented?"
        m_q1_pre = fetch_cache_metrics(client, args.backend_url, secrets)
        sse_cf = _stream_sse_with_id(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_a,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=repo_id,
            question=q1,
            request_id=req_1,
        )
        m_q1_post = fetch_cache_metrics(client, args.backend_url, secrets)
        q1_s3_delta = _cache_delta(m_q1_pre, m_q1_post)["s3_artifacts"]
        checks["cloudfront_sse_citations_no_s3_rw"] = {
            "passed": (
                sse_cf["ok"]
                and sse_cf.get("citations_count", 0) > 0
                and q1_s3_delta["hits"] == 0
                and q1_s3_delta["writes"] == 0
                and q1_s3_delta["misses"] == 0
            ),
            "citations_count": sse_cf.get("citations_count"),
            "server_metrics": sse_cf.get("server_metrics"),
            "s3_delta": q1_s3_delta,
        }

        # 4. Vercel proxy SSE + multi-turn context + history restoration + request idempotency
        req_2 = f"p6b-req2-{uuid.uuid4().hex[:12]}"
        q2 = "Where does MarkupSafe define soft_str and what does it return?"
        m_q2_pre = fetch_cache_metrics(client, args.backend_url, secrets)
        sse_vc = _stream_sse_with_id(
            client,
            base_url=args.frontend_url,
            via_vercel=True,
            session_id=session_a,
            proxy_secret=None,
            repo_id=repo_id,
            question=q2,
            request_id=req_2,
        )
        m_q2_post = fetch_cache_metrics(client, args.backend_url, secrets)
        q2_s3_delta = _cache_delta(m_q2_pre, m_q2_post)["s3_artifacts"]

        hist_vc_resp = client.get(
            f"{args.frontend_url.rstrip('/')}/api/session/history?repo_id={repo_id}",
            headers={"X-Session-Id": session_a},
        )
        hist_cf_resp = client.get(
            f"{args.backend_url.rstrip('/')}/api/session/history?repo_id={repo_id}",
            headers={"X-Session-Id": session_a, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
        )
        hist_vc_len = len(hist_vc_resp.json().get("history", [])) if hist_vc_resp.status_code == 200 else -1
        hist_cf_len = len(hist_cf_resp.json().get("history", [])) if hist_cf_resp.status_code == 200 else -1

        # Multi-turn follow-up relying strictly on server-side Redis history (client passes history=[])
        req_3 = f"p6b-req3-{uuid.uuid4().hex[:12]}"
        q3 = "Comparing both functions we just discussed, what module implements their pure Python fallback?"
        sse_mt = _stream_sse_with_id(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_a,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=repo_id,
            question=q3,
            request_id=req_3,
        )
        # Duplicate retry with identical request_id
        sse_idem = _stream_sse_with_id(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_a,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=repo_id,
            question=q3,
            request_id=req_3,
        )
        hist_after_idem = client.get(
            f"{args.backend_url.rstrip('/')}/api/session/history?repo_id={repo_id}",
            headers={"X-Session-Id": session_a, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
        )
        hist_idem_len = len(hist_after_idem.json().get("history", [])) if hist_after_idem.status_code == 200 else -1

        # Verify Redis session & conv keys exist with TTL ~3600s via SSM (do NOT dump values)
        redis_sess_check = _run_ssm_redis_cmd(
            ssm,
            redis_instance_id,
            (
                "docker exec code-compass-redis sh -c '"
                "REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli TTL "
                f"cc:v2:1:sess:{session_hash} && "
                "REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli TTL "
                f"cc:v2:1:conv:{session_hash}:{repo_id}'"
            ),
        )

        checks["vercel_sse_multiturn_history_idempotency"] = {
            "passed": (
                sse_vc["ok"]
                and sse_mt["ok"]
                and sse_idem["ok"]
                and hist_vc_resp.status_code == 200
                and hist_vc_len == 4
                and hist_cf_len == 4
                and hist_idem_len == 6  # 3 turns total (6 messages), NOT 4 turns after retry!
                and q2_s3_delta["writes"] == 0
                and q2_s3_delta["hits"] == 0
            ),
            "vercel_client_first_delta_ms": sse_vc.get("client_first_delta_ms"),
            "vercel_server_metrics": sse_vc.get("server_metrics"),
            "vercel_s3_delta": q2_s3_delta,
            "history_msgs_after_2_turns": {"vercel": hist_vc_len, "cloudfront": hist_cf_len},
            "multiturn_server_metrics": sse_mt.get("server_metrics"),
            "multiturn_referenced_native": sse_mt.get("_has_native_keyword"),
            "idempotent_retry_server_metrics": sse_idem.get("server_metrics"),
            "history_msgs_after_turn3_and_retry": hist_idem_len,
            "redis_session_ttls": redis_sess_check.get("stdout"),
        }

        # 5. New Chat reset via Vercel without deleting persistent repo data
        reset_resp = client.post(
            f"{args.frontend_url.rstrip('/')}/api/session/reset?repo_id={repo_id}",
            headers={"X-Session-Id": session_a},
        )
        hist_after_reset = client.get(
            f"{args.frontend_url.rstrip('/')}/api/session/history?repo_id={repo_id}",
            headers={"X-Session-Id": session_a},
        )
        repo_after_reset = client.get(
            f"{args.backend_url.rstrip('/')}/api/repos/{repo_id}",
            headers={"X-Session-Id": session_a, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
        )
        checks["new_chat_reset"] = {
            "passed": (
                reset_resp.status_code == 200
                and reset_resp.json().get("success") is True
                and hist_after_reset.status_code == 200
                and hist_after_reset.json().get("history") == []
                and repo_after_reset.status_code == 200
                and repo_after_reset.json().get("status") == "indexed"
            ),
            "reset_status": reset_resp.status_code,
            "history_after_reset_len": len(hist_after_reset.json().get("history", [])) if hist_after_reset.status_code == 200 else -1,
            "repo_status_after_reset": repo_after_reset.json().get("status") if repo_after_reset.status_code == 200 else None,
        }

        # 6. Streaming cancellation (must not commit cancelled incomplete answer)
        cancel_res = _stream_sse_with_id(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_a,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=repo_id,
            question="Explain MarkupSafe's __html__ protocol and striptags implementation in detail.",
            request_id=f"p6b-cancel-{uuid.uuid4().hex[:10]}",
            cancel_after_first_delta=True,
        )
        time.sleep(2.0)
        hist_after_cancel = client.get(
            f"{args.backend_url.rstrip('/')}/api/session/history?repo_id={repo_id}",
            headers={"X-Session-Id": session_a, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
        )
        post_cancel_health = client.get(f"{args.backend_url.rstrip('/')}/api/health")
        checks["streaming_cancellation"] = {
            "passed": (
                cancel_res["cancelled_by_client"]
                and post_cancel_health.status_code == 200
                and hist_after_cancel.status_code == 200
                and hist_after_cancel.json().get("history") == []
            ),
            "first_delta_ms": cancel_res.get("client_first_delta_ms"),
            "event_counts": cancel_res.get("event_counts"),
            "cancelled_by_client": cancel_res.get("cancelled_by_client"),
            "post_cancel_health": post_cancel_health.status_code,
            "history_after_cancel_len": len(hist_after_cancel.json().get("history", [])) if hist_after_cancel.status_code == 200 else -1,
        }

        # 7. Session expiration recovery (delete ONLY single synthetic test session keys, NEVER FLUSHDB)
        exp_session = f"p6b-exp-{uuid.uuid4().hex[:14]}"
        exp_hash = canonical_hash(exp_session)
        exp_reopen = _ensure_repo_indexed(
            client,
            args.backend_url,
            secrets,
            exp_session,
            "https://github.com/pallets/markupsafe",
            reindex=False,
        )
        exp_repo_id = exp_reopen["repo"]["id"]
        _run_ssm_redis_cmd(
            ssm,
            redis_instance_id,
            (
                "docker exec code-compass-redis sh -c '"
                f"REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli DEL cc:v2:1:sess:{exp_hash} cc:v2:1:conv:{exp_hash}:{exp_repo_id}'"
            ),
        )
        expired_query_resp = client.post(
            f"{args.backend_url.rstrip('/')}/api/query",
            headers={"X-Session-Id": exp_session, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
            json={"repo_id": exp_repo_id, "question": "What does escape do?", "top_k": 4, "history": []},
        )
        recovered_reopen = _ensure_repo_indexed(
            client,
            args.backend_url,
            secrets,
            exp_session,
            "https://github.com/pallets/markupsafe",
            reindex=False,
        )
        checks["session_expiration_recovery"] = {
            "passed": (
                expired_query_resp.status_code == 404
                and expired_query_resp.json().get("code") == "session_expired"
                and recovered_reopen["repo"]["status"] == "indexed"
                and bool(recovered_reopen["repo"].get("cache_hit"))
            ),
            "expired_http_status": expired_query_resp.status_code,
            "expired_body": expired_query_resp.json(),
            "recovered_repo_id": recovered_reopen["repo"]["id"],
            "recovered_cache_hit": recovered_reopen["repo"].get("cache_hit"),
        }

        # 8. Existing repository reopen lazy S3 backfill for pallets/itsdangerous (173 chunks)
        its_session = f"p6b-its-{uuid.uuid4().hex[:14]}"
        its_reopen = _ensure_repo_indexed(
            client,
            args.backend_url,
            secrets,
            its_session,
            "https://github.com/pallets/itsdangerous",
            reindex=False,
        )
        its_gen = its_reopen["repo"]["cache_generation"]
        its_s3 = _wait_for_s3_generation_artifact(
            s3, args.s3_bucket, args.s3_prefix, its_gen, timeout_s=20.0
        )
        checks["itsdangerous_reopen_lazy_s3_backfill"] = {
            "passed": (
                its_reopen["repo"]["status"] == "indexed"
                and bool(its_reopen["repo"].get("cache_hit"))
                and its_s3 is not None
                and bool(its_s3["sha256_valid"])
            ),
            "repo_id": its_reopen["repo"]["id"],
            "cache_generation": its_gen,
            "chunk_count": its_reopen["repo"].get("chunk_count"),
            "reopen_duration_ms": its_reopen["total_duration_ms"],
            "s3_bundle_bytes": its_s3["bundle_bytes"] if its_s3 else None,
        }

        # 9. Isolated first-time indexing (pallets/markupsafe/tree/2.1.5) -> S3 artifact creation & reopen
        iso_session = f"p6b-iso-{uuid.uuid4().hex[:14]}"
        m_iso_pre = fetch_cache_metrics(client, args.backend_url, secrets)
        iso_idx = _ensure_repo_indexed(
            client,
            args.backend_url,
            secrets,
            iso_session,
            "https://github.com/pallets/markupsafe/tree/2.1.5",
            reindex=False,
        )
        iso_gen = iso_idx["repo"]["cache_generation"]
        iso_s3 = _wait_for_s3_generation_artifact(
            s3, args.s3_bucket, args.s3_prefix, iso_gen, timeout_s=20.0
        )
        m_iso_post = fetch_cache_metrics(client, args.backend_url, secrets)
        iso_reopen_session = f"p6b-iso2-{uuid.uuid4().hex[:12]}"
        iso_reopen = _ensure_repo_indexed(
            client,
            args.backend_url,
            secrets,
            iso_reopen_session,
            "https://github.com/pallets/markupsafe/tree/2.1.5",
            reindex=False,
        )
        checks["first_time_isolated_indexing_markupsafe_2_1_5"] = {
            "passed": (
                iso_idx["repo"]["status"] == "indexed"
                and iso_s3 is not None
                and bool(iso_s3["sha256_valid"])
                and bool(iso_reopen["repo"].get("cache_hit"))
            ),
            "repo_id": iso_idx["repo"]["id"],
            "cache_generation": iso_gen,
            "chunk_count": iso_idx["repo"].get("chunk_count"),
            "file_count": iso_idx["repo"].get("file_count"),
            "cache_hit_on_initial": iso_idx["repo"].get("cache_hit"),
            "ack_ms": iso_idx["ack_ms"],
            "total_duration_ms": iso_idx["total_duration_ms"],
            "reopen_cache_hit": iso_reopen["repo"].get("cache_hit"),
            "reopen_duration_ms": iso_reopen["total_duration_ms"],
            "s3_bundle_bytes": iso_s3["bundle_bytes"] if iso_s3 else None,
            "s3_uncompressed_bytes": iso_s3["manifest"].get("bundle_uncompressed_bytes") if iso_s3 else None,
            "s3_delta": _cache_delta(m_iso_pre, m_iso_post)["s3_artifacts"],
        }

        # 10. Optional medium isolated repository indexing (encode/httpx/tree/0.28.1)
        if args.index_medium_repo:
            med_session = f"p6b-med-{uuid.uuid4().hex[:14]}"
            m_med_pre = fetch_cache_metrics(client, args.backend_url, secrets)
            med_idx = _ensure_repo_indexed(
                client,
                args.backend_url,
                secrets,
                med_session,
                args.medium_repo_url,
                reindex=False,
            )
            med_gen = med_idx["repo"]["cache_generation"]
            med_s3 = _wait_for_s3_generation_artifact(
                s3, args.s3_bucket, args.s3_prefix, med_gen, timeout_s=30.0
            )
            m_med_post = fetch_cache_metrics(client, args.backend_url, secrets)
            checks["medium_repo_indexing_and_s3_artifact"] = {
                "passed": (
                    med_idx["repo"]["status"] == "indexed"
                    and med_s3 is not None
                    and bool(med_s3["sha256_valid"])
                ),
                "url": args.medium_repo_url,
                "repo_id": med_idx["repo"]["id"],
                "cache_generation": med_gen,
                "chunk_count": med_idx["repo"].get("chunk_count"),
                "file_count": med_idx["repo"].get("file_count"),
                "ack_ms": med_idx["ack_ms"],
                "total_duration_ms": med_idx["total_duration_ms"],
                "s3_bundle_bytes": med_s3["bundle_bytes"] if med_s3 else None,
                "s3_uncompressed_bytes": med_s3["manifest"].get("bundle_uncompressed_bytes") if med_s3 else None,
                "s3_delta": _cache_delta(m_med_pre, m_med_post)["s3_artifacts"],
            }

        metrics_end = fetch_cache_metrics(client, args.backend_url, secrets)

    # 11. Verify CloudWatch logs contain NO conversation contents
    ev = logs_client.get_log_events(
        logGroupName="/ecs/code-compass-api",
        logStreamName=stream_name,
        startFromHead=False,
        limit=100,
    )
    log_lines = [e["message"] for e in ev.get("events", [])]
    forbidden_substrings = ["MarkupSafe escape HTML", "soft_str", "pure Python fallback", "__html__ protocol"]
    leaks = [sub for sub in forbidden_substrings if any(sub in line for line in log_lines)]
    s3_publish_logs = [line for line in log_lines if "s3_artifact_publish" in line]
    checks["cloudwatch_no_conversation_logging"] = {
        "passed": len(leaks) == 0,
        "checked_log_events": len(log_lines),
        "leaked_substrings": leaks,
        "s3_publish_log_count": len(s3_publish_logs),
        "s3_publish_logs": s3_publish_logs[-10:],
    }

    checks["incremental_indexing_live_remote"] = {
        "passed": False,
        "blocked": True,
        "reason": "gh CLI / writable disposable GitHub remote unavailable without modifying third-party repositories; deterministic 4-commit fixture remains in server/evals/fixtures/create_incremental_fixture.sh",
    }

    ended_at = _utc_now()
    redis_after = collect_redis_ssm_snapshot(args.region, redis_instance_id)
    cw = collect_cloudwatch_window(args.region, metadata, started_at, ended_at)
    payload = {
        "schema_version": 1,
        "phase": "phase6b_functional",
        "timestamp": ended_at.isoformat(),
        "git_commit_sha": _git_commit_sha(),
        "aws_configuration": metadata,
        "checks": checks,
        "cache_metrics_delta": _cache_delta(metrics_start, metrics_end),
        "resource_utilization": {
            "cloudwatch": cw,
            "redis_ssm_before": redis_before,
            "redis_ssm_after": redis_after,
        },
    }
    out = _save_json("phase6b_functional.json", payload)
    print(f"Saved {out}")
    for name, c in checks.items():
        status = "BLOCKED" if c.get("blocked") else ("PASS" if c.get("passed") else "FAIL")
        print(f"  [{status}] {name}")
    return payload


def cmd_hydration_and_replacement(args: argparse.Namespace) -> dict[str, Any]:
    """Establish active conversation -> ECS task replacement -> verify continuity & cold S3 vs Qdrant hydration."""
    secrets = _load_secrets(args.region)
    metadata_before = collect_aws_deployment_metadata(args.region)
    ecs = boto3.client("ecs", region_name=args.region)
    s3 = boto3.client("s3", region_name=args.region)
    logs_client = boto3.client("logs", region_name=args.region)
    started_at = _utc_now()

    old_task_arn = _get_running_task_arn(args.region)
    session_rep = f"p6b-rep-{uuid.uuid4().hex[:14]}"
    rep_url = args.medium_repo_url

    with httpx.Client(timeout=60.0) as client:
        # Step 1: Ensure active session & multi-turn history exist on old task
        rep_idx = _ensure_repo_indexed(
            client, args.backend_url, secrets, session_rep, rep_url, reindex=False
        )
        rep_repo_id = rep_idx["repo"]["id"]
        rep_gen = rep_idx["repo"]["cache_generation"]
        s3_pre = _wait_for_s3_generation_artifact(
            s3, args.s3_bucket, args.s3_prefix, rep_gen, timeout_s=15.0
        )
        q_pre = _stream_sse_with_id(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_rep,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=rep_repo_id,
            question="Where is AsyncClient implemented in httpx?",
            request_id=f"p6b-rep1-{uuid.uuid4().hex[:10]}",
        )
        cache_before_rep = fetch_cache_metrics(client, args.backend_url, secrets)

    ssm = boto3.client("ssm", region_name=args.region)
    redis_instance_id = metadata_before["redis_ec2"]["instance_id"]
    rep_hash = canonical_hash(session_rep)
    redis_before_rep = collect_redis_ssm_snapshot(args.region, redis_instance_id)
    ttls_before_rep = _run_ssm_redis_cmd(
        ssm,
        redis_instance_id,
        (
            "docker exec code-compass-redis sh -c '"
            f"REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli TTL cc:v2:1:sess:{rep_hash} && "
            f"REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli TTL cc:v2:1:conv:{rep_hash}:{rep_repo_id}'"
        ),
    )

    # Step 2: Controlled ECS task replacement #1 (measures cold S3 loading & session continuity)
    ecs.stop_task(
        cluster=DEFAULT_ECS_CLUSTER,
        task=old_task_arn,
        reason="Phase 6B controlled single-task replacement recovery & cold S3 hydration test",
    )
    waiter = ecs.get_waiter("services_stable")
    waiter.wait(
        cluster=DEFAULT_ECS_CLUSTER,
        services=[DEFAULT_ECS_SERVICE],
        WaiterConfig={"Delay": 10, "MaxAttempts": 36},
    )
    metadata_after_1 = collect_aws_deployment_metadata(args.region)
    new_task_1 = _get_running_task_arn(args.region)
    redis_after_rep = collect_redis_ssm_snapshot(args.region, redis_instance_id)
    ttls_after_rep = _run_ssm_redis_cmd(
        ssm,
        redis_instance_id,
        (
            "docker exec code-compass-redis sh -c '"
            f"REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli TTL cc:v2:1:sess:{rep_hash} && "
            f"REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli TTL cc:v2:1:conv:{rep_hash}:{rep_repo_id}'"
        ),
    )

    with httpx.Client(timeout=60.0) as client:
        h_check = client.get(f"{args.backend_url.rstrip('/')}/api/health")
        c_fresh_1 = fetch_cache_metrics(client, args.backend_url, secrets)

        # Verify GET /api/session/history survives replacement
        hist_post_rep = client.get(
            f"{args.backend_url.rstrip('/')}/api/session/history?repo_id={rep_repo_id}",
            headers={"X-Session-Id": session_rep, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
        )

        # Continue conversation directly on fresh task -> triggers COLD S3 ccidx-v1 load of medium repo!
        c_cont_pre = fetch_cache_metrics(client, args.backend_url, secrets)
        t_cont_0 = time.perf_counter()
        q_cont = _stream_sse_with_id(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_rep,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=rep_repo_id,
            question="How does that client handle HTTP retries or transport configuration?",
            request_id=f"p6b-rep2-{uuid.uuid4().hex[:10]}",
        )
        cont_wall_ms = round((time.perf_counter() - t_cont_0) * 1000, 2)
        c_cont_post = fetch_cache_metrics(client, args.backend_url, secrets)

        # Subsequent warm query must avoid S3 completely
        c_warm_pre = fetch_cache_metrics(client, args.backend_url, secrets)
        q_warm = _stream_sse_with_id(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_rep,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=rep_repo_id,
            question="Which class implements BaseTransport in httpx?",
            request_id=f"p6b-rep3-{uuid.uuid4().hex[:10]}",
        )
        c_warm_post = fetch_cache_metrics(client, args.backend_url, secrets)

        # Measure pure cold S3 load latency for pre-warmed small repos via POST /api/repos/index
        cold_s3_reopens = {}
        for label, url in [
            ("markupsafe_main", "https://github.com/pallets/markupsafe"),
            ("itsdangerous_main", "https://github.com/pallets/itsdangerous"),
            ("markupsafe_2_1_5", "https://github.com/pallets/markupsafe/tree/2.1.5"),
        ]:
            c_b = fetch_cache_metrics(client, args.backend_url, secrets)
            s_id = f"p6b-colds3-{uuid.uuid4().hex[:12]}"
            res = _ensure_repo_indexed(client, args.backend_url, secrets, s_id, url, reindex=False)
            c_a = fetch_cache_metrics(client, args.backend_url, secrets)
            cold_s3_reopens[label] = {
                "duration_ms": res["total_duration_ms"],
                "cache_hit": res["repo"].get("cache_hit"),
                "chunk_count": res["repo"].get("chunk_count"),
                "s3_delta": _cache_delta(c_b, c_a)["s3_artifacts"],
                "local_index_bytes_after": c_a["local_indexes"]["total_estimated_bytes"],
            }

    # Step 3: Paired cold S3 vs Qdrant fallback test on medium repo (clean task replacement #2 & #3)
    # First get pure POST /api/repos/index S3 cold load on task #2 (clean local cache), then delete ONLY medium manifest & restart task #3 for pure Qdrant cold hydration + auto-repair.
    ecs.stop_task(
        cluster=DEFAULT_ECS_CLUSTER,
        task=new_task_1,
        reason="Phase 6B paired pure cold S3 hydration latency measurement",
    )
    waiter.wait(
        cluster=DEFAULT_ECS_CLUSTER,
        services=[DEFAULT_ECS_SERVICE],
        WaiterConfig={"Delay": 10, "MaxAttempts": 36},
    )
    metadata_after_2 = collect_aws_deployment_metadata(args.region)
    new_task_2 = _get_running_task_arn(args.region)

    with httpx.Client(timeout=60.0) as client:
        c_s3_b = fetch_cache_metrics(client, args.backend_url, secrets)
        med_s3_reopen = _ensure_repo_indexed(
            client,
            args.backend_url,
            secrets,
            f"p6b-pure-s3-{uuid.uuid4().hex[:12]}",
            rep_url,
            reindex=False,
        )
        c_s3_a = fetch_cache_metrics(client, args.backend_url, secrets)

    # Temporarily remove ONLY our Phase 6B medium-repo S3 manifest to measure genuine inside-ECS Qdrant hydration + auto-repair
    deleted_manifest_key = s3_pre["manifest_key"] if s3_pre else None
    if deleted_manifest_key:
        s3.delete_object(Bucket=args.s3_bucket, Key=deleted_manifest_key)

    ecs.stop_task(
        cluster=DEFAULT_ECS_CLUSTER,
        task=new_task_2,
        reason="Phase 6B paired inside-ECS Qdrant fallback hydration & S3 self-repair measurement",
    )
    waiter.wait(
        cluster=DEFAULT_ECS_CLUSTER,
        services=[DEFAULT_ECS_SERVICE],
        WaiterConfig={"Delay": 10, "MaxAttempts": 36},
    )
    metadata_after_3 = collect_aws_deployment_metadata(args.region)
    new_task_3 = _get_running_task_arn(args.region)

    with httpx.Client(timeout=60.0) as client:
        c_qd_b = fetch_cache_metrics(client, args.backend_url, secrets)
        med_qdrant_reopen = _ensure_repo_indexed(
            client,
            args.backend_url,
            secrets,
            f"p6b-pure-qd-{uuid.uuid4().hex[:12]}",
            rep_url,
            reindex=False,
        )
        c_qd_a = fetch_cache_metrics(client, args.backend_url, secrets)
        s3_repaired = _wait_for_s3_generation_artifact(
            s3, args.s3_bucket, args.s3_prefix, rep_gen, timeout_s=20.0
        )

    ended_at = _utc_now()
    cw = collect_cloudwatch_window(args.region, metadata_after_3, started_at, ended_at)
    # Gather s3_artifact_publish logs from task 3 stream to observe repair upload_ms
    task3_stream = f"api/code-compass-api/{new_task_3.split('/')[-1]}"
    ev3 = logs_client.get_log_events(
        logGroupName="/ecs/code-compass-api", logStreamName=task3_stream, startFromHead=False, limit=50
    )
    task3_logs = [e["message"] for e in ev3.get("events", [])]

    payload = {
        "schema_version": 1,
        "phase": "phase6b_hydration_and_ecs_replacement",
        "timestamp": ended_at.isoformat(),
        "git_commit_sha": _git_commit_sha(),
        "ecs_replacement_recovery": {
            "old_task_arn": old_task_arn,
            "replacement_task_arn": new_task_1,
            "health_after_status": h_check.status_code,
            "session_history_after_replacement_len": len(hist_post_rep.json().get("history", [])) if hist_post_rep.status_code == 200 else -1,
            "pre_replacement_query": {"ok": q_pre["ok"], "server_metrics": q_pre.get("server_metrics")},
            "continuation_query_cold_s3": {
                "ok": q_cont["ok"],
                "wall_ms": cont_wall_ms,
                "server_metrics": q_cont.get("server_metrics"),
                "citations_count": q_cont.get("citations_count"),
                "s3_delta": _cache_delta(c_cont_pre, c_cont_post)["s3_artifacts"],
                "local_index_delta": _cache_delta(c_cont_pre, c_cont_post)["local_indexes"],
            },
            "subsequent_warm_query_no_s3": {
                "ok": q_warm["ok"],
                "server_metrics": q_warm.get("server_metrics"),
                "s3_delta": _cache_delta(c_warm_pre, c_warm_post)["s3_artifacts"],
            },
            "cache_fresh_task": c_fresh_1,
            "cache_before_replacement": cache_before_rep,
            "redis_before_replacement": {
                "run_id": (redis_before_rep.get("info") or {}).get("run_id"),
                "uptime_in_seconds": (redis_before_rep.get("info") or {}).get("uptime_in_seconds"),
                "used_memory_human": (redis_before_rep.get("info") or {}).get("used_memory_human"),
                "ttls": ttls_before_rep.get("stdout"),
            },
            "redis_after_replacement": {
                "run_id": (redis_after_rep.get("info") or {}).get("run_id"),
                "uptime_in_seconds": (redis_after_rep.get("info") or {}).get("uptime_in_seconds"),
                "used_memory_human": (redis_after_rep.get("info") or {}).get("used_memory_human"),
                "ttls": ttls_after_rep.get("stdout"),
            },
        },
        "cold_s3_small_reopens": cold_s3_reopens,
        "paired_medium_repo_inside_ecs": {
            "url": rep_url,
            "cache_generation": rep_gen,
            "chunk_count": rep_idx["repo"].get("chunk_count"),
            "s3_artifact_bytes": s3_pre["bundle_bytes"] if s3_pre else None,
            "cold_s3_reopen_ms": med_s3_reopen["total_duration_ms"],
            "cold_s3_delta": _cache_delta(c_s3_b, c_s3_a)["s3_artifacts"],
            "cold_qdrant_reopen_ms": med_qdrant_reopen["total_duration_ms"],
            "cold_qdrant_delta": _cache_delta(c_qd_b, c_qd_a)["s3_artifacts"],
            "s3_repaired_after_qdrant_fallback": s3_repaired is not None and bool(s3_repaired["sha256_valid"]),
            "task3_logs": task3_logs,
        },
        "cloudwatch": cw,
    }
    out = _save_json("phase6b_hydration_and_replacement.json", payload)
    print(f"Saved {out}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Code Compass Phase 6B live AWS validation runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("functional")
    p1.add_argument("--region", default="us-east-2")
    p1.add_argument("--backend-url", default=DEFAULT_BACKEND_URL)
    p1.add_argument("--frontend-url", default=DEFAULT_FRONTEND_URL)
    p1.add_argument("--s3-bucket", default=DEFAULT_S3_BUCKET)
    p1.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX)
    p1.add_argument("--index-medium-repo", action="store_true")
    p1.add_argument("--medium-repo-url", default="https://github.com/encode/httpx/tree/0.28.1")

    p2 = sub.add_parser("hydration-and-replacement")
    p2.add_argument("--region", default="us-east-2")
    p2.add_argument("--backend-url", default=DEFAULT_BACKEND_URL)
    p2.add_argument("--s3-bucket", default=DEFAULT_S3_BUCKET)
    p2.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX)
    p2.add_argument("--medium-repo-url", default="https://github.com/encode/httpx/tree/0.28.1")

    args = parser.parse_args()
    if args.command == "functional":
        cmd_functional(args)
    elif args.command == "hydration-and-replacement":
        cmd_hydration_and_replacement(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
