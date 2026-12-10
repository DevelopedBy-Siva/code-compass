"""Phase 6B equivalent live AWS performance benchmark.

Separates:
- VPC Redis session lookup vs session/conversation update latency probes
- A / C: Independent single-turn warm uncached retrievals (fresh/reset sessions)
- B: Warm cached repeated retrievals across concurrency 1, 2, 4, 8 (equivalent to Phase 1)
- D: Actual multi-turn conversations relying on Redis server-side history
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import boto3
import httpx

EVALS_DIR = Path(__file__).resolve().parent
SERVER_ROOT = EVALS_DIR.parent
RESULTS_DIR = EVALS_DIR / "results"
if str(EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR))
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from benchmark_utils import summarize_latency  # noqa: E402
from run_aws_baseline_benchmark import (  # noqa: E402
    DEFAULT_BACKEND_URL,
    _cache_delta,
    _distribution,
    _ensure_repo_indexed,
    _estimate_cost,
    _git_commit_sha,
    _load_secrets,
    _stream_sse_query,
    collect_aws_deployment_metadata,
    collect_cloudwatch_window,
    collect_redis_ssm_snapshot,
    fetch_cache_metrics,
)

WARM_CACHE_CASES = [
    "What does MarkupSafe's escape function do and where is it implemented?",
    "How does MarkupSafe handle soft_str and Markup string concatenation?",
    "Where is the native C speedup or fallback implementation located in MarkupSafe?",
    "How does MarkupSafe integrate with __html__ protocol objects?",
]

UNCACHED_SINGLE_TURN_CASES = [
    "How is Markup.__new__ implemented and how does it coerce objects with __html__?",
    "What does Markup.striptags do internally in MarkupSafe?",
    "How does Markup.unescape reverse HTML entity escaping in MarkupSafe?",
    "How does Markup.format handle Escaped arguments and EscapeFormatter?",
    "What happens when Markup.__mod__ formats a tuple or mapping?",
    "How does MarkupSafe's _speedups.c compare to _native.py for escape()?",
    "How does MarkupSafe define __html_format__ support in EscapeFormatter?",
    "What methods does Markup override from str to preserve escaping safety?",
]

MULTITURN_QUESTIONS = [
    "Where is the escape function implemented in MarkupSafe?",
    "How does it delegate to the C speedup or Python fallback?",
    "What happens if an object passed to it already defines __html__?",
    "How does Markup.escape differ from the module-level escape function?",
]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _headers(secrets: dict[str, str], session_id: str) -> dict[str, str]:
    return {
        "X-Session-Id": session_id,
        "X-Proxy-Secret": secrets["proxy_shared_secret"],
    }


def _reset_session(
    client: httpx.Client,
    backend_url: str,
    secrets: dict[str, str],
    session_id: str,
    repo_id: int,
) -> float:
    t0 = time.perf_counter()
    resp = client.post(
        f"{backend_url.rstrip('/')}/api/session/reset?repo_id={repo_id}",
        headers=_headers(secrets, session_id),
        timeout=15.0,
    )
    resp.raise_for_status()
    return round((time.perf_counter() - t0) * 1000, 2)


def _sagemaker_replica_snapshot(region: str) -> dict[str, Any]:
    sm = boto3.client("sagemaker", region_name=region)
    ep = sm.describe_endpoint(EndpointName="code-compass-inference")
    v = ep["ProductionVariants"][0]
    return {
        "status": ep["EndpointStatus"],
        "current_instance_count": v["CurrentInstanceCount"],
        "desired_instance_count": v["DesiredInstanceCount"],
    }


def _full_cache_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    ns_delta = _cache_delta(before, after)
    for ns, vals in ns_delta.items():
        cnt = vals.get("op_count") or 0
        vals["op_mean_ms"] = round(vals["op_total_ms"] / cnt, 3) if cnt else 0.0
    sb = before.get("s3_artifacts") or {}
    sa = after.get("s3_artifacts") or {}
    s3_delta = {
        k: (sa.get(k) or 0) - (sb.get(k) or 0)
        for k in ("hits", "misses", "writes", "skips", "corrupt_or_incompatible", "errors", "bytes_uploaded", "bytes_downloaded")
    }
    lb = before.get("local_indexes") or {}
    la = after.get("local_indexes") or {}
    li_delta = {
        k: (la.get(k) or 0) - (lb.get(k) or 0)
        for k in ("cached_snapshots", "total_estimated_bytes", "hits", "misses", "evictions", "deduped_hydrations")
    }
    return {"namespaces": ns_delta, "s3_artifacts": s3_delta, "local_indexes": li_delta}


def _summarize_sse_records(records: list[dict[str, Any]], elapsed_s: Optional[float] = None) -> dict[str, Any]:
    ok_recs = [r for r in records if r.get("ok")]
    err_count = len(records) - len(ok_recs)
    rate_limited = sum(1 for r in records if r.get("error_class") == "rate_limit")
    total_latencies = [r["client_total_ms"] for r in ok_recs]
    summary = summarize_latency(total_latencies, elapsed_seconds=elapsed_s or 0.0, errors=err_count)
    summary.update({
        "rate_limit_429_count": rate_limited,
        "server_total_ms": _distribution([r["server_metrics"]["total_ms"] for r in ok_recs if r.get("server_metrics", {}).get("total_ms") is not None]),
        "retrieval_ms": _distribution([r["server_metrics"]["retrieval_ms"] for r in ok_recs if r.get("server_metrics", {}).get("retrieval_ms") is not None]),
        "bedrock_ttft_ms": _distribution([r["server_metrics"]["bedrock_ttft_ms"] for r in ok_recs if r.get("server_metrics", {}).get("bedrock_ttft_ms") is not None]),
        "e2e_ttft_ms": _distribution([r["server_metrics"]["e2e_ttft_ms"] for r in ok_recs if r.get("server_metrics", {}).get("e2e_ttft_ms") is not None]),
        "client_first_delta_ms": _distribution([r["client_first_delta_ms"] for r in ok_recs if r.get("client_first_delta_ms") is not None]),
        "generation_ms": _distribution([r["server_metrics"]["generation_ms"] for r in ok_recs if r.get("server_metrics", {}).get("generation_ms") is not None]),
        "output_tokens_per_sec": _distribution([r["server_metrics"]["output_tokens_per_sec"] for r in ok_recs if r.get("server_metrics", {}).get("output_tokens_per_sec") is not None]),
        "input_tokens": {
            "total": sum((r.get("server_metrics", {}).get("input_tokens") or 0) for r in ok_recs),
            "mean": round(sum((r.get("server_metrics", {}).get("input_tokens") or 0) for r in ok_recs) / max(1, len(ok_recs)), 1),
        },
        "output_tokens": {
            "total": sum((r.get("server_metrics", {}).get("output_tokens") or 0) for r in ok_recs),
            "mean": round(sum((r.get("server_metrics", {}).get("output_tokens") or 0) for r in ok_recs) / max(1, len(ok_recs)), 1),
        },
    })
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6B equivalent warm vs uncached vs multi-turn performance benchmark")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--backend-url", default=DEFAULT_BACKEND_URL)
    parser.add_argument("--repo-url", default="https://github.com/pallets/markupsafe")
    parser.add_argument("--clients", default="1,2,4,8")
    parser.add_argument("--requests-per-client", type=int, default=3)
    parser.add_argument("--uncached-count", type=int, default=8)
    parser.add_argument("--max-paid-requests", type=int, default=65)
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "phase6c_equivalent_perf.json",
        help="Output path; defaults to a new Phase 6C result file.",
    )
    parser.add_argument("--allow-paid-bedrock", action="store_true")
    args = parser.parse_args()

    if not args.allow_paid_bedrock:
        raise PermissionError("Requires --allow-paid-bedrock")

    client_counts = [int(c) for c in args.clients.split(",")]
    planned_requests = args.uncached_count + len(WARM_CACHE_CASES) + sum(c * args.requests_per_client for c in client_counts) + len(MULTITURN_QUESTIONS)
    if planned_requests > args.max_paid_requests:
        raise RuntimeError(f"Planned paid requests {planned_requests} exceeds cap {args.max_paid_requests}")

    secrets = _load_secrets(args.region)
    metadata = collect_aws_deployment_metadata(args.region)
    redis_before = collect_redis_ssm_snapshot(args.region, metadata["redis_ec2"]["instance_id"])
    sm_before = _sagemaker_replica_snapshot(args.region)
    started_at = _utc_now()

    all_raw_requests: list[dict[str, Any]] = []
    results: dict[str, Any] = {}

    with httpx.Client(timeout=60.0) as client:
        cache_start = fetch_cache_metrics(client, args.backend_url, secrets)

        # Ensure MarkupSafe snapshot is warm in ECS LocalIndexRegistry
        probe_session = f"p6b-eq-probe-{uuid.uuid4().hex[:10]}"
        reopen = _ensure_repo_indexed(client, args.backend_url, secrets, probe_session, args.repo_url, reindex=False)
        probe_repo_id = reopen["repo"]["id"]

        # 0. Redis VPC Session Lookup & Update Latency Probes (0 Bedrock cost)
        c_lu_b = fetch_cache_metrics(client, args.backend_url, secrets)
        sess_lookup_wall_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            r = client.get(
                f"{args.backend_url.rstrip('/')}/api/repos/{probe_repo_id}",
                headers=_headers(secrets, probe_session),
                timeout=15.0,
            )
            r.raise_for_status()
            sess_lookup_wall_ms.append(round((time.perf_counter() - t0) * 1000, 2))
        c_lu_a = fetch_cache_metrics(client, args.backend_url, secrets)

        c_conv_r_b = fetch_cache_metrics(client, args.backend_url, secrets)
        conv_read_wall_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            r = client.get(
                f"{args.backend_url.rstrip('/')}/api/session/history?repo_id={probe_repo_id}",
                headers=_headers(secrets, probe_session),
                timeout=15.0,
            )
            r.raise_for_status()
            conv_read_wall_ms.append(round((time.perf_counter() - t0) * 1000, 2))
        c_conv_r_a = fetch_cache_metrics(client, args.backend_url, secrets)

        c_upd_b = fetch_cache_metrics(client, args.backend_url, secrets)
        conv_reset_wall_ms = []
        for _ in range(5):
            conv_reset_wall_ms.append(_reset_session(client, args.backend_url, secrets, probe_session, probe_repo_id))
        c_upd_a = fetch_cache_metrics(client, args.backend_url, secrets)

        results["redis_vpc_probes"] = {
            "session_lookup_probe_n": 10,
            "session_lookup_cache_delta": _full_cache_delta(c_lu_b, c_lu_a)["namespaces"].get("session", {}),
            "session_lookup_http_wall_ms": _distribution(sess_lookup_wall_ms),
            "conv_lookup_probe_n": 10,
            "conv_lookup_cache_delta": _full_cache_delta(c_conv_r_b, c_conv_r_a)["namespaces"].get("conversation", {}),
            "conv_lookup_http_wall_ms": _distribution(conv_read_wall_ms),
            "conv_reset_cas_update_probe_n": 5,
            "conv_reset_cas_update_cache_delta": _full_cache_delta(c_upd_b, c_upd_a)["namespaces"].get("conversation", {}),
            "conv_reset_http_wall_ms": _distribution(conv_reset_wall_ms),
        }

        # A / C: Independent Single-Turn Warm Uncached Retrievals (unique queries + fresh/reset session per request)
        uncached_records: list[dict[str, Any]] = []
        c_unc_b = fetch_cache_metrics(client, args.backend_url, secrets)
        unc_t0 = time.perf_counter()
        for q_idx, q in enumerate(UNCACHED_SINGLE_TURN_CASES[: args.uncached_count]):
            s_id = f"p6b-unc-{q_idx}-{uuid.uuid4().hex[:8]}"
            r_info = _ensure_repo_indexed(client, args.backend_url, secrets, s_id, args.repo_url, reindex=False)
            q_unique = f"{q} [eval-nonce-{uuid.uuid4().hex[:6]}]"
            res = _stream_sse_query(
                client,
                base_url=args.backend_url,
                via_vercel=False,
                session_id=s_id,
                proxy_secret=secrets["proxy_shared_secret"],
                repo_id=r_info["repo"]["id"],
                question=q_unique,
            )
            res["workload"] = "A_C_single_turn_warm_uncached"
            uncached_records.append(res)
            all_raw_requests.append(res)
        unc_wall_s = time.perf_counter() - unc_t0
        c_unc_a = fetch_cache_metrics(client, args.backend_url, secrets)
        results["workload_a_c_single_turn_warm_uncached"] = {
            "summary": _summarize_sse_records(uncached_records, elapsed_s=unc_wall_s),
            "cache_delta": _full_cache_delta(c_unc_b, c_unc_a),
        }

        # Warm the 4 Phase 1 questions with normalized_history=[] (resetting between each)
        warm_prep_records: list[dict[str, Any]] = []
        c_wp_b = fetch_cache_metrics(client, args.backend_url, secrets)
        wp_t0 = time.perf_counter()
        for q in WARM_CACHE_CASES:
            _reset_session(client, args.backend_url, secrets, probe_session, probe_repo_id)
            res = _stream_sse_query(
                client,
                base_url=args.backend_url,
                via_vercel=False,
                session_id=probe_session,
                proxy_secret=secrets["proxy_shared_secret"],
                repo_id=probe_repo_id,
                question=q,
            )
            res["workload"] = "B_warmup_single_turn"
            warm_prep_records.append(res)
            all_raw_requests.append(res)
        wp_wall_s = time.perf_counter() - wp_t0
        c_wp_a = fetch_cache_metrics(client, args.backend_url, secrets)
        results["workload_b_warmup"] = {
            "summary": _summarize_sse_records(warm_prep_records, elapsed_s=wp_wall_s),
            "cache_delta": _full_cache_delta(c_wp_b, c_wp_a),
        }

        # B: Warm Cached Repeated Retrievals across Concurrency 1, 2, 4, 8
        # Each worker resets its session before every query (outside the SSE timer) so server_history == []
        concurrency_stages: list[dict[str, Any]] = []
        warm_all_records: list[dict[str, Any]] = []
        c_warm_b = fetch_cache_metrics(client, args.backend_url, secrets)
        warm_t0 = time.perf_counter()

        for clients_n in client_counts:
            stage_start = _utc_now()
            c_st_b = fetch_cache_metrics(client, args.backend_url, secrets)
            stage_records: list[dict[str, Any]] = []
            lock = threading.Lock()
            barrier = threading.Barrier(clients_n)

            def worker(worker_idx: int) -> None:
                ws_id = f"p6b-warm-c{clients_n}-w{worker_idx}-{uuid.uuid4().hex[:8]}"
                with httpx.Client(timeout=60.0) as w_client:
                    w_repo = _ensure_repo_indexed(w_client, args.backend_url, secrets, ws_id, args.repo_url, reindex=False)
                    w_repo_id = w_repo["repo"]["id"]
                    barrier.wait()
                    for req_i in range(args.requests_per_client):
                        _reset_session(w_client, args.backend_url, secrets, ws_id, w_repo_id)
                        q = WARM_CACHE_CASES[(worker_idx + req_i) % len(WARM_CACHE_CASES)]
                        r = _stream_sse_query(
                            w_client,
                            base_url=args.backend_url,
                            via_vercel=False,
                            session_id=ws_id,
                            proxy_secret=secrets["proxy_shared_secret"],
                            repo_id=w_repo_id,
                            question=q,
                        )
                        r["workload"] = "B_warm_cached_repeated"
                        r["clients"] = clients_n
                        r["worker"] = worker_idx
                        with lock:
                            stage_records.append(r)

            wall_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=clients_n) as pool:
                futs = [pool.submit(worker, i) for i in range(clients_n)]
                for f in as_completed(futs):
                    f.result()
            wall_s = time.perf_counter() - wall_start
            c_st_a = fetch_cache_metrics(client, args.backend_url, secrets)

            warm_all_records.extend(stage_records)
            all_raw_requests.extend(stage_records)
            stage_summary = _summarize_sse_records(stage_records, elapsed_s=wall_s)
            stage_summary["clients"] = clients_n
            stage_summary["stage_window"] = {"start": stage_start.isoformat(), "end": _utc_now().isoformat()}
            stage_summary["cache_delta"] = _full_cache_delta(c_st_b, c_st_a)
            concurrency_stages.append(stage_summary)

        c_warm_a = fetch_cache_metrics(client, args.backend_url, secrets)
        results["workload_b_warm_cached_repeated"] = {
            "overall_summary": _summarize_sse_records(warm_all_records, elapsed_s=time.perf_counter() - warm_t0),
            "concurrency_stages": concurrency_stages,
            "cache_delta": _full_cache_delta(c_warm_b, c_warm_a),
        }

        # D: Actual Multi-Turn Conversation (same session, history=[] sent by client, Redis conv: supplies context)
        mt_session = f"p6b-mt-{uuid.uuid4().hex[:10]}"
        mt_repo = _ensure_repo_indexed(client, args.backend_url, secrets, mt_session, args.repo_url, reindex=False)
        mt_repo_id = mt_repo["repo"]["id"]
        mt_records: list[dict[str, Any]] = []
        mt_history_lengths: list[int] = []
        c_mt_b = fetch_cache_metrics(client, args.backend_url, secrets)
        mt_t0 = time.perf_counter()
        for turn_idx, q in enumerate(MULTITURN_QUESTIONS):
            r = _stream_sse_query(
                client,
                base_url=args.backend_url,
                via_vercel=False,
                session_id=mt_session,
                proxy_secret=secrets["proxy_shared_secret"],
                repo_id=mt_repo_id,
                question=q,
            )
            h_resp = client.get(
                f"{args.backend_url.rstrip('/')}/api/session/history?repo_id={mt_repo_id}",
                headers=_headers(secrets, mt_session),
                timeout=15.0,
            )
            h_len = len(h_resp.json().get("history", [])) if h_resp.status_code == 200 else -1
            mt_history_lengths.append(h_len)
            r["workload"] = "D_actual_multiturn"
            r["turn_number"] = turn_idx + 1
            r["history_messages_after"] = h_len
            mt_records.append(r)
            all_raw_requests.append(r)
        mt_wall_s = time.perf_counter() - mt_t0
        c_mt_a = fetch_cache_metrics(client, args.backend_url, secrets)
        results["workload_d_actual_multiturn"] = {
            "summary": _summarize_sse_records(mt_records, elapsed_s=mt_wall_s),
            "history_messages_progression": mt_history_lengths,
            "cache_delta": _full_cache_delta(c_mt_b, c_mt_a),
        }

        cache_end = fetch_cache_metrics(client, args.backend_url, secrets)

    ended_at = _utc_now()
    sm_after = _sagemaker_replica_snapshot(args.region)
    redis_after = collect_redis_ssm_snapshot(args.region, metadata["redis_ec2"]["instance_id"])
    cw = collect_cloudwatch_window(args.region, metadata, started_at, ended_at)
    in_tok = sum((r.get("server_metrics", {}).get("input_tokens") or 0) for r in all_raw_requests)
    out_tok = sum((r.get("server_metrics", {}).get("output_tokens") or 0) for r in all_raw_requests)

    payload = {
        "schema_version": 1,
        "phase": "phase6b_equivalent_perf",
        "timestamp": ended_at.isoformat(),
        "git_commit_sha": _git_commit_sha(),
        "aws_configuration": metadata,
        "sagemaker_replicas": {"before": sm_before, "after": sm_after},
        "total_paid_requests": len(all_raw_requests),
        "workloads": results,
        "overall_cache_delta": _full_cache_delta(cache_start, cache_end),
        "raw_requests": all_raw_requests,
        "resource_utilization": {
            "cloudwatch": cw,
            "redis_ssm_before": redis_before,
            "redis_ssm_after": redis_after,
        },
        "estimated_cost": _estimate_cost(in_tok, out_tok, (ended_at - started_at).total_seconds()),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
