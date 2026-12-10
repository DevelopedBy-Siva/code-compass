#!/usr/bin/env python3
"""Deployed AWS baseline benchmark harness for Code Compass (Phases A-G).

Safety defaults:
- Read-only verification and Phase E retrieval evaluation never modify
  existing Qdrant collections or call Bedrock.
- Mutating repository indexing requires --allow-mutating-index.
- Paid Bedrock generation and load tests require --allow-paid-bedrock and
  enforce --max-paid-requests and abort thresholds.
- Secrets are resolved in-memory and never written to logs or artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import boto3
import httpx

SERVER_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVER_ROOT.parent
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.benchmark_utils import percentile, summarize_latency
from evals.metrics import score_ranking, summarize_comparison

DEFAULT_BACKEND_URL = "https://d3elo6et26dlwl.cloudfront.net"
DEFAULT_FRONTEND_URL = "https://code-compass-gamma.vercel.app"
DEFAULT_AWS_REGION = "us-east-2"
DEFAULT_ECS_CLUSTER = "code-compass-cluster"
DEFAULT_ECS_SERVICE = "code-compass-api"
DEFAULT_SAGEMAKER_ENDPOINT = "code-compass-inference"
DEFAULT_REDIS_TAG_NAME = "code-compass-prod-redis"
DEFAULT_QDRANT_URL = "https://552c5eb7-618c-47bb-b47c-c9bd88e4d33d.us-east-1-1.aws.cloud.qdrant.io"
DEFAULT_EVAL_COLLECTION = "code_compass_v1_baseline"
DEFAULT_PINNED_MANIFEST = SERVER_ROOT / "evals/fixtures/phase2c_corpus_manifest.json"
DEFAULT_RESULTS_DIR = SERVER_ROOT / "evals/results"

# Published on-demand us-east-2 rates (USD) for cost estimation.
BEDROCK_INPUT_USD_PER_1M = 0.15
BEDROCK_OUTPUT_USD_PER_1M = 0.60
SAGEMAKER_G5_XLARGE_USD_PER_HR = 1.408
ECS_2VCPU_8GB_USD_PER_HR = 0.1165
EC2_T4G_MICRO_USD_PER_HR = 0.0095
ALB_USD_PER_HR = 0.0225
PUBLIC_IPV4_USD_PER_HR = 0.005


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _git_commit_sha() -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_secret(sm_client, env_name: str, secret_id: str) -> str:
    value = os.getenv(env_name, "").strip()
    if value:
        return value
    return sm_client.get_secret_value(SecretId=secret_id)["SecretString"].strip()


def _load_secrets(region: str) -> dict[str, str]:
    sm = boto3.client("secretsmanager", region_name=region)
    return {
        "proxy_shared_secret": _resolve_secret(
            sm, "PROXY_SHARED_SECRET", "code-compass/prod/proxy-shared-secret"
        ),
        "metrics_api_token": _resolve_secret(
            sm, "METRICS_API_TOKEN", "code-compass/prod/metrics-api-token"
        ),
        "qdrant_api_key": _resolve_secret(
            sm, "QDRANT_API_KEY", "code-compass/prod/qdrant-api-key"
        ),
    }


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "count": len(values),
        "min": round(min(values), 3),
        "mean": round(statistics.fmean(values), 3),
        "p50": round(percentile(values, 50) or 0.0, 3),
        "p95": round(percentile(values, 95) or 0.0, 3),
        "p99": round(percentile(values, 99) or 0.0, 3),
        "max": round(max(values), 3),
    }


def collect_aws_deployment_metadata(region: str) -> dict[str, Any]:
    """Read-only inspection of ECS, SageMaker, EC2 Redis, and Budgets."""
    ecs = boto3.client("ecs", region_name=region)
    sm = boto3.client("sagemaker", region_name=region)
    ec2 = boto3.client("ec2", region_name=region)
    elbv2 = boto3.client("elbv2", region_name=region)

    svc = ecs.describe_services(
        cluster=DEFAULT_ECS_CLUSTER, services=[DEFAULT_ECS_SERVICE]
    )["services"][0]
    td = ecs.describe_task_definition(taskDefinition=svc["taskDefinition"])["taskDefinition"]
    tasks = ecs.list_tasks(cluster=DEFAULT_ECS_CLUSTER, serviceName=DEFAULT_ECS_SERVICE)["taskArns"]
    running_task = (
        ecs.describe_tasks(cluster=DEFAULT_ECS_CLUSTER, tasks=[tasks[0]])["tasks"][0]
        if tasks
        else {}
    )

    endpoint = sm.describe_endpoint(EndpointName=DEFAULT_SAGEMAKER_ENDPOINT)
    ep_cfg = sm.describe_endpoint_config(EndpointConfigName=endpoint["EndpointConfigName"])
    model_name = ep_cfg["ProductionVariants"][0]["ModelName"]
    sm_model = sm.describe_model(ModelName=model_name)

    instances = ec2.describe_instances(
        Filters=[
            {"Name": "tag:Name", "Values": [DEFAULT_REDIS_TAG_NAME]},
            {"Name": "instance-state-name", "Values": ["running", "pending", "stopped"]},
        ]
    )["Reservations"]
    redis_inst = instances[0]["Instances"][0] if instances else {}

    tgs = elbv2.describe_target_groups(Names=["code-compass-prod-tg"])["TargetGroups"]
    alb_arns = tgs[0].get("LoadBalancerArns", []) if tgs else []
    alb_dim = alb_arns[0].split("loadbalancer/", 1)[1] if alb_arns else None
    tg_dim = tgs[0]["TargetGroupArn"].split(":targetgroup/", 1)[1] if tgs else None
    if tg_dim:
        tg_dim = f"targetgroup/{tg_dim}"

    container = td["containerDefinitions"][0]
    env_map = {item["name"]: item["value"] for item in container.get("environment", [])}
    sm_env = dict(sm_model["PrimaryContainer"].get("Environment", {}))

    return {
        "aws_region": region,
        "ecs": {
            "cluster": DEFAULT_ECS_CLUSTER,
            "service": DEFAULT_ECS_SERVICE,
            "task_definition": svc["taskDefinition"],
            "cpu": td["cpu"],
            "memory": td["memory"],
            "desired_count": svc["desiredCount"],
            "running_count": svc["runningCount"],
            "image": container["image"],
            "running_image_digest": (
                running_task.get("containers", [{}])[0].get("imageDigest")
            ),
            "environment": env_map,
            "secret_names": [s["name"] for s in container.get("secrets", [])],
        },
        "sagemaker": {
            "endpoint_name": endpoint["EndpointName"],
            "status": endpoint["EndpointStatus"],
            "endpoint_config": endpoint["EndpointConfigName"],
            "instance_type": ep_cfg["ProductionVariants"][0]["InstanceType"],
            "instance_count": ep_cfg["ProductionVariants"][0]["InitialInstanceCount"],
            "image": sm_model["PrimaryContainer"]["Image"],
            "environment": sm_env,
        },
        "redis_ec2": {
            "instance_id": redis_inst.get("InstanceId"),
            "instance_type": redis_inst.get("InstanceType"),
            "architecture": redis_inst.get("Architecture"),
            "state": redis_inst.get("State", {}).get("Name"),
            "private_ip": redis_inst.get("PrivateIpAddress"),
        },
        "alb_dimensions": {
            "load_balancer": alb_dim,
            "target_group": tg_dim,
        },
    }


def collect_redis_ssm_snapshot(region: str, instance_id: str) -> dict[str, Any]:
    """Capture Redis INFO and host free memory via SSM without printing secrets."""
    if not instance_id:
        return {"available": False, "reason": "missing_instance_id"}
    ssm = boto3.client("ssm", region_name=region)
    cmd = (
        "docker exec code-compass-redis sh -c "
        "'REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli CONFIG GET maxmemory maxmemory-policy save appendonly && "
        "REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli INFO server memory stats cpu clients commandstats' "
        "&& free -m"
    )
    resp = ssm.send_command(
        InstanceIds=[instance_id],
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": [cmd]},
    )
    cmd_id = resp["Command"]["CommandId"]
    for _ in range(20):
        time.sleep(1.0)
        inv = ssm.get_command_invocation(CommandId=cmd_id, InstanceId=instance_id)
        if inv["Status"] in {"Success", "Failed", "Cancelled", "TimedOut"}:
            break
    if inv.get("Status") != "Success":
        return {"available": False, "status": inv.get("Status"), "stderr": inv.get("StandardErrorContent", "")[:500]}

    raw = inv.get("StandardOutputContent", "")
    parsed: dict[str, Any] = {"available": True, "config": {}, "info": {}, "commandstats": {}, "host_memory_mb": {}}
    lines = [line.rstrip("\r") for line in raw.splitlines()]
    idx = 0
    while idx + 1 < len(lines) and not lines[idx].startswith("#") and not lines[idx].startswith("total"):
        if lines[idx] in {"save", "appendonly", "maxmemory", "maxmemory-policy"}:
            parsed["config"][lines[idx]] = lines[idx + 1]
            idx += 2
        else:
            idx += 1
    for line in lines:
        if line.startswith("cmdstat_"):
            name, rest = line.split(":", 1)
            kv = dict(part.split("=", 1) for part in rest.split(",") if "=" in part)
            parsed["commandstats"][name.removeprefix("cmdstat_")] = kv
        elif ":" in line and not line.startswith("#") and not line.startswith("Mem:") and not line.startswith("Swap:"):
            k, v = line.split(":", 1)
            parsed["info"][k] = v
        elif line.startswith("Mem:"):
            parts = line.split()
            if len(parts) >= 7:
                parsed["host_memory_mb"] = {
                    "total": int(parts[1]),
                    "used": int(parts[2]),
                    "free": int(parts[3]),
                    "buff_cache": int(parts[5]),
                    "available": int(parts[6]),
                }
    return parsed


def collect_cloudwatch_window(
    region: str,
    metadata: dict[str, Any],
    start_time: datetime,
    end_time: datetime,
) -> dict[str, Any]:
    """Query CloudWatch aggregate metrics across ECS, SageMaker, EC2, and ALB."""
    cw = boto3.client("cloudwatch", region_name=region)
    start = start_time - timedelta(minutes=1)
    end = end_time + timedelta(minutes=1)

    metric_specs = [
        ("ecs_cpu_percent", "AWS/ECS", "CPUUtilization", [
            {"Name": "ClusterName", "Value": DEFAULT_ECS_CLUSTER},
            {"Name": "ServiceName", "Value": DEFAULT_ECS_SERVICE},
        ], ["Average", "Maximum"]),
        ("ecs_memory_percent", "AWS/ECS", "MemoryUtilization", [
            {"Name": "ClusterName", "Value": DEFAULT_ECS_CLUSTER},
            {"Name": "ServiceName", "Value": DEFAULT_ECS_SERVICE},
        ], ["Average", "Maximum"]),
        ("sagemaker_gpu_utilization_percent", "/aws/sagemaker/Endpoints", "GPUUtilization", [
            {"Name": "EndpointName", "Value": DEFAULT_SAGEMAKER_ENDPOINT},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ], ["Average", "Maximum"]),
        ("sagemaker_gpu_memory_utilization_percent", "/aws/sagemaker/Endpoints", "GPUMemoryUtilization", [
            {"Name": "EndpointName", "Value": DEFAULT_SAGEMAKER_ENDPOINT},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ], ["Average", "Maximum"]),
        ("sagemaker_cpu_utilization_percent", "/aws/sagemaker/Endpoints", "CPUUtilization", [
            {"Name": "EndpointName", "Value": DEFAULT_SAGEMAKER_ENDPOINT},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ], ["Average", "Maximum"]),
        ("sagemaker_memory_utilization_percent", "/aws/sagemaker/Endpoints", "MemoryUtilization", [
            {"Name": "EndpointName", "Value": DEFAULT_SAGEMAKER_ENDPOINT},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ], ["Average", "Maximum"]),
        ("sagemaker_invocations", "AWS/SageMaker", "Invocations", [
            {"Name": "EndpointName", "Value": DEFAULT_SAGEMAKER_ENDPOINT},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ], ["Sum"]),
        ("sagemaker_model_latency_us", "AWS/SageMaker", "ModelLatency", [
            {"Name": "EndpointName", "Value": DEFAULT_SAGEMAKER_ENDPOINT},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ], ["Average", "Maximum"]),
        ("sagemaker_overhead_latency_us", "AWS/SageMaker", "OverheadLatency", [
            {"Name": "EndpointName", "Value": DEFAULT_SAGEMAKER_ENDPOINT},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ], ["Average", "Maximum"]),
        ("sagemaker_invocation_4xx", "AWS/SageMaker", "Invocation4XXErrors", [
            {"Name": "EndpointName", "Value": DEFAULT_SAGEMAKER_ENDPOINT},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ], ["Sum"]),
        ("sagemaker_invocation_5xx", "AWS/SageMaker", "Invocation5XXErrors", [
            {"Name": "EndpointName", "Value": DEFAULT_SAGEMAKER_ENDPOINT},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ], ["Sum"]),
        ("sagemaker_model_errors", "AWS/SageMaker", "InvocationModelErrors", [
            {"Name": "EndpointName", "Value": DEFAULT_SAGEMAKER_ENDPOINT},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ], ["Sum"]),
    ]

    redis_id = metadata.get("redis_ec2", {}).get("instance_id")
    if redis_id:
        for key, metric_name, stats in [
            ("redis_ec2_cpu_percent", "CPUUtilization", ["Average", "Maximum"]),
            ("redis_ec2_cpu_credit_usage", "CPUCreditUsage", ["Sum", "Average"]),
            ("redis_ec2_cpu_credit_balance", "CPUCreditBalance", ["Minimum", "Average"]),
            ("redis_ec2_network_in_bytes", "NetworkIn", ["Sum"]),
            ("redis_ec2_network_out_bytes", "NetworkOut", ["Sum"]),
        ]:
            metric_specs.append((key, "AWS/EC2", metric_name, [{"Name": "InstanceId", "Value": redis_id}], stats))

    alb_dim = metadata.get("alb_dimensions", {}).get("load_balancer")
    if alb_dim:
        for key, metric_name, stats in [
            ("alb_request_count", "RequestCount", ["Sum"]),
            ("alb_target_response_time_s", "TargetResponseTime", ["Average", "Maximum"]),
            ("alb_http_5xx", "HTTPCode_Target_5XX_Count", ["Sum"]),
        ]:
            metric_specs.append((key, "AWS/ApplicationELB", metric_name, [{"Name": "LoadBalancer", "Value": alb_dim}], stats))

    output: dict[str, Any] = {
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "period_seconds": 60,
        "metrics": {},
        "unavailable_metrics": {
            "redis_ec2_host_os_memory_cloudwatch": "CloudWatch Agent not installed on Redis EC2; use SSM free -m and Redis INFO memory instead.",
            "sagemaker_gpu_queue_wait_direct": "inference_app.py does not emit queue_wait_ms; infer from ModelLatency elevation under concurrency.",
        },
    }
    for key, ns, name, dims, stats in metric_specs:
        resp = cw.get_metric_statistics(
            Namespace=ns,
            MetricName=name,
            Dimensions=dims,
            StartTime=start,
            EndTime=end,
            Period=60,
            Statistics=stats,
        )
        pts = sorted(resp.get("Datapoints", []), key=lambda item: item["Timestamp"])
        output["metrics"][key] = [
            {
                "timestamp": pt["Timestamp"].isoformat(),
                **{s: pt[s] for s in stats if s in pt},
            }
            for pt in pts
        ]
    return output


def fetch_cache_metrics(client: httpx.Client, backend_url: str, secrets: dict[str, str]) -> dict[str, Any]:
    resp = client.get(
        f"{backend_url.rstrip('/')}/api/metrics/cache",
        headers={
            "X-Proxy-Secret": secrets["proxy_shared_secret"],
            "X-Metrics-Token": secrets["metrics_api_token"],
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    return resp.json()


def _cache_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    for ns, after_vals in after.get("namespaces", {}).items():
        before_vals = before.get("namespaces", {}).get(ns, {})
        delta[ns] = {
            field: round(after_vals.get(field, 0) - before_vals.get(field, 0), 3)
            for field in ("hits", "misses", "writes", "skips", "errors", "invalidations", "op_count", "op_total_ms")
        }
    return delta


def _estimate_cost(input_tokens: int, output_tokens: int, duration_seconds: float) -> dict[str, Any]:
    bedrock_usd = (
        (input_tokens / 1_000_000) * BEDROCK_INPUT_USD_PER_1M
        + (output_tokens / 1_000_000) * BEDROCK_OUTPUT_USD_PER_1M
    )
    hours = duration_seconds / 3600.0
    infra_hourly = (
        SAGEMAKER_G5_XLARGE_USD_PER_HR
        + ECS_2VCPU_8GB_USD_PER_HR
        + EC2_T4G_MICRO_USD_PER_HR
        + ALB_USD_PER_HR
        + (2 * PUBLIC_IPV4_USD_PER_HR)
    )
    return {
        "bedrock_input_tokens": input_tokens,
        "bedrock_output_tokens": output_tokens,
        "bedrock_estimated_usd": round(bedrock_usd, 6),
        "aws_infra_duration_seconds": round(duration_seconds, 2),
        "aws_infra_hourly_rate_usd": round(infra_hourly, 4),
        "aws_infra_estimated_usd": round(infra_hourly * hours, 4),
        "total_estimated_usd": round(bedrock_usd + (infra_hourly * hours), 4),
    }


def _stream_sse_query(
    client: httpx.Client,
    *,
    base_url: str,
    via_vercel: bool,
    session_id: str,
    proxy_secret: Optional[str],
    repo_id: int,
    question: str,
    top_k: int = 8,
    history: Optional[list[dict]] = None,
    cancel_after_first_delta: bool = False,
    request_id: Optional[str] = None,
) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-Session-Id": session_id,
    }
    if not via_vercel and proxy_secret:
        headers["X-Proxy-Secret"] = proxy_secret

    payload = {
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
                "response_request_id": resp.headers.get("x-request-id"),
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
                    except json.JSONDecodeError:
                        parsed = {"raw": raw_data}
                    etype = parsed.get("type", event_name) if isinstance(parsed, dict) else event_name
                    event_counts[etype] = event_counts.get(etype, 0) + 1
                    if etype == "delta":
                        delta_chars += len(parsed.get("text", ""))
                        if first_delta_ms is None:
                            first_delta_ms = round((time.perf_counter() - started) * 1000, 2)
                        if cancel_after_first_delta:
                            cancelled = True
                            break
                    elif etype == "done":
                        done_payload = parsed
                    elif etype == "error":
                        error_payload = parsed
                event_name = "message"
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())

    total_ms = round((time.perf_counter() - started) * 1000, 2)
    server_metrics = (done_payload or error_payload or {}).get("metrics", {})
    return {
        "ok": cancelled or (done_payload is not None and error_payload is None),
        "status_code": status_code,
        "response_request_id": resp.headers.get("x-request-id"),
        "cancelled_by_client": cancelled,
        "client_first_byte_ms": first_byte_ms,
        "client_first_delta_ms": first_delta_ms,
        "client_total_ms": total_ms,
        "delta_chars": delta_chars,
        "event_counts": event_counts,
        "server_metrics": server_metrics,
        "citations_count": len((done_payload or {}).get("citations", [])),
        "sources_count": len((done_payload or {}).get("sources", [])),
        "error_class": (
            None if (cancelled or (done_payload is not None and error_payload is None))
            else (error_payload or {}).get("code", "stream_error")
        ),
    }


def _http_post_json(
    client: httpx.Client,
    url: str,
    *,
    session_id: str,
    proxy_secret: Optional[str],
    payload: dict[str, Any],
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any], float]:
    headers = {"Content-Type": "application/json", "X-Session-Id": session_id}
    if proxy_secret:
        headers["X-Proxy-Secret"] = proxy_secret
    started = time.perf_counter()
    resp = client.post(url, headers=headers, json=payload, timeout=timeout)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    try:
        body = resp.json()
    except Exception:
        body = {"raw": resp.text[:300]}
    return resp.status_code, body, elapsed_ms


def _ensure_repo_indexed(
    client: httpx.Client,
    backend_url: str,
    secrets: dict[str, str],
    session_id: str,
    github_url: str,
    *,
    reindex: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    status, body, ack_ms = _http_post_json(
        client,
        f"{backend_url.rstrip('/')}/api/repos/index",
        session_id=session_id,
        proxy_secret=secrets["proxy_shared_secret"],
        payload={"github_url": github_url, "reindex": reindex},
    )
    if status != 200:
        raise RuntimeError(f"POST /api/repos/index failed ({status}): {body}")
    repo = body["repo"]
    job = body.get("job")
    while job and job.get("status") not in {"indexed", "failed", "completed"}:
        time.sleep(1.5)
        r = client.get(
            f"{backend_url.rstrip('/')}/api/jobs/{job['job_id']}",
            headers={"X-Session-Id": session_id, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
            timeout=15.0,
        )
        r.raise_for_status()
        job = r.json()
        if job.get("status") == "failed":
            raise RuntimeError(f"Indexing job failed: {job}")
    r_repo = client.get(
        f"{backend_url.rstrip('/')}/api/repos/{repo['id']}",
        headers={"X-Session-Id": session_id, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
        timeout=15.0,
    )
    r_repo.raise_for_status()
    return {
        "repo": r_repo.json(),
        "job": job,
        "ack_ms": ack_ms,
        "total_duration_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def _save_artifact(name: str, payload: dict[str, Any], output: Optional[Path]) -> Path:
    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = _utc_now().strftime("%Y%m%dT%H%M%SZ")
    path = output or (DEFAULT_RESULTS_DIR / f"{name}_{ts}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def cmd_phase_a(args: argparse.Namespace) -> dict[str, Any]:
    """Read-only AWS, Redis SSM, Qdrant, and endpoint health verification."""
    started_at = _utc_now()
    secrets = _load_secrets(args.region)
    metadata = collect_aws_deployment_metadata(args.region)
    redis_snapshot = collect_redis_ssm_snapshot(args.region, metadata["redis_ec2"]["instance_id"])
    with httpx.Client() as client:
        cf_health = client.get(f"{args.backend_url.rstrip('/')}/api/health", timeout=15.0)
        vercel_health = client.get(f"{args.frontend_url.rstrip('/')}/api/health", timeout=15.0)
        cache_metrics = fetch_cache_metrics(client, args.backend_url, secrets)

    cw = collect_cloudwatch_window(args.region, metadata, started_at - timedelta(minutes=15), _utc_now())
    payload = {
        "schema_version": 1,
        "phase": "phase_a_verification",
        "timestamp": _utc_now().isoformat(),
        "git_commit_sha": _git_commit_sha(),
        "dataset_hash": _sha256_file(SERVER_ROOT / "evals/sample_eval_set.json"),
        "aws_configuration": metadata,
        "health_checks": {
            "cloudfront_status": cf_health.status_code,
            "vercel_status": vercel_health.status_code,
        },
        "cache_metrics": cache_metrics,
        "redis_ssm_snapshot": redis_snapshot,
        "cloudwatch_baseline": cw,
    }
    out = _save_artifact("phase_a_verification", payload, args.output)
    print(f"Saved Phase A artifact: {out}")
    return payload


def cmd_phase_e(args: argparse.Namespace) -> dict[str, Any]:
    """Read-only pinned 120-question retrieval quality & stage breakdown via SageMaker."""
    from evals.run_eval import summarize_by_repository
    from evals.run_phase2c_retrieval_validation import _load_inputs

    pins, _, repositories = _load_inputs()
    manifest = json.loads(args.corpus_manifest.read_text(encoding="utf-8"))
    os.environ["QDRANT_URL"] = DEFAULT_QDRANT_URL
    os.environ["QDRANT_COLLECTION"] = args.eval_collection
    os.environ["INFERENCE_MODE"] = "sagemaker"
    os.environ["SAGEMAKER_INFERENCE_ENDPOINT_NAME"] = DEFAULT_SAGEMAKER_ENDPOINT
    os.environ["AWS_REGION"] = args.region
    os.environ["RERANKER_LOGITS_MODE"] = "last_token_logits"
    os.environ["RAG_RERANK_BATCH_SIZE"] = "8"
    os.environ["QWEN_EMBEDDING_BATCH_SIZE"] = "16"
    os.environ["REMOTE_RERANK_BATCH_SIZE"] = "16"

    secrets = _load_secrets(args.region)
    os.environ["QDRANT_API_KEY"] = secrets["qdrant_api_key"]

    import tempfile
    from src.config import Settings
    from src.performance import capture_performance
    from src.rag_system import CodebaseRAGSystem

    with tempfile.TemporaryDirectory(prefix="code-compass-phase-e-") as workdir:
        os.environ["REPO_CACHE_DIR"] = workdir
        settings = Settings.from_env(require_external_services=True)
        metadata = collect_aws_deployment_metadata(args.region)
        redis_before = collect_redis_ssm_snapshot(args.region, metadata["redis_ec2"]["instance_id"])
        started_at = _utc_now()
        rag = CodebaseRAGSystem(repo_dir=workdir, settings=settings)
        records = []
        hydration_ms: dict[str, float] = {}
        stage_timings: dict[str, list[float]] = {
            "query_embedding_ms": [],
            "dense_ms": [],
            "bm25_ms": [],
            "path_intent_ms": [],
            "reranking_ms": [],
            "hybrid_retrieval_ms": [],
        }
        try:
            from evals.run_phase2c_retrieval_validation import _pinned_url
            repo_ids = {}
            for repo_number, (repo_name, pin) in enumerate(pins["repositories"].items(), start=1):
                h_start = time.perf_counter()
                rid = rag.restore_repository_from_cache(
                    _pinned_url(pin), "phase2c-retrieval-validation", repo_number
                )
                if rid is None:
                    raise RuntimeError(f"Pinned repository cache is missing for {repo_name}")
                hydration_ms[repo_name] = round((time.perf_counter() - h_start) * 1000, 2)
                state = rag.repositories[rid]
                expected = manifest["repositories"][repo_name]
                if (
                    state.source_revision != pin["commit"]
                    or state.cache_generation != expected["cache_generation"]
                    or state.repository_key != expected["repository_key"]
                ):
                    raise RuntimeError(f"Indexed corpus changed for {repo_name}")
                repo_ids[repo_name] = rid

            for repo_id_name, repo_obj in repositories.items():
                repo_id = repo_ids[repo_id_name]
                repo_key = rag.repositories[repo_id].repository_key
                for idx, case in enumerate(repo_obj["cases"], start=1):
                    q_start = time.perf_counter()
                    with capture_performance(enabled=True, benchmark_mode=False) as prof:
                        hybrid_result = rag.answer_question(
                            repo_id=repo_id,
                            session_key="phase2c-retrieval-validation",
                            question=case["question"],
                            top_k=8,
                            history=case.get("turns", []),
                            retrieval_only=True,
                            debug_retrieval=True,
                        )
                    elapsed_ms = round((time.perf_counter() - q_start) * 1000, 2)
                    durs = prof.as_dict()["durations"]
                    trace = hybrid_result.get("conversation_trace", {})
                    shared_query = trace.get("retrieval_query") or case["question"]
                    vector_hits = rag.vector_store.search(
                        rag.embedder.embed_text(shared_query),
                        k=8,
                        repository_key=repo_key,
                    )
                    vector_paths = [m.get("file_path", "") for _, m in vector_hits]
                    hybrid_paths = [s.get("file_path", "") for s in hybrid_result.get("sources", [])]
                    rec = {
                        "id": case.get("id", case["question"]),
                        "repo": repo_id_name,
                        "question": case["question"],
                        "retrieval_query": shared_query,
                        "expected_sources": case["expected_sources"],
                        "rankings": {"vector_only": vector_paths, "hybrid_rerank": hybrid_paths},
                        "metrics": {
                            "vector_only": score_ranking(case["expected_sources"], vector_paths),
                            "hybrid_rerank": score_ranking(case["expected_sources"], hybrid_paths),
                        },
                        "retrieval_latency_ms": elapsed_ms,
                        "stage_ms": {
                            "query_embedding_ms": durs.get("query.embedding", {}).get("total_ms", 0.0),
                            "dense_ms": durs.get("retrieval.qdrant_dense", {}).get("total_ms", 0.0),
                            "bm25_ms": durs.get("retrieval.bm25", {}).get("total_ms", 0.0),
                            "path_intent_ms": durs.get("retrieval.path_intent", {}).get("total_ms", 0.0),
                            "reranking_ms": durs.get("retrieval.reranking", {}).get("total_ms", 0.0),
                        },
                    }
                    stage_timings["hybrid_retrieval_ms"].append(elapsed_ms)
                    for sk, sv in rec["stage_ms"].items():
                        stage_timings[sk].append(sv)
                    records.append(rec)
                    if idx % 20 == 0:
                        print(f"[phase-e] {repo_id_name}: {idx}/{len(repo_obj['cases'])}", file=sys.stderr, flush=True)
        finally:
            rag.reset_session_state()
            rag.close()

    ended_at = _utc_now()
    cw = collect_cloudwatch_window(args.region, metadata, started_at, ended_at)
    clarify_cases = [r for r in records if not r["rankings"]["hybrid_rerank"]]
    payload = {
        "schema_version": 1,
        "phase": "phase_e_retrieval_quality",
        "timestamp": ended_at.isoformat(),
        "git_commit_sha": _git_commit_sha(),
        "dataset_hash": _sha256_file(SERVER_ROOT / "evals/sample_eval_set.json"),
        "qdrant_collection": args.eval_collection,
        "hydration_ms": hydration_ms,
        "aws_configuration": metadata,
        "overall": summarize_comparison(records),
        "per_repository": summarize_by_repository(records),
        "clarification_queries": {
            "count": len(clarify_cases),
            "query_ids": [c["id"] for c in clarify_cases],
        },
        "latency_note": "Client-side in-process runner calling live SageMaker endpoint and Qdrant Cloud over local WAN; compare against ECS in-VPC HTTP retrieval_ms.",
        "stage_latency_distributions_ms": {k: _distribution(v) for k, v in stage_timings.items()},
        "resource_utilization": {
            "cloudwatch": cw,
            "redis_ssm_before": redis_before,
        },
        "estimated_cost": _estimate_cost(0, 0, (ended_at - started_at).total_seconds()),
        "cases": records,
    }
    out = _save_artifact("phase_e_retrieval_quality", payload, args.output)
    print(f"Saved Phase E artifact: {out}")
    return payload


def cmd_phase_c_d(args: argparse.Namespace) -> dict[str, Any]:
    """Run bounded HTTP/SSE latency (Phase C) and concurrency (Phase D) benchmarks."""
    if not args.allow_paid_bedrock:
        raise PermissionError("Live Bedrock SSE benchmarks require --allow-paid-bedrock after approval.")
    secrets = _load_secrets(args.region)
    metadata = collect_aws_deployment_metadata(args.region)
    cases = [
        "What does MarkupSafe's escape function do and where is it implemented?",
        "How does MarkupSafe handle soft_str and Markup string concatenation?",
        "Where is the native C speedup or fallback implementation located in MarkupSafe?",
        "How does MarkupSafe integrate with __html__ protocol objects?",
    ]
    repo_url = args.benchmark_repo_url
    client_counts = [int(c) for c in args.clients.split(",")]
    extra_warmup = 0 if args.skip_warmup_sse else 2
    total_planned = sum(c * args.requests_per_client for c in client_counts) + extra_warmup
    if total_planned > args.max_paid_requests:
        raise RuntimeError(
            f"Planned paid requests ({total_planned}) exceeds --max-paid-requests ({args.max_paid_requests})."
        )

    started_at = _utc_now()
    redis_before = collect_redis_ssm_snapshot(args.region, metadata["redis_ec2"]["instance_id"])
    raw_requests: list[dict[str, Any]] = []
    concurrency_results: list[dict[str, Any]] = []
    aborted_reason: Optional[str] = None

    with httpx.Client() as client:
        cache_before = fetch_cache_metrics(client, args.backend_url, secrets)
        prep_session = f"bench-prep-{uuid.uuid4().hex[:10]}"
        repo_info = _ensure_repo_indexed(client, args.backend_url, secrets, prep_session, repo_url, reindex=False)
        repo_id = repo_info["repo"]["id"]

        if not args.skip_warmup_sse:
            for idx, question in enumerate(cases[:2]):
                via_vercel = idx == 1
                res = _stream_sse_query(
                    client,
                    base_url=args.frontend_url if via_vercel else args.backend_url,
                    via_vercel=via_vercel,
                    session_id=prep_session,
                    proxy_secret=secrets["proxy_shared_secret"],
                    repo_id=repo_id,
                    question=question,
                )
                res["stage"] = "vercel_proxy_sse" if via_vercel else "cloudfront_sse"
                raw_requests.append(res)

        # Concurrency progression
        for clients_n in client_counts:
            stage_start = _utc_now()
            stage_records: list[dict[str, Any]] = []
            lock = threading.Lock()
            barrier = threading.Barrier(clients_n)

            def worker(worker_idx: int) -> None:
                ws_id = f"bench-c{clients_n}-w{worker_idx}-{uuid.uuid4().hex[:8]}"
                with httpx.Client() as w_client:
                    w_repo = _ensure_repo_indexed(w_client, args.backend_url, secrets, ws_id, repo_url, reindex=False)
                    w_repo_id = w_repo["repo"]["id"]
                    barrier.wait()
                    for req_i in range(args.requests_per_client):
                        q = cases[(worker_idx + req_i) % len(cases)]
                        r = _stream_sse_query(
                            w_client,
                            base_url=args.backend_url,
                            via_vercel=False,
                            session_id=ws_id,
                            proxy_secret=secrets["proxy_shared_secret"],
                            repo_id=w_repo_id,
                            question=q,
                        )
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
            raw_requests.extend(stage_records)

            latencies = [r["client_total_ms"] for r in stage_records if r["ok"]]
            rate_limited = sum(1 for r in stage_records if r.get("error_class") == "rate_limit")
            infra_errors = sum(1 for r in stage_records if not r["ok"] and r.get("error_class") != "rate_limit")
            summary = summarize_latency(latencies, elapsed_seconds=wall_s, errors=rate_limited + infra_errors)
            summary.update({
                "clients": clients_n,
                "rate_limit_429_count": rate_limited,
                "infra_error_count": infra_errors,
                "bedrock_ttft_ms": _distribution([r["server_metrics"]["bedrock_ttft_ms"] for r in stage_records if r.get("server_metrics", {}).get("bedrock_ttft_ms") is not None]),
                "e2e_ttft_ms": _distribution([r["server_metrics"]["e2e_ttft_ms"] for r in stage_records if r.get("server_metrics", {}).get("e2e_ttft_ms") is not None]),
                "retrieval_ms": _distribution([r["server_metrics"]["retrieval_ms"] for r in stage_records if r.get("server_metrics", {}).get("retrieval_ms") is not None]),
                "generation_ms": _distribution([r["server_metrics"]["generation_ms"] for r in stage_records if r.get("server_metrics", {}).get("generation_ms") is not None]),
                "output_tokens_per_sec": _distribution([r["server_metrics"]["output_tokens_per_sec"] for r in stage_records if r.get("server_metrics", {}).get("output_tokens_per_sec") is not None]),
                "stage_window": {"start": stage_start.isoformat(), "end": _utc_now().isoformat()},
            })
            concurrency_results.append(summary)
            err_rate = (rate_limited + infra_errors) / len(stage_records) if stage_records else 0.0
            if err_rate > args.abort_error_rate:
                aborted_reason = f"Aborted after clients={clients_n}: error_rate={err_rate:.2f} > {args.abort_error_rate:.2f}"
                break

        cache_after = fetch_cache_metrics(client, args.backend_url, secrets)

    ended_at = _utc_now()
    redis_after = collect_redis_ssm_snapshot(args.region, metadata["redis_ec2"]["instance_id"])
    cw = collect_cloudwatch_window(args.region, metadata, started_at, ended_at)
    in_tok = sum((r.get("server_metrics", {}).get("input_tokens") or 0) for r in raw_requests)
    out_tok = sum((r.get("server_metrics", {}).get("output_tokens") or 0) for r in raw_requests)
    payload = {
        "schema_version": 1,
        "phase": "phase_c_d_live_aws",
        "timestamp": ended_at.isoformat(),
        "git_commit_sha": _git_commit_sha(),
        "aws_configuration": metadata,
        "workload_configuration": {
            "repository_url": repo_url,
            "clients": client_counts,
            "requests_per_client": args.requests_per_client,
            "abort_error_rate": args.abort_error_rate,
            "aborted_reason": aborted_reason,
        },
        "cache_delta": _cache_delta(cache_before, cache_after),
        "concurrency_results": concurrency_results,
        "raw_requests": raw_requests,
        "resource_utilization": {
            "cloudwatch": cw,
            "redis_ssm_before": redis_before,
            "redis_ssm_after": redis_after,
        },
        "estimated_cost": _estimate_cost(in_tok, out_tok, (ended_at - started_at).total_seconds()),
    }
    out = _save_artifact("phase_c_d_live_aws", payload, args.output)
    print(f"Saved Phase C/D artifact: {out}")
    return payload


def cmd_phase_b(args: argparse.Namespace) -> dict[str, Any]:
    """Run Phase B functional acceptance tests against CloudFront and Vercel."""
    if not args.allow_paid_bedrock:
        raise PermissionError("Phase B SSE/multi-turn validation requires --allow-paid-bedrock after approval.")
    secrets = _load_secrets(args.region)
    metadata = collect_aws_deployment_metadata(args.region)
    started_at = _utc_now()
    redis_before = collect_redis_ssm_snapshot(args.region, metadata["redis_ec2"]["instance_id"])
    session_id = f"phase-b-{uuid.uuid4().hex[:10]}"
    checks: dict[str, Any] = {}
    raw_requests: list[dict[str, Any]] = []

    with httpx.Client() as client:
        cache_before = fetch_cache_metrics(client, args.backend_url, secrets)

        # 1. Reopen existing repository + cold/warm query cache check
        reopen = _ensure_repo_indexed(
            client, args.backend_url, secrets, session_id, args.benchmark_repo_url, reindex=False
        )
        repo_id = reopen["repo"]["id"]
        checks["repo_reopen"] = {
            "passed": reopen["repo"]["status"] == "indexed" and bool(reopen["repo"].get("cache_hit")),
            "repo_id": repo_id,
            "cache_hit": reopen["repo"].get("cache_hit"),
            "duration_ms": reopen["total_duration_ms"],
        }

        # 2. Optional mutating full index + reopen + branch switch + cold/warm on isolated repo
        if args.allow_mutating_index:
            full_idx = _ensure_repo_indexed(
                client, args.backend_url, secrets, session_id, args.isolated_repo_url, reindex=True
            )
            reopen_iso_session = f"phase-b-iso-{uuid.uuid4().hex[:8]}"
            reopen_iso = _ensure_repo_indexed(
                client, args.backend_url, secrets, reopen_iso_session, args.isolated_repo_url, reindex=False
            )
            branch_idx = _ensure_repo_indexed(
                client, args.backend_url, secrets, session_id, args.isolated_branch_url, reindex=False
            )
            chunks_n = full_idx["repo"].get("chunk_count") or 0
            dur_s = full_idx["total_duration_ms"] / 1000.0
            checks["full_index_isolated"] = {
                "passed": full_idx["repo"]["status"] == "indexed",
                "chunk_count": chunks_n,
                "file_count": full_idx["repo"].get("file_count"),
                "ack_ms": full_idx["ack_ms"],
                "duration_ms": full_idx["total_duration_ms"],
                "chunks_per_second": round(chunks_n / dur_s, 2) if dur_s > 0 else 0.0,
            }
            checks["isolated_repo_reopen"] = {
                "passed": reopen_iso["repo"]["status"] == "indexed" and bool(reopen_iso["repo"].get("cache_hit")),
                "cache_hit": reopen_iso["repo"].get("cache_hit"),
                "duration_ms": reopen_iso["total_duration_ms"],
            }
            checks["branch_switch"] = {
                "passed": branch_idx["repo"]["status"] == "indexed",
                "branch": branch_idx["repo"].get("branch"),
                "duration_ms": branch_idx["total_duration_ms"],
            }
            iso_q = "How does URLSafeTimedSerializer sign and verify tokens in itsdangerous?"
            iso_cold = _stream_sse_query(
                client,
                base_url=args.backend_url,
                via_vercel=False,
                session_id=session_id,
                proxy_secret=secrets["proxy_shared_secret"],
                repo_id=full_idx["repo"]["id"],
                question=iso_q,
            )
            iso_warm = _stream_sse_query(
                client,
                base_url=args.backend_url,
                via_vercel=False,
                session_id=reopen_iso_session,
                proxy_secret=secrets["proxy_shared_secret"],
                repo_id=reopen_iso["repo"]["id"],
                question=iso_q,
            )
            raw_requests.extend([iso_cold, iso_warm])
            checks["isolated_cold_vs_warm_query"] = {
                "passed": iso_cold["ok"] and iso_warm["ok"],
                "cold_server_metrics": iso_cold.get("server_metrics"),
                "warm_server_metrics": iso_warm.get("server_metrics"),
                "cold_client_total_ms": iso_cold.get("client_total_ms"),
                "warm_client_total_ms": iso_warm.get("client_total_ms"),
            }
        else:
            checks["full_index_isolated"] = {"skipped": True, "reason": "--allow-mutating-index not set"}
            checks["branch_switch"] = {"skipped": True, "reason": "--allow-mutating-index not set"}

        # 3. CloudFront SSE streaming + citation check
        q1 = "How does MarkupSafe escape HTML special characters, and where is it implemented?"
        sse_cf = _stream_sse_query(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_id,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=repo_id,
            question=q1,
        )
        raw_requests.append(sse_cf)
        checks["cloudfront_sse_and_citations"] = {
            "passed": sse_cf["ok"] and sse_cf.get("citations_count", 0) > 0,
            "citations_count": sse_cf.get("citations_count"),
            "server_metrics": sse_cf.get("server_metrics"),
        }

        # 4. Warm Redis cache hit (same query repeated in fresh session)
        warm_session = f"phase-b-warm-{uuid.uuid4().hex[:8]}"
        warm_repo = _ensure_repo_indexed(
            client, args.backend_url, secrets, warm_session, args.benchmark_repo_url, reindex=False
        )
        sse_warm = _stream_sse_query(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=warm_session,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=warm_repo["repo"]["id"],
            question=q1,
        )
        raw_requests.append(sse_warm)
        checks["warm_cache_query"] = {"passed": sse_warm["ok"], "server_metrics": sse_warm.get("server_metrics")}

        # 5. Vercel proxy SSE streaming
        sse_vercel = _stream_sse_query(
            client,
            base_url=args.frontend_url,
            via_vercel=True,
            session_id=session_id,
            proxy_secret=None,
            repo_id=repo_id,
            question="Where does MarkupSafe define soft_str and how does it behave?",
        )
        raw_requests.append(sse_vercel)
        checks["vercel_proxy_sse"] = {
            "passed": sse_vercel["ok"] and sse_vercel.get("delta_chars", 0) > 0,
            "client_first_delta_ms": sse_vercel.get("client_first_delta_ms"),
            "server_metrics": sse_vercel.get("server_metrics"),
        }

        # 6. Multi-turn conversation
        sse_mt = _stream_sse_query(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_id,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=repo_id,
            question="How does its C extension speed that up compared to the Python fallback?",
            history=[
                {"role": "user", "content": q1},
                {"role": "assistant", "content": "MarkupSafe escapes &, <, >, ', and \" via escape()."},
            ],
        )
        raw_requests.append(sse_mt)
        checks["multi_turn"] = {"passed": sse_mt["ok"], "server_metrics": sse_mt.get("server_metrics")}

        # 7. Streaming cancellation + post-cancel health
        sse_cancel = _stream_sse_query(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_id,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=repo_id,
            question="Explain every file in MarkupSafe in detail.",
            cancel_after_first_delta=True,
        )
        raw_requests.append(sse_cancel)
        post_health = client.get(f"{args.backend_url.rstrip('/')}/api/health", timeout=10.0)
        checks["stream_cancellation"] = {
            "passed": bool(sse_cancel.get("cancelled_by_client")) and post_health.status_code == 200,
            "post_cancel_health_status": post_health.status_code,
        }

        cache_after = fetch_cache_metrics(client, args.backend_url, secrets)

    ended_at = _utc_now()
    redis_after = collect_redis_ssm_snapshot(args.region, metadata["redis_ec2"]["instance_id"])
    in_tok = sum((r.get("server_metrics", {}).get("input_tokens") or 0) for r in raw_requests)
    out_tok = sum((r.get("server_metrics", {}).get("output_tokens") or 0) for r in raw_requests)
    payload = {
        "schema_version": 1,
        "phase": "phase_b_functional",
        "timestamp": ended_at.isoformat(),
        "git_commit_sha": _git_commit_sha(),
        "aws_configuration": metadata,
        "checks": checks,
        "cache_delta": _cache_delta(cache_before, cache_after),
        "cloudwatch": collect_cloudwatch_window(args.region, metadata, started_at, ended_at),
        "redis_ssm_before": redis_before,
        "redis_ssm_after": redis_after,
        "estimated_cost": _estimate_cost(in_tok, out_tok, (ended_at - started_at).total_seconds()),
        "raw_requests": raw_requests,
    }
    out = _save_artifact("phase_b_functional", payload, args.output)
    print(f"Saved Phase B artifact: {out}")
    return payload


def cmd_gpu_baseline(args: argparse.Namespace) -> dict[str, Any]:
    """Direct SageMaker GPU baseline for embedding-only and reranking-only workloads."""
    from botocore.config import Config as BotoConfig

    workload_path = args.workload_file
    workload = json.loads(workload_path.read_text(encoding="utf-8"))
    workload_sha256 = _sha256_file(workload_path)
    metadata = collect_aws_deployment_metadata(args.region)
    client_counts = [int(c) for c in args.clients.split(",")]
    workloads_to_run = (
        ["embedding", "reranking"] if args.workload == "both" else [args.workload]
    )

    started_at = _utc_now()
    results: dict[str, list[dict[str, Any]]] = {}
    sm_config = BotoConfig(
        connect_timeout=10,
        read_timeout=180,
        max_pool_connections=32,
        retries={"max_attempts": 1, "mode": "standard"},
    )

    for w_name in workloads_to_run:
        results[w_name] = []
        if w_name == "embedding":
            body_dict = {
                "action": "embed_batch",
                "payload": {"texts": workload["embedding_workload"]["texts"]},
            }
            items_per_req = len(workload["embedding_workload"]["texts"])
        else:
            body_dict = {
                "action": "score_relevance_batch",
                "payload": {
                    "query": workload["reranking_workload"]["query"],
                    "documents": workload["reranking_workload"]["documents"],
                },
            }
            items_per_req = len(workload["reranking_workload"]["documents"])
        body_bytes = json.dumps(body_dict).encode("utf-8")

        for clients_n in client_counts:
            per_worker_measured = max(1, (args.target_requests + clients_n - 1) // clients_n)
            warmups_per_worker = args.warmups_per_worker
            stage_start = _utc_now()
            records: list[dict[str, Any]] = []
            lock = threading.Lock()
            barrier = threading.Barrier(clients_n + 1)

            def run_one(sm_rt) -> dict[str, Any]:
                t0 = time.perf_counter()
                try:
                    resp = sm_rt.invoke_endpoint(
                        EndpointName=DEFAULT_SAGEMAKER_ENDPOINT,
                        ContentType="application/json",
                        Accept="application/json",
                        Body=body_bytes,
                    )
                    _ = resp["Body"].read()
                    return {"ok": True, "latency_ms": round((time.perf_counter() - t0) * 1000, 3), "error_class": None}
                except Exception as exc:
                    err_code = getattr(exc, "response", {}).get("Error", {}).get("Code", type(exc).__name__)
                    msg = str(exc)
                    if "503" in msg or "ServiceUnavailable" in str(err_code) or "ModelError" in str(err_code):
                        klass = "sagemaker_503_or_queue"
                    elif "Timeout" in str(err_code) or "timed out" in msg.lower():
                        klass = "timeout"
                    else:
                        klass = str(err_code)
                    return {"ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000, 3), "error_class": klass}

            def worker() -> None:
                sm_rt = boto3.client("sagemaker-runtime", region_name=args.region, config=sm_config)
                for _ in range(warmups_per_worker):
                    run_one(sm_rt)
                barrier.wait()
                local = [run_one(sm_rt) for _ in range(per_worker_measured)]
                with lock:
                    records.extend(local)

            with ThreadPoolExecutor(max_workers=clients_n) as pool:
                futs = [pool.submit(worker) for _ in range(clients_n)]
                barrier.wait()
                wall_start = time.perf_counter()
                for f in as_completed(futs):
                    f.result()
            wall_s = time.perf_counter() - wall_start
            ok_lats = [r["latency_ms"] for r in records if r["ok"]]
            err_counts: dict[str, int] = {}
            for r in records:
                if not r["ok"]:
                    k = r["error_class"] or "unknown"
                    err_counts[k] = err_counts.get(k, 0) + 1
            errors = len(records) - len(ok_lats)
            stage_end = _utc_now()
            summary = summarize_latency(ok_lats, elapsed_seconds=wall_s, errors=errors)
            summary.update({
                "workload": w_name,
                "clients": clients_n,
                "warmup_requests_total": clients_n * warmups_per_worker,
                "measured_requests_target": clients_n * per_worker_measured,
                "items_per_request": items_per_req,
                "items_per_second": round((len(ok_lats) * items_per_req) / wall_s, 3) if wall_s > 0 else 0.0,
                "error_classifications": err_counts,
                "cloudwatch_stage": collect_cloudwatch_window(args.region, metadata, stage_start, stage_end),
            })
            results[w_name].append(summary)
            print(f"[gpu-baseline] {w_name} c={clients_n} ok={len(ok_lats)}/{len(records)} rps={summary['throughput_per_second']:.2f} p50={summary['latency_ms']['p50']}ms p95={summary['latency_ms']['p95']}ms", file=sys.stderr, flush=True)
            if (errors / len(records)) > args.abort_error_rate:
                break

    ended_at = _utc_now()
    payload = {
        "schema_version": 1,
        "phase": "gpu_scaling_baseline",
        "timestamp": ended_at.isoformat(),
        "git_commit_sha": _git_commit_sha(),
        "workload_file": str(workload_path),
        "workload_sha256": workload_sha256,
        "aws_configuration": metadata,
        "results": results,
        "cloudwatch_full": collect_cloudwatch_window(args.region, metadata, started_at, ended_at),
        "estimated_cost": _estimate_cost(0, 0, (ended_at - started_at).total_seconds()),
    }
    out = _save_artifact("gpu_scaling_baseline", payload, args.output)
    print(f"Saved GPU scaling baseline artifact: {out}")
    return payload


def cmd_retrieval_concurrency(args: argparse.Namespace) -> dict[str, Any]:
    """High-sample retrieval-only concurrency workload against code_compass_v1_baseline + live SageMaker."""
    import tempfile
    from evals.run_phase2c_retrieval_validation import _load_inputs

    pins, _, repositories = _load_inputs()
    manifest = json.loads(args.corpus_manifest.read_text(encoding="utf-8"))
    secrets = _load_secrets(args.region)
    os.environ["QDRANT_URL"] = DEFAULT_QDRANT_URL
    os.environ["QDRANT_COLLECTION"] = args.eval_collection
    os.environ["QDRANT_API_KEY"] = secrets["qdrant_api_key"]
    os.environ["INFERENCE_MODE"] = "sagemaker"
    os.environ["SAGEMAKER_INFERENCE_ENDPOINT_NAME"] = DEFAULT_SAGEMAKER_ENDPOINT
    os.environ["AWS_REGION"] = args.region
    os.environ["RERANKER_LOGITS_MODE"] = "last_token_logits"
    os.environ["RAG_RERANK_BATCH_SIZE"] = "8"
    os.environ["QWEN_EMBEDDING_BATCH_SIZE"] = "16"
    os.environ["REMOTE_RERANK_BATCH_SIZE"] = "16"

    from evals.run_phase2c_retrieval_validation import _pinned_url
    from src.config import Settings
    from src.rag_system import CodebaseRAGSystem

    metadata = collect_aws_deployment_metadata(args.region)
    client_counts = [int(c) for c in args.clients.split(",")]
    cases = [c for c in repositories[args.repo]["cases"]][:20]
    started_at = _utc_now()
    stage_summaries: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="code-compass-ret-conc-") as workdir:
        os.environ["REPO_CACHE_DIR"] = workdir
        settings = Settings.from_env(require_external_services=True)
        rag = CodebaseRAGSystem(repo_dir=workdir, settings=settings)
        try:
            pin = pins["repositories"][args.repo]
            repo_id = rag.restore_repository_from_cache(_pinned_url(pin), "ret-conc", 1)
            if repo_id is None:
                raise RuntimeError(f"Missing pinned repo {args.repo} in {args.eval_collection}")
            # Verify manifest match
            if rag.repositories[repo_id].cache_generation != manifest["repositories"][args.repo]["cache_generation"]:
                raise RuntimeError("Corpus generation mismatch")

            # Dedicated warmup before any timed stage
            for w_case in cases[: args.warmup_requests]:
                rag.answer_question(repo_id=repo_id, session_key="ret-conc", question=w_case["question"], top_k=8, retrieval_only=True)

            for clients_n in client_counts:
                per_worker = max(1, (args.target_requests + clients_n - 1) // clients_n)
                durations: list[float] = []
                errors = 0
                lock = threading.Lock()
                barrier = threading.Barrier(clients_n + 1)

                def worker(w_idx: int) -> None:
                    nonlocal errors
                    local_durs = []
                    local_errs = 0
                    barrier.wait()
                    for i in range(per_worker):
                        c = cases[(w_idx * per_worker + i) % len(cases)]
                        t0 = time.perf_counter()
                        try:
                            rag.answer_question(repo_id=repo_id, session_key="ret-conc", question=c["question"], top_k=8, retrieval_only=True)
                            local_durs.append((time.perf_counter() - t0) * 1000)
                        except Exception:
                            local_errs += 1
                    with lock:
                        durations.extend(local_durs)
                        errors += local_errs

                stage_start = _utc_now()
                with ThreadPoolExecutor(max_workers=clients_n) as pool:
                    futs = [pool.submit(worker, i) for i in range(clients_n)]
                    barrier.wait()
                    wall_start = time.perf_counter()
                    for f in as_completed(futs):
                        f.result()
                wall_s = time.perf_counter() - wall_start
                summary = summarize_latency(durations, elapsed_seconds=wall_s, errors=errors)
                summary["clients"] = clients_n
                summary["cache_state"] = "cache_disabled"
                summary["cloudwatch_stage"] = collect_cloudwatch_window(args.region, metadata, stage_start, _utc_now())
                stage_summaries.append(summary)
                print(f"[ret-conc] c={clients_n} ok={len(durations)} err={errors} rps={summary['throughput_per_second']:.2f} p50={summary['latency_ms']['p50']}ms p95={summary['latency_ms']['p95']}ms", file=sys.stderr, flush=True)
                if (errors / max(1, len(durations) + errors)) > args.abort_error_rate:
                    break
        finally:
            rag.reset_session_state()
            rag.close()

    ended_at = _utc_now()
    payload = {
        "schema_version": 1,
        "phase": "retrieval_concurrency_baseline",
        "timestamp": ended_at.isoformat(),
        "git_commit_sha": _git_commit_sha(),
        "qdrant_collection": args.eval_collection,
        "repository": args.repo,
        "aws_configuration": metadata,
        "results": stage_summaries,
        "estimated_cost": _estimate_cost(0, 0, (ended_at - started_at).total_seconds()),
    }
    out = _save_artifact("retrieval_concurrency_baseline", payload, args.output)
    print(f"Saved retrieval concurrency artifact: {out}")
    return payload


def cmd_redis_retention(args: argparse.Namespace) -> dict[str, Any]:
    """Verify external Redis cache retention across ECS force-new-deployment task replacement."""
    if not args.allow_paid_bedrock or not args.allow_ecs_task_replacement:
        raise PermissionError("Requires both --allow-paid-bedrock and --allow-ecs-task-replacement.")
    secrets = _load_secrets(args.region)
    metadata_before = collect_aws_deployment_metadata(args.region)
    ecs = boto3.client("ecs", region_name=args.region)
    ssm = boto3.client("ssm", region_name=args.region)
    redis_instance_id = metadata_before["redis_ec2"]["instance_id"]
    session_id = f"retention-bench-{uuid.uuid4().hex[:10]}"
    question = "How does MarkupSafe escape HTML special characters, and where is it implemented?"
    started_at = _utc_now()
    raw_requests: list[dict[str, Any]] = []

    def inspect_redis_keys() -> dict[str, Any]:
        cmd = (
            "docker exec code-compass-redis sh -c '"
            "REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli DBSIZE && "
            "for k in $(REDISCLI_AUTH=\"$REDIS_PASSWORD\" redis-cli --scan --pattern \"cc:v2:1:*\" | head -n 30); do "
            "  echo \"$k ttl=$(REDISCLI_AUTH=\\\"$REDIS_PASSWORD\\\" redis-cli TTL \\\"$k\\\")\"; "
            "done'"
        )
        r = ssm.send_command(InstanceIds=[redis_instance_id], DocumentName="AWS-RunShellScript", Parameters={"commands": [cmd]})
        cid = r["Command"]["CommandId"]
        for _ in range(20):
            time.sleep(1.0)
            inv = ssm.get_command_invocation(CommandId=cid, InstanceId=redis_instance_id)
            if inv["Status"] in {"Success", "Failed", "Cancelled", "TimedOut"}:
                break
        return {"status": inv.get("Status"), "output": inv.get("StandardOutputContent", "")}

    with httpx.Client() as client:
        # 1. Populate cache before replacement
        r1 = _ensure_repo_indexed(client, args.backend_url, secrets, session_id, args.benchmark_repo_url, reindex=False)
        q_before = _stream_sse_query(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_id,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=r1["repo"]["id"],
            question=question,
        )
        raw_requests.append(q_before)
        cache_before_replace = fetch_cache_metrics(client, args.backend_url, secrets)

    redis_before = collect_redis_ssm_snapshot(args.region, redis_instance_id)
    keys_before = inspect_redis_keys()

    # 2. Replace ECS task
    old_tasks = ecs.list_tasks(cluster=DEFAULT_ECS_CLUSTER, serviceName=DEFAULT_ECS_SERVICE)["taskArns"]
    ecs.update_service(cluster=DEFAULT_ECS_CLUSTER, service=DEFAULT_ECS_SERVICE, forceNewDeployment=True)
    waiter = ecs.get_waiter("services_stable")
    waiter.wait(cluster=DEFAULT_ECS_CLUSTER, services=[DEFAULT_ECS_SERVICE], WaiterConfig={"Delay": 10, "MaxAttempts": 36})
    new_tasks = ecs.list_tasks(cluster=DEFAULT_ECS_CLUSTER, serviceName=DEFAULT_ECS_SERVICE)["taskArns"]
    metadata_after = collect_aws_deployment_metadata(args.region)

    redis_after = collect_redis_ssm_snapshot(args.region, redis_instance_id)
    keys_after = inspect_redis_keys()

    with httpx.Client() as client:
        health_after = client.get(f"{args.backend_url.rstrip('/')}/api/health", timeout=15.0)
        # Check that app-local session state was lost on the new ECS container
        old_session_resp = client.get(
            f"{args.backend_url.rstrip('/')}/api/repos/{r1['repo']['id']}",
            headers={"X-Session-Id": session_id, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
            timeout=15.0,
        )
        cache_fresh_task = fetch_cache_metrics(client, args.backend_url, secrets)
        # Repeat equivalent request in new session on the replacement task
        session_after = f"retention-after-{uuid.uuid4().hex[:10]}"
        r2 = _ensure_repo_indexed(client, args.backend_url, secrets, session_after, args.benchmark_repo_url, reindex=False)
        q_after = _stream_sse_query(
            client,
            base_url=args.backend_url,
            via_vercel=False,
            session_id=session_after,
            proxy_secret=secrets["proxy_shared_secret"],
            repo_id=r2["repo"]["id"],
            question=question,
        )
        raw_requests.append(q_after)
        cache_after_repeat = fetch_cache_metrics(client, args.backend_url, secrets)

    ended_at = _utc_now()
    in_tok = sum((r.get("server_metrics", {}).get("input_tokens") or 0) for r in raw_requests)
    out_tok = sum((r.get("server_metrics", {}).get("output_tokens") or 0) for r in raw_requests)
    payload = {
        "schema_version": 1,
        "phase": "redis_retention_ecs_replacement",
        "timestamp": ended_at.isoformat(),
        "git_commit_sha": _git_commit_sha(),
        "ecs_replacement": {
            "old_task_arns": old_tasks,
            "new_task_arns": new_tasks,
            "task_replaced": old_tasks != new_tasks,
            "post_replace_health_status": health_after.status_code,
            "old_session_repo_lookup_status": old_session_resp.status_code,
            "app_local_session_lost": old_session_resp.status_code == 404,
        },
        "redis_continuity": {
            "run_id_before": redis_before.get("info", {}).get("run_id"),
            "run_id_after": redis_after.get("info", {}).get("run_id"),
            "uptime_seconds_before": redis_before.get("info", {}).get("uptime_in_seconds"),
            "uptime_seconds_after": redis_after.get("info", {}).get("uptime_in_seconds"),
            "keys_before": keys_before,
            "keys_after": keys_after,
        },
        "cache_metrics_before_replace": cache_before_replace,
        "cache_metrics_fresh_task": cache_fresh_task,
        "cache_metrics_after_repeat": cache_after_repeat,
        "cache_delta_after_repeat": _cache_delta(cache_fresh_task, cache_after_repeat),
        "query_before_replace": q_before,
        "query_after_replace": q_after,
        "estimated_cost": _estimate_cost(in_tok, out_tok, (ended_at - started_at).total_seconds()),
    }
    out = _save_artifact("redis_retention_ecs_replacement", payload, args.output)
    print(f"Saved Redis retention artifact: {out}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("phase-a", "phase-b", "phase-e", "phase-c-d", "gpu-baseline", "retrieval-concurrency", "redis-retention"):
        p = sub.add_parser(name)
        p.add_argument("--region", default=DEFAULT_AWS_REGION)
        p.add_argument("--backend-url", default=DEFAULT_BACKEND_URL)
        p.add_argument("--frontend-url", default=DEFAULT_FRONTEND_URL)
        p.add_argument("--output", type=Path)
        if name == "phase-b":
            p.add_argument("--allow-paid-bedrock", action="store_true")
            p.add_argument("--allow-mutating-index", action="store_true")
            p.add_argument("--benchmark-repo-url", default="https://github.com/pallets/markupsafe")
            p.add_argument("--isolated-repo-url", default="https://github.com/pallets/itsdangerous")
            p.add_argument("--isolated-branch-url", default="https://github.com/pallets/itsdangerous/tree/2.2.0")
        if name == "phase-e":
            p.add_argument("--eval-collection", default=DEFAULT_EVAL_COLLECTION)
            p.add_argument("--corpus-manifest", type=Path, default=DEFAULT_PINNED_MANIFEST)
        if name == "phase-c-d":
            p.add_argument("--allow-paid-bedrock", action="store_true")
            p.add_argument("--skip-warmup-sse", action="store_true")
            p.add_argument("--benchmark-repo-url", default="https://github.com/pallets/markupsafe")
            p.add_argument("--clients", default="1,2,4,8")
            p.add_argument("--requests-per-client", type=int, default=3)
            p.add_argument("--max-paid-requests", type=int, default=50)
            p.add_argument("--abort-error-rate", type=float, default=0.25)
        if name == "gpu-baseline":
            p.add_argument("--workload", choices=("embedding", "reranking", "both"), default="both")
            p.add_argument("--workload-file", type=Path, default=SERVER_ROOT / "evals/fixtures/gpu_scaling_workload.json")
            p.add_argument("--clients", default="1,2,4,8")
            p.add_argument("--warmups-per-worker", type=int, default=5)
            p.add_argument("--target-requests", type=int, default=100)
            p.add_argument("--abort-error-rate", type=float, default=0.25)
        if name == "retrieval-concurrency":
            p.add_argument("--eval-collection", default=DEFAULT_EVAL_COLLECTION)
            p.add_argument("--corpus-manifest", type=Path, default=DEFAULT_PINNED_MANIFEST)
            p.add_argument("--repo", default="fastapi")
            p.add_argument("--clients", default="1,2,4,8")
            p.add_argument("--warmup-requests", type=int, default=5)
            p.add_argument("--target-requests", type=int, default=100)
            p.add_argument("--abort-error-rate", type=float, default=0.25)
        if name == "redis-retention":
            p.add_argument("--allow-paid-bedrock", action="store_true")
            p.add_argument("--allow-ecs-task-replacement", action="store_true")
            p.add_argument("--benchmark-repo-url", default="https://github.com/pallets/markupsafe")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "phase-a":
        cmd_phase_a(args)
    elif args.command == "phase-b":
        cmd_phase_b(args)
    elif args.command == "phase-e":
        cmd_phase_e(args)
    elif args.command == "phase-c-d":
        cmd_phase_c_d(args)
    elif args.command == "gpu-baseline":
        cmd_gpu_baseline(args)
    elif args.command == "retrieval-concurrency":
        cmd_retrieval_concurrency(args)
    elif args.command == "redis-retention":
        cmd_redis_retention(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
