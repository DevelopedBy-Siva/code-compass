"""Verify cold and warm S3 artifact behavior on the final single replacement task."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

from run_aws_baseline_benchmark import (
    DEFAULT_BACKEND_URL,
    _ensure_repo_indexed,
    _load_secrets,
    _stream_sse_query,
    fetch_cache_metrics,
)


def main() -> None:
    backend = DEFAULT_BACKEND_URL
    secrets = _load_secrets("us-east-2")
    session = f"p6c-final-cold-s3-{uuid.uuid4().hex[:10]}"
    with httpx.Client(timeout=30.0) as client:
        before = fetch_cache_metrics(client, backend, secrets)
        reopened = _ensure_repo_indexed(
            client, backend, secrets, session, "https://github.com/pallets/markupsafe", reindex=False
        )
    repo_id = int(reopened["repo"]["id"])
    question = "Where are MarkupSafe's HTML escaping tests and what behavior do they cover? "
    question += f"[phase6c-nonce-{uuid.uuid4().hex[:8]}]"
    with httpx.Client(timeout=90.0) as client:
        cold = _stream_sse_query(
            client, base_url=backend, via_vercel=False, session_id=session,
            proxy_secret=secrets["proxy_shared_secret"], repo_id=repo_id,
            question=question,
            request_id=f"p6c-cold-s3-{uuid.uuid4().hex[:8]}",
        )
        after_cold = fetch_cache_metrics(client, backend, secrets)
        reset = client.post(
            f"{backend.rstrip('/')}/api/session/reset?repo_id={repo_id}",
            headers={"X-Session-Id": session, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
            timeout=20.0,
        )
        reset.raise_for_status()
        warm = _stream_sse_query(
            client, base_url=backend, via_vercel=False, session_id=session,
            proxy_secret=secrets["proxy_shared_secret"], repo_id=repo_id,
            question=question,
            request_id=f"p6c-warm-s3-{uuid.uuid4().hex[:8]}",
        )
        after_warm = fetch_cache_metrics(client, backend, secrets)

    def snap(x: dict) -> dict:
        return {"request_id": x.get("request_id"), "s3_artifacts": x.get("s3_artifacts"),
                "local_indexes": x.get("local_indexes"),
                "retrieval": x.get("namespaces", {}).get("retrieval")}
    out = {
        "phase": "phase6c_single_replacement_task_s3_hydration",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "expected_single_task_id": "420a0722ed2b4e4aaee953fd5eed8180",
        "repo_id": repo_id,
        "repo_cache_hit": reopened.get("repo", {}).get("cache_hit"),
        "cold_query": {"request_id": cold.get("response_request_id"), "ok": cold["ok"],
                       "retrieval_ms": cold.get("server_metrics", {}).get("retrieval_ms")},
        "warm_query": {"request_id": warm.get("response_request_id"), "ok": warm["ok"],
                       "retrieval_ms": warm.get("server_metrics", {}).get("retrieval_ms")},
        "metrics_before": snap(before), "metrics_after_cold": snap(after_cold),
        "metrics_after_warm": snap(after_warm),
    }
    path = Path(__file__).resolve().parent / "results/phase6c_replacement_s3_hydration.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
