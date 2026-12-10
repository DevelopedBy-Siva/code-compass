"""Bounded live cross-replica conversation checks for Phase 6C."""

from __future__ import annotations

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx

from run_aws_baseline_benchmark import (
    DEFAULT_BACKEND_URL,
    _ensure_repo_indexed,
    _load_secrets,
    _stream_sse_query,
)


def _query(backend: str, secret: str, session: str, repo_id: int, question: str, request_id: str) -> dict:
    with httpx.Client(timeout=60.0) as client:
        result = _stream_sse_query(
            client,
            base_url=backend,
            via_vercel=False,
            session_id=session,
            proxy_secret=secret,
            repo_id=repo_id,
            question=question,
            request_id=request_id,
        )
    return {"request_id": result.get("response_request_id"), "idempotency_key": request_id,
            "ok": result["ok"], "status_code": result.get("status_code"),
            "history_id": request_id, "metrics": result.get("server_metrics"),
            "citations_count": result.get("citations_count")}


def main() -> None:
    backend = DEFAULT_BACKEND_URL
    secrets = _load_secrets("us-east-2")
    session = f"p6c-cross-replica-{uuid.uuid4().hex[:10]}"
    with httpx.Client(timeout=30.0) as client:
        reopened = _ensure_repo_indexed(
            client, backend, secrets, session, "https://github.com/pallets/markupsafe", reindex=False
        )
    repo_id = int(reopened["repo"]["id"])
    turns = []
    questions = [
        "Where is MarkupSafe's escape function implemented?",
        "How does that implementation choose the native speedup or Python fallback?",
        "How does it handle objects that define __html__?",
        "How does the Markup method relate to the module-level escape function?",
    ]
    for index, question in enumerate(questions, 1):
        turns.append(_query(backend, secrets["proxy_shared_secret"], session, repo_id,
                            question, f"p6c-cross-turn-{index}-{uuid.uuid4().hex[:8]}"))
        with httpx.Client(timeout=20.0) as client:
            r = client.get(f"{backend}/api/session/history?repo_id={repo_id}",
                           headers={"X-Session-Id": session,
                                    "X-Proxy-Secret": secrets["proxy_shared_secret"]})
            r.raise_for_status()
            turns[-1]["history_request_id"] = r.headers.get("x-request-id")
            turns[-1]["history_messages"] = len(r.json().get("history", []))

    # Repeat a committed idempotency key over a fresh HTTP connection.
    duplicate = _query(backend, secrets["proxy_shared_secret"], session, repo_id,
                       questions[0], turns[0]["idempotency_key"])
    with httpx.Client(timeout=20.0) as client:
        r = client.get(f"{backend}/api/session/history?repo_id={repo_id}",
                       headers={"X-Session-Id": session,
                                "X-Proxy-Secret": secrets["proxy_shared_secret"]})
        r.raise_for_status()
        duplicate["history_request_id"] = r.headers.get("x-request-id")
        duplicate["history_messages_after"] = len(r.json().get("history", []))

    # Two concurrent calls to the same session use independent connections.
    barrier = threading.Barrier(2)
    def concurrent_query(i: int) -> dict:
        barrier.wait()
        return _query(backend, secrets["proxy_shared_secret"], session, repo_id,
                      f"In MarkupSafe, explain the role of {('escape' if i == 0 else 'Markup')} in one sentence.",
                      f"p6c-concurrent-{i}-{uuid.uuid4().hex[:8]}")
    with ThreadPoolExecutor(max_workers=2) as pool:
        concurrent = list(pool.map(concurrent_query, range(2)))
    with httpx.Client(timeout=20.0) as client:
        r = client.get(f"{backend}/api/session/history?repo_id={repo_id}",
                       headers={"X-Session-Id": session,
                                "X-Proxy-Secret": secrets["proxy_shared_secret"]})
        r.raise_for_status()
        concurrent_history = len(r.json().get("history", []))
        concurrent_history_request_id = r.headers.get("x-request-id")

    # Reset through a new connection and verify the repository snapshot remains resolvable.
    with httpx.Client(timeout=20.0) as client:
        reset = client.post(f"{backend}/api/session/reset?repo_id={repo_id}",
                            headers={"X-Session-Id": session,
                                     "X-Proxy-Secret": secrets["proxy_shared_secret"]})
        reset.raise_for_status()
        reset_request_id = reset.headers.get("x-request-id")
        status = client.get(f"{backend}/api/repos/{repo_id}",
                            headers={"X-Session-Id": session,
                                     "X-Proxy-Secret": secrets["proxy_shared_secret"]})
        status.raise_for_status()
        repository_status_request_id = status.headers.get("x-request-id")
        repository_status = status.json().get("repo", status.json()).get("status")
        history = client.get(f"{backend}/api/session/history?repo_id={repo_id}",
                             headers={"X-Session-Id": session,
                                      "X-Proxy-Secret": secrets["proxy_shared_secret"]})
        history.raise_for_status()
        reset_history_request_id = history.headers.get("x-request-id")
        reset_history_messages = len(history.json().get("history", []))

    payload = {
        "phase": "phase6c_cross_replica_validation",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "repo": "pallets/markupsafe",
        "repo_id": repo_id,
        "reopen_cache_hit": reopened.get("repo", {}).get("cache_hit"),
        "turns": turns,
        "duplicate_request": duplicate,
        "concurrent_requests": concurrent,
        "concurrent_history_messages": concurrent_history,
        "concurrent_history_request_id": concurrent_history_request_id,
        "new_chat_reset_request_id": reset_request_id,
        "repository_status_request_id": repository_status_request_id,
        "repository_status_after_reset": repository_status,
        "reset_history_request_id": reset_history_request_id,
        "reset_history_messages": reset_history_messages,
    }
    out = Path(__file__).resolve().parent / "results/phase6c_cross_replica_validation.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
