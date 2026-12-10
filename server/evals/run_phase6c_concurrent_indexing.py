"""Small live same-repository indexing coordination check for Phase 6C."""

from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx

from run_aws_baseline_benchmark import DEFAULT_BACKEND_URL, _load_secrets


def main() -> None:
    secrets = _load_secrets("us-east-2")
    backend = DEFAULT_BACKEND_URL.rstrip("/")
    repo_url = "https://github.com/pallets/markupsafe/tree/2.1.4"
    barrier = threading.Barrier(2)

    def submit(worker: int) -> dict:
        session = f"p6c-index-{worker}-{uuid.uuid4().hex[:10]}"
        barrier.wait()
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                f"{backend}/api/repos/index",
                headers={"X-Session-Id": session, "X-Proxy-Secret": secrets["proxy_shared_secret"]},
                json={"github_url": repo_url, "reindex": False},
            )
            body = response.json()
            response.raise_for_status()
        return {"worker": worker, "session_id": session, "request_id": response.headers.get("x-request-id"),
                "status_code": response.status_code, "repo_id": body.get("repo", {}).get("id"),
                "repo_status": body.get("repo", {}).get("status"), "job": body.get("job")}

    with ThreadPoolExecutor(max_workers=2) as pool:
        submissions = list(pool.map(submit, (0, 1)))
    job_ids = sorted({s.get("job", {}).get("job_id") for s in submissions if s.get("job", {}).get("job_id")})
    job_observations = []
    if job_ids:
        deadline = time.monotonic() + 240
        terminal = {"indexed", "completed", "failed", "error", "interrupted"}
        while time.monotonic() < deadline:
            all_terminal = True
            for submission in submissions:
                jid = submission.get("job", {}).get("job_id")
                if not jid:
                    continue
                with httpx.Client(timeout=20.0) as client:
                    response = client.get(
                        f"{backend}/api/jobs/{jid}",
                        headers={"X-Session-Id": submission["session_id"],
                                 "X-Proxy-Secret": secrets["proxy_shared_secret"]},
                    )
                    body = response.json()
                    response.raise_for_status()
                job = body.get("job", body)
                state = job.get("status")
                job_observations.append({"worker": submission["worker"], "job_id": jid,
                                         "request_id": response.headers.get("x-request-id"),
                                         "status": state, "phase": job.get("phase"),
                                         "completed_chunks": job.get("completed_chunks"),
                                         "expected_chunks": job.get("expected_chunks")})
                all_terminal = all_terminal and state in terminal
            if all_terminal:
                break
            time.sleep(2.0)

    payload = {
        "phase": "phase6c_concurrent_same_repository_indexing",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "repo_url": repo_url,
        "submissions": submissions,
        "unique_job_ids": job_ids,
        "job_observations": job_observations,
        "same_job_returned": len(job_ids) <= 1,
        "terminal_statuses": [j["status"] for j in job_observations[-2:]],
    }
    output = Path(__file__).resolve().parent / "results/phase6c_concurrent_indexing.json"
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
