"""Subprocess Uvicorn runner for distributed multi-replica integration tests.

Runs the unmodified FastAPI `server_app:app` over TCP while stubbing only outbound AWS
Bedrock LLM calls via a deterministic fake `bedrock-runtime` client.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import boto3
import uvicorn


SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))


class _DeterministicBedrockClient:
    def __init__(self, replica_id: str):
        self.replica_id = replica_id

    def _extract_user_prompt(self, messages: Any) -> str:
        if not messages:
            return ""
        parts = []
        for msg in messages:
            for item in msg.get("content") or []:
                if isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
        return "\n".join(parts)

    def _build_grounded_answer(self, messages: Any) -> str:
        prompt = self._extract_user_prompt(messages)
        # Echo first mentioned file path + whether prior conversation context is present.
        first_file = "README.md"
        for line in prompt.splitlines():
            stripped = line.strip()
            if stripped.startswith("FILE:") or ".py" in stripped or ".ts" in stripped:
                for token in stripped.replace("`", " ").split():
                    if token.endswith((".py", ".ts", ".js", ".md")):
                        first_file = token.strip(":,;()[]")
                        break
                if first_file != "README.md":
                    break
        has_history = "CONVERSATION HISTORY" in prompt or "Previous" in prompt or "User:" in prompt
        return (
            f"Replica {self.replica_id} grounded response referencing `{first_file}`. "
            f"(history_present={has_history})."
        )

    def converse(self, **kwargs: Any) -> dict:
        messages = kwargs.get("messages") or []
        prompt = self._extract_user_prompt(messages)
        # If query rewriter asks to output a standalone query, preserve the question verbatim.
        answer = prompt.splitlines()[-1].strip() if "rewrite" in prompt.lower() else self._build_grounded_answer(messages)
        return {
            "output": {"message": {"content": [{"text": answer}]}},
            "usage": {"inputTokens": 25, "outputTokens": 12, "totalTokens": 37},
        }

    def converse_stream(self, **kwargs: Any) -> dict:
        messages = kwargs.get("messages") or []
        prompt = self._extract_user_prompt(messages)
        slow = "[SLOW_STREAM]" in prompt
        text = self._build_grounded_answer(messages)
        mid = max(1, len(text) // 2)
        chunks = [text[:mid], text[mid:]]

        def _events():
            for chunk in chunks:
                if slow:
                    time.sleep(0.35)
                yield {"contentBlockDelta": {"delta": {"text": chunk}}}
            if slow:
                for _ in range(10):
                    time.sleep(0.25)
                    yield {"contentBlockDelta": {"delta": {"text": "."}}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": 40, "outputTokens": 18, "totalTokens": 58}}}

        return {"stream": _events()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--replica-id", default=os.getenv("REPLICA_ID", "replica"))
    args = parser.parse_args()

    real_boto_client = boto3.client

    def _patched_boto_client(service_name: str, *pargs: Any, **kwargs: Any) -> Any:
        if service_name == "bedrock-runtime":
            return _DeterministicBedrockClient(args.replica_id)
        return real_boto_client(service_name, *pargs, **kwargs)

    boto3.client = _patched_boto_client  # type: ignore[assignment]

    import server_app  # noqa: E402

    uvicorn.run(
        server_app.app,
        host=args.host,
        port=args.port,
        workers=1,
        log_level="warning",
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    main()
