#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image_name="${IMAGE_NAME:-code-compass-cpu}"
image_tag="${IMAGE_TAG:-$(git -C "$repo_root" rev-parse --short=12 HEAD 2>/dev/null || printf 'local')}"
container_name="${CPU_SMOKE_CONTAINER_NAME:-code-compass-cpu-smoke}"
mock_container_name="${CPU_SMOKE_MOCK_NAME:-code-compass-cpu-smoke-mocks}"
port="${PORT:-18000}"
proxy_secret="${PROXY_SHARED_SECRET:-ci-smoke-proxy-secret}"
network_name="${CPU_SMOKE_NETWORK:-}"

cleanup() {
  docker rm -f "$container_name" >/dev/null 2>&1 || true
  docker rm -f "$mock_container_name" >/dev/null 2>&1 || true
  if [[ -n "$network_name" ]]; then
    docker network rm "$network_name" >/dev/null 2>&1 || true
  fi
}

print_logs() {
  printf '\n--- %s logs ---\n' "$container_name" >&2
  docker logs "$container_name" >&2 || true
  printf -- '--- end logs ---\n' >&2
}

trap cleanup EXIT

if [[ "${SKIP_IMAGE_BUILD:-0}" != "1" ]]; then
  SERVICE=cpu IMAGE_NAME="$image_name" IMAGE_TAG="$image_tag" "$repo_root/scripts/build.sh"
fi

# 1. Verify container hygiene: non-root user, no torch/transformers, no evals/env files.
docker run --rm --entrypoint /bin/sh "$image_name:$image_tag" -c '
  set -eu
  test "$(id -u)" = "10001"
  test ! -e /app/.env
  test ! -d /app/evals
  test ! -d /app/tests
  test ! -e /app/inference_app.py
  test ! -e /app/preload_models.py
  python -c "
import importlib.util
assert importlib.util.find_spec(\"torch\") is None, \"torch must not be installed in CPU image\"
assert importlib.util.find_spec(\"transformers\") is None, \"transformers must not be installed in CPU image\"
import server_app
print(\"CPU image hygiene checks passed\")
"
'

network_name="cc-smoke-$$"
docker network create "$network_name" >/dev/null

# 2. Start a lightweight HTTP mock for Qdrant + Inference inside the isolated network.
docker run -d --name "$mock_container_name" --network "$network_name" \
  python:3.11-slim python -c '
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.path.endswith("/exists"):
            body = json.dumps({"result": {"exists": True}, "status": "ok"}).encode()
        elif self.path.startswith("/collections/"):
            body = json.dumps({
                "result": {
                    "status": "green",
                    "optimizer_status": "ok",
                    "segments_count": 1,
                    "points_count": 0,
                    "config": {
                        "params": {
                            "vectors": {"size": 4, "distance": "Cosine"},
                            "shard_number": 1,
                            "replication_factor": 1,
                            "write_consistency_factor": 1,
                            "on_disk_payload": True,
                        },
                        "hnsw_config": {"m": 16, "ef_construct": 100, "full_scan_threshold": 10000},
                        "optimizer_config": {
                            "deleted_threshold": 0.2,
                            "vacuum_min_vector_number": 1000,
                            "default_segment_number": 0,
                            "indexing_threshold": 20000,
                            "flush_interval_sec": 5,
                        },
                        "wal_config": {"wal_capacity_mb": 32, "wal_segments_ahead": 0},
                    },
                    "payload_schema": {
                        "repository_key": {"data_type": "keyword", "points": 0},
                        "cache_generation": {"data_type": "keyword", "points": 0},
                        "cache_ready": {"data_type": "bool", "points": 0},
                    },
                },
                "status": "ok",
            }).encode()
        elif self.path == "/collections":
            body = json.dumps({"result": {"collections": []}, "status": "ok"}).encode()
        else:
            body = json.dumps({"status": "ok"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_PUT(self):
        if "/index" in self.path or "/points" in self.path:
            body = json.dumps({"result": {"operation_id": 1, "status": "completed"}, "status": "ok"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.do_GET()
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        if self.path == "/invocations":
            req = json.loads(raw)
            action = req.get("action")
            if action == "metadata":
                resp = {"embedding_dim": 4}
            elif action == "embed_text":
                resp = {"embedding": [0.1, 0.2, 0.3, 0.4]}
            elif action == "embed_batch":
                resp = {"embeddings": [[0.1, 0.2, 0.3, 0.4]] * len(req["payload"]["texts"])}
            else:
                resp = {"scores": [0.5] * len(req["payload"]["documents"])}
            body = json.dumps(resp).encode()
        else:
            body = json.dumps({"result": {"points": []}, "status": "ok"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

HTTPServer(("0.0.0.0", 9000), Handler).serve_forever()
' >/dev/null

# Optional Redis connectivity check if REDIS_URL is provided (e.g. CI service container).
redis_env_args=()
if [[ -n "${REDIS_URL:-}" ]]; then
  redis_env_args+=(-e "REDIS_URL=$REDIS_URL")
fi

# 3. Start CPU container on PORT=8000 (matching ECS Fargate port) with production auth checks.
docker run -d \
  --name "$container_name" \
  --network "$network_name" \
  --publish "127.0.0.1:${port}:8000" \
  -e PORT=8000 \
  -e APP_ENV=production \
  -e AWS_REGION=us-east-1 \
  -e INFERENCE_MODE=http \
  -e "INFERENCE_SERVICE_URL=http://${mock_container_name}:9000" \
  -e "QDRANT_URL=http://${mock_container_name}:9000" \
  -e CORS_ORIGINS=https://demo.example \
  -e "PROXY_SHARED_SECRET=${proxy_secret}" \
  ${redis_env_args[@]+"${redis_env_args[@]}"} \
  "$image_name:$image_tag" >/dev/null

for _ in $(seq 1 30); do
  if curl --fail --silent "http://127.0.0.1:${port}/api/health" >/dev/null; then
    break
  fi
  if ! docker inspect -f '{{.State.Running}}' "$container_name" 2>/dev/null | grep -q true; then
    print_logs
    exit 1
  fi
  sleep 1
done

curl --fail --silent --show-error "http://127.0.0.1:${port}/api/health" >/dev/null

# 4. Verify unauthorized request to protected endpoint is rejected (403).
unauth_status="$(curl --silent --output /dev/null --write-out '%{http_code}' \
  --header 'X-Session-Id: smoke-session-1234' \
  "http://127.0.0.1:${port}/api/repos")"
if [[ "$unauth_status" != "403" ]]; then
  printf 'Expected 403 for unauthenticated /api/repos, got %s\n' "$unauth_status" >&2
  print_logs
  exit 1
fi

# 5. Verify authorized request with X-Proxy-Secret succeeds (200).
auth_status="$(curl --silent --output /dev/null --write-out '%{http_code}' \
  --header 'X-Session-Id: smoke-session-1234' \
  --header "X-Proxy-Secret: ${proxy_secret}" \
  "http://127.0.0.1:${port}/api/repos")"
if [[ "$auth_status" != "200" ]]; then
  printf 'Expected 200 for authenticated /api/repos, got %s\n' "$auth_status" >&2
  print_logs
  exit 1
fi

# 6. Verify graceful shutdown on SIGTERM exits cleanly (code 0).
docker stop --time 15 "$container_name" >/dev/null
exit_code="$(docker inspect -f '{{.State.ExitCode}}' "$container_name")"
if [[ "$exit_code" != "0" ]]; then
  printf 'Expected graceful SIGTERM exit code 0, got %s\n' "$exit_code" >&2
  print_logs
  exit 1
fi

printf 'CPU container smoke test passed for %s:%s\n' "$image_name" "$image_tag"
