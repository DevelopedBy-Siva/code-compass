#!/usr/bin/env bash
# Deterministic 4-commit fixture generator for Phase B incremental indexing validation.
# Usage:
#   1. Create an empty disposable GitHub repo under your account (e.g. code-compass-inc-bench).
#   2. Export BENCH_REMOTE_URL="https://github.com/<owner>/code-compass-inc-bench.git"
#   3. Run: bash server/evals/fixtures/create_incremental_fixture.sh init
#      Then index $BENCH_REMOTE_URL via Code Compass (initial full index).
#   4. Run: bash server/evals/fixtures/create_incremental_fixture.sh update
#      Then index $BENCH_REMOTE_URL again with reindex=false (incremental update:
#      1 modified file, 1 added file, 1 deleted file, unchanged files reused).
set -euo pipefail

STEP="${1:-}"
WORKDIR="${BENCH_WORKDIR:-/tmp/code-compass-inc-bench}"
REMOTE_URL="${BENCH_REMOTE_URL:-}"

if [ -z "$STEP" ] || [ -z "$REMOTE_URL" ]; then
  echo "Usage: BENCH_REMOTE_URL=<url> $0 <init|update>" >&2
  exit 1
fi

if [ "$STEP" = "init" ]; then
  rm -rf "$WORKDIR"
  mkdir -p "$WORKDIR/app"
  cd "$WORKDIR"
  git init -b main
  cat <<'PY' > app/auth.py
def verify_api_token(provided: str, expected: str) -> bool:
    """Validate an incoming bearer token using exact length and character match."""
    return bool(provided) and provided == expected
PY
  cat <<'PY' > app/storage.py
def load_record(store: dict[str, str], key: str) -> str | None:
    """Fetch a persisted record by key from the in-memory store."""
    return store.get(key)
PY
  cat <<'PY' > app/legacy_helper.py
def legacy_checksum(payload: str) -> int:
    """Deprecated byte-sum helper slated for removal."""
    return sum(payload.encode("utf-8"))
PY
  cat <<'MD' > README.md
# Incremental Benchmark Fixture

Minimal deterministic repository for validating full indexing, incremental
embedding reuse, file addition, modification, and deletion.
MD
  git add .
  git commit -m "init: initial deterministic fixture (4 files)"
  git remote add origin "$REMOTE_URL"
  git push -u origin main --force
  echo "Pushed initial commit: $(git rev-parse HEAD)"
elif [ "$STEP" = "update" ]; then
  cd "$WORKDIR"
  # Modify 1 existing file
  cat <<'PY' > app/auth.py
import hmac


def verify_api_token(provided: str, expected: str) -> bool:
    """Validate an incoming bearer token using constant-time hmac.compare_digest."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
PY
  # Add 1 new file
  cat <<'PY' > app/rate_limit.py
class SlidingLimiter:
    """Simple per-client sliding window request cap."""

    def __init__(self, max_requests: int = 60) -> None:
        self.max_requests = max_requests
PY
  # Delete 1 existing file (app/storage.py and README.md remain unchanged for reuse)
  git rm app/legacy_helper.py
  git add app/auth.py app/rate_limit.py
  git commit -m "update: modify auth.py, add rate_limit.py, delete legacy_helper.py"
  git push origin main
  echo "Pushed update commit: $(git rev-parse HEAD)"
else
  echo "Unknown step: $STEP (expected init or update)" >&2
  exit 1
fi
