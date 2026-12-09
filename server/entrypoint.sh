#!/bin/sh
set -eu

# SageMaker starts custom inference images with a positional "serve" argument.
if [ "${1:-}" = "serve" ]; then
  shift
fi

exec uvicorn "${APP_MODULE:-server_app:app}" \
  --host 0.0.0.0 \
  --port "${PORT:-8080}" \
  --workers 1 \
  --timeout-graceful-shutdown "${GRACEFUL_SHUTDOWN_SECONDS:-30}" \
  --log-level warning \
  --no-access-log \
  "$@"
