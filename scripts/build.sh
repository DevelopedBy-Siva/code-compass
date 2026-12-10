#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
service="${SERVICE:-cpu}"
image_tag="${IMAGE_TAG:-$(git -C "$repo_root" rev-parse --short=12 HEAD 2>/dev/null || printf 'local')}"
docker_platform="${DOCKER_PLATFORM:-linux/amd64}"

case "$service" in
  legacy)
    dockerfile="Dockerfile"
    image_default="code-compass-backend"
    app_module="server_app:app"
    requirements_file="requirements.txt"
    ;;
  inference)
    dockerfile="Dockerfile"
    image_default="code-compass-inference"
    app_module="inference_app:app"
    requirements_file="requirements-inference.txt"
    ;;
  cpu)
    dockerfile="Dockerfile.cpu"
    image_default="code-compass-cpu"
    app_module="server_app:app"
    requirements_file="requirements-cpu.txt"
    ;;
  *)
    printf 'SERVICE must be one of: legacy, inference, cpu\n' >&2
    exit 1
    ;;
esac

image_name="${IMAGE_NAME:-$image_default}"
build_args=(
  --platform "$docker_platform"
  --build-arg "APP_MODULE=$app_module"
)

if [[ "$service" != "cpu" ]]; then
  build_args+=(
    --build-arg "REQUIREMENTS_FILE=$requirements_file"
    --build-arg "PRELOAD_MODELS=${PRELOAD_MODELS:-1}"
    --build-arg "EMBEDDING_MODEL_ID=${EMBEDDING_MODEL_ID:-Qwen/Qwen3-Embedding-0.6B}"
    --build-arg "RERANKER_MODEL_ID=${RERANKER_MODEL_ID:-Qwen/Qwen3-Reranker-0.6B}"
    --build-arg "EMBEDDING_MODEL_REVISION=${EMBEDDING_MODEL_REVISION:-97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3}"
    --build-arg "RERANKER_MODEL_REVISION=${RERANKER_MODEL_REVISION:-e61197ed45024b0ed8a2d74b80b4d909f1255473}"
  )
fi

if docker buildx version >/dev/null 2>&1; then
  docker buildx build \
    --provenance=false \
    --sbom=false \
    --output "type=docker,oci-mediatypes=false" \
    "${build_args[@]}" \
    --file "$repo_root/server/$dockerfile" \
    --tag "$image_name:$image_tag" \
    "$repo_root/server"
else
  DOCKER_BUILDKIT=1 docker build \
    "${build_args[@]}" \
    --file "$repo_root/server/$dockerfile" \
    --tag "$image_name:$image_tag" \
    "$repo_root/server"
fi

printf 'Built %s:%s (%s) for %s\n' \
  "$image_name" "$image_tag" "$service" "$docker_platform"
