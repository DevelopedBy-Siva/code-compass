#!/usr/bin/env bash
set -euo pipefail

: "${AWS_REGION:?Set AWS_REGION}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
service="${SERVICE:-cpu}"
image_tag="${IMAGE_TAG:-$(git -C "$repo_root" rev-parse --short=12 HEAD 2>/dev/null || printf 'local')}"
account_id="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
registry="$account_id.dkr.ecr.$AWS_REGION.amazonaws.com"

case "$service" in
  legacy)
    ecr_repository="${ECR_REPOSITORY:?Set ECR_REPOSITORY}"
    image_default="code-compass-backend"
    ;;
  inference)
    ecr_repository="${ECR_INFERENCE_REPOSITORY:?Set ECR_INFERENCE_REPOSITORY}"
    image_default="code-compass-inference"
    ;;
  cpu)
    ecr_repository="${ECR_CPU_REPOSITORY:?Set ECR_CPU_REPOSITORY}"
    image_default="code-compass-cpu"
    ;;
  *)
    printf 'SERVICE must be one of: legacy, inference, cpu\n' >&2
    exit 1
    ;;
esac

image_name="${IMAGE_NAME:-$image_default}"
remote_image="$registry/$ecr_repository:$image_tag"

if ! aws ecr describe-repositories \
  --region "$AWS_REGION" \
  --repository-names "$ecr_repository" >/dev/null 2>&1; then
  aws ecr create-repository \
    --region "$AWS_REGION" \
    --repository-name "$ecr_repository" \
    --image-scanning-configuration scanOnPush=true >/dev/null
fi

aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$registry"
docker tag "$image_name:$image_tag" "$remote_image"
docker push "$remote_image"

read -r image_digest manifest_media_type < <(aws ecr describe-images \
  --region "$AWS_REGION" \
  --repository-name "$ecr_repository" \
  --image-ids "imageTag=$image_tag" \
  --query 'imageDetails[0].[imageDigest,imageManifestMediaType]' \
  --output text)

if [[ "$service" == "inference" && "$manifest_media_type" != "application/vnd.docker.distribution.manifest.v2+json" ]]; then
  printf 'ERROR: SageMaker requires an individual Docker V2 Schema 2 manifest (application/vnd.docker.distribution.manifest.v2+json), got: %s\n' "$manifest_media_type" >&2
  exit 1
fi

immutable_uri="$registry/$ecr_repository@$image_digest"
printf 'Pushed %s (immutable: %s, media_type: %s)\n' "$remote_image" "$immutable_uri" "$manifest_media_type"

if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
  printf 'image_tag_uri=%s\n' "$remote_image" >> "$GITHUB_OUTPUT"
  printf 'image_digest=%s\n' "$image_digest" >> "$GITHUB_OUTPUT"
  printf 'image_uri=%s\n' "$immutable_uri" >> "$GITHUB_OUTPUT"
  printf 'manifest_media_type=%s\n' "$manifest_media_type" >> "$GITHUB_OUTPUT"
fi
