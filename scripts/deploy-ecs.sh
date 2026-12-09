#!/usr/bin/env bash
set -euo pipefail

: "${AWS_REGION:?Set AWS_REGION}"
: "${ECS_CLUSTER:?Set ECS_CLUSTER}"
: "${ECS_SERVICE:?Set ECS_SERVICE}"
command -v jq >/dev/null || { printf 'jq is required\n' >&2; exit 1; }

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image_tag="${IMAGE_TAG:-$(git -C "$repo_root" rev-parse --short=12 HEAD 2>/dev/null || printf 'local')}"
account_id="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
ecr_repository="${ECR_CPU_REPOSITORY:-code-compass-cpu}"
image_uri="${IMAGE_URI:-$account_id.dkr.ecr.$AWS_REGION.amazonaws.com/$ecr_repository:$image_tag}"
container_name="${ECS_CONTAINER_NAME:-code-compass-api}"

current_task_def_arn="$(aws ecs describe-services \
  --region "$AWS_REGION" \
  --cluster "$ECS_CLUSTER" \
  --services "$ECS_SERVICE" \
  --query 'services[0].taskDefinition' \
  --output text)"

if [[ -z "$current_task_def_arn" || "$current_task_def_arn" == "None" ]]; then
  printf 'Could not find task definition for ECS service %s in cluster %s\n' \
    "$ECS_SERVICE" "$ECS_CLUSTER" >&2
  exit 1
fi

tmp_task_def="$(mktemp)"
trap 'rm -f "$tmp_task_def"' EXIT

aws ecs describe-task-definition \
  --region "$AWS_REGION" \
  --task-definition "$current_task_def_arn" \
  --query 'taskDefinition' \
  --output json \
  | jq --arg name "$container_name" --arg image "$image_uri" '
      del(
        .taskDefinitionArn,
        .revision,
        .status,
        .requiresAttributes,
        .placementConstraints,
        .compatibilities,
        .registeredAt,
        .registeredBy
      )
      | .containerDefinitions |= map(
          if .name == $name then .image = $image else . end
        )
    ' > "$tmp_task_def"

jq -e --arg name "$container_name" '
  ([.containerDefinitions[] | select(.name == $name)] | length) == 1
  and ([.containerDefinitions[] | select(.name == "redis")] | length) == 1
' "$tmp_task_def" >/dev/null || {
  printf 'Task definition must contain both %s and redis sidecar containers\n' "$container_name" >&2
  exit 1
}

new_task_def_arn="$(aws ecs register-task-definition \
  --region "$AWS_REGION" \
  --cli-input-json "file://${tmp_task_def}" \
  --query 'taskDefinition.taskDefinitionArn' \
  --output text)"

printf 'Registered ECS task definition %s (image %s)\n' "$new_task_def_arn" "$image_uri"

aws ecs update-service \
  --region "$AWS_REGION" \
  --cluster "$ECS_CLUSTER" \
  --service "$ECS_SERVICE" \
  --task-definition "$new_task_def_arn" \
  --force-new-deployment >/dev/null

aws ecs wait services-stable \
  --region "$AWS_REGION" \
  --cluster "$ECS_CLUSTER" \
  --services "$ECS_SERVICE"

printf 'ECS service %s is stable on %s\n' "$ECS_SERVICE" "$new_task_def_arn"
