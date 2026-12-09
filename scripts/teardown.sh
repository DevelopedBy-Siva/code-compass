#!/usr/bin/env bash
set -euo pipefail

: "${AWS_REGION:?Set AWS_REGION (e.g. us-east-2)}"
stack_name="${STACK_NAME:-code-compass-prod}"
env_name="${ENVIRONMENT_NAME:-prod}"
endpoint_name="${SAGEMAKER_INFERENCE_ENDPOINT_NAME:-code-compass-inference}"
ecs_cluster="${ECS_CLUSTER:-code-compass-cluster}"
ecs_service="${ECS_SERVICE:-code-compass-api}"
cpu_ecr_repo="${ECR_CPU_REPOSITORY:-code-compass-cpu}"
inference_ecr_repo="${ECR_INFERENCE_REPOSITORY:-code-compass-inference}"
dry_run=1
if [[ "${CONFIRM_TEARDOWN:-0}" == "1" ]]; then
  dry_run=0
fi

run_or_echo() {
  if [[ "$dry_run" -eq 1 ]]; then
    printf '[dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

cleanup_cloudfront_distribution() {
  local dist_id="$1"
  if [[ -z "$dist_id" || "$dist_id" == "None" ]]; then
    return 0
  fi
  if ! aws cloudfront get-distribution --id "$dist_id" >/dev/null 2>&1; then
    return 0
  fi
  if [[ "$dry_run" -eq 1 ]]; then
    printf '[dry-run] disable and delete CloudFront distribution %s\n' "$dist_id"
    return 0
  fi
  command -v jq >/dev/null || { printf 'jq is required to disable CloudFront distribution %s\n' "$dist_id" >&2; return 1; }
  local dist_json etag enabled cfg_file
  dist_json="$(aws cloudfront get-distribution-config --id "$dist_id" --output json)"
  etag="$(jq -r '.ETag' <<<"$dist_json")"
  enabled="$(jq -r '.DistributionConfig.Enabled' <<<"$dist_json")"
  if [[ "$enabled" == "true" ]]; then
    cfg_file="$(mktemp)"
    jq '.DistributionConfig.Enabled = false' <<<"$dist_json" > "$cfg_file"
    etag="$(aws cloudfront update-distribution \
      --id "$dist_id" \
      --if-match "$etag" \
      --distribution-config "file://${cfg_file}" \
      --query 'ETag' \
      --output text)"
    rm -f "$cfg_file"
    aws cloudfront wait distribution-deployed --id "$dist_id"
  fi
  aws cloudfront delete-distribution --id "$dist_id" --if-match "$etag"
}

cleanup_cloudfront_vpc_origin() {
  local vpc_origin_id="$1"
  if [[ -z "$vpc_origin_id" || "$vpc_origin_id" == "None" ]]; then
    return 0
  fi
  local origin_json etag
  if ! origin_json="$(aws cloudfront get-vpc-origin --id "$vpc_origin_id" --output json 2>/dev/null)"; then
    return 0
  fi
  if [[ "$dry_run" -eq 1 ]]; then
    printf '[dry-run] delete CloudFront VPC origin %s\n' "$vpc_origin_id"
    return 0
  fi
  etag="$(jq -r '.ETag' <<<"$origin_json")"
  aws cloudfront delete-vpc-origin --id "$vpc_origin_id" --if-match "$etag" >/dev/null || true
  for _ in $(seq 1 60); do
    if ! aws cloudfront get-vpc-origin --id "$vpc_origin_id" >/dev/null 2>&1; then
      return 0
    fi
    sleep 10
  done
}

printf 'Code Compass teardown target: region=%s stack=%s endpoint=%s\n' \
  "$AWS_REGION" "$stack_name" "$endpoint_name"
if [[ "$dry_run" -eq 1 ]]; then
  printf 'Dry-run mode active. Re-run with CONFIRM_TEARDOWN=1 to execute deletions.\n\n'
fi

cf_dist_id="$(aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$stack_name" \
  --query "Stacks[0].Outputs[?OutputKey=='CloudFrontDistributionId'].OutputValue" --output text 2>/dev/null || true)"
cf_vpc_origin_id="$(aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$stack_name" \
  --query "Stacks[0].Outputs[?OutputKey=='CloudFrontVpcOriginId'].OutputValue" --output text 2>/dev/null || true)"

# 1. Delete SageMaker inference endpoint, configs, and models (stops GPU billing immediately).
if aws sagemaker describe-endpoint --region "$AWS_REGION" --endpoint-name "$endpoint_name" >/dev/null 2>&1; then
  run_or_echo aws sagemaker delete-endpoint --region "$AWS_REGION" --endpoint-name "$endpoint_name"
  if [[ "$dry_run" -eq 0 ]]; then
    aws sagemaker wait endpoint-deleted --region "$AWS_REGION" --endpoint-name "$endpoint_name" || true
  fi
fi

for cfg in $(aws sagemaker list-endpoint-configs --region "$AWS_REGION" --name-contains "$endpoint_name" --query 'EndpointConfigs[].EndpointConfigName' --output text 2>/dev/null || true); do
  if [[ "$cfg" == "$endpoint_name"* ]]; then
    run_or_echo aws sagemaker delete-endpoint-config --region "$AWS_REGION" --endpoint-config-name "$cfg"
  fi
done

for mdl in $(aws sagemaker list-models --region "$AWS_REGION" --name-contains "$endpoint_name" --query 'Models[].ModelName' --output text 2>/dev/null || true); do
  if [[ "$mdl" == "$endpoint_name"* ]]; then
    run_or_echo aws sagemaker delete-model --region "$AWS_REGION" --model-name "$mdl"
  fi
done

# 2. Scale down ECS service cleanly before stack deletion.
if aws ecs describe-services --region "$AWS_REGION" --cluster "$ecs_cluster" --services "$ecs_service" --query 'services[0].status' --output text 2>/dev/null | grep -qE 'ACTIVE|DRAINING'; then
  run_or_echo aws ecs update-service --region "$AWS_REGION" --cluster "$ecs_cluster" --service "$ecs_service" --desired-count 0 >/dev/null
  if [[ "$dry_run" -eq 0 ]]; then
    aws ecs wait services-stable --region "$AWS_REGION" --cluster "$ecs_cluster" --services "$ecs_service" || true
  fi
fi

# 3. Force-delete ECR repositories so CloudFormation stack deletion will not fail on non-empty repos.
for repo in "$cpu_ecr_repo" "$inference_ecr_repo"; do
  if aws ecr describe-repositories --region "$AWS_REGION" --repository-names "$repo" >/dev/null 2>&1; then
    run_or_echo aws ecr delete-repository --region "$AWS_REGION" --repository-name "$repo" --force >/dev/null
  fi
done

# 4. Disable and delete CloudFront distribution & VPC Origin cleanly before stack deletion
#    so private subnet ENIs and internal ALB dependencies release reliably.
cleanup_cloudfront_distribution "$cf_dist_id"
cleanup_cloudfront_vpc_origin "$cf_vpc_origin_id"

# 5. Delete CloudFormation stack (ECS, internal ALB, target group, private subnets, security groups, IAM roles, OIDC, logs, Budgets).
if aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$stack_name" >/dev/null 2>&1; then
  run_or_echo aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$stack_name"
  if [[ "$dry_run" -eq 0 ]]; then
    if ! aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "$stack_name"; then
      cleanup_cloudfront_distribution "$cf_dist_id"
      cleanup_cloudfront_vpc_origin "$cf_vpc_origin_id"
      aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$stack_name"
      aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "$stack_name"
    fi
  fi
fi

# 6. Force-delete application Secrets Manager entries without recovery window fees (if still present).
for secret_name in \
  "code-compass/${env_name}/qdrant-api-key" \
  "code-compass/${env_name}/proxy-shared-secret" \
  "code-compass/${env_name}/metrics-api-token"; do
  if aws secretsmanager describe-secret --region "$AWS_REGION" --secret-id "$secret_name" >/dev/null 2>&1; then
    run_or_echo aws secretsmanager delete-secret --region "$AWS_REGION" --secret-id "$secret_name" --force-delete-without-recovery >/dev/null
  fi
done

# 7. Remove any residual SageMaker/ECS log groups created outside CloudFormation.
for lg in "/aws/sagemaker/Endpoints/${endpoint_name}" "/ecs/${ecs_service}"; do
  if aws logs describe-log-groups --region "$AWS_REGION" --log-group-name-prefix "$lg" --query "logGroups[?logGroupName=='$lg'].logGroupName" --output text 2>/dev/null | grep -q "$lg"; then
    run_or_echo aws logs delete-log-group --region "$AWS_REGION" --log-group-name "$lg"
  fi
done

if [[ "$dry_run" -eq 1 ]]; then
  printf '\nDry-run complete. No resources were deleted.\n'
else
  printf '\nTeardown complete for %s in %s. Qdrant Cloud collections and GitHub repository were preserved.\n' \
    "$stack_name" "$AWS_REGION"
fi
