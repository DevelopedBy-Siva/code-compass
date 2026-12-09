#!/usr/bin/env bash
set -euo pipefail

: "${AWS_REGION:?Set AWS_REGION}"
: "${SAGEMAKER_EXECUTION_ROLE_ARN:?Set SAGEMAKER_EXECUTION_ROLE_ARN}"
command -v jq >/dev/null || { printf 'jq is required\n' >&2; exit 1; }

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
service="${SERVICE:-inference}"
image_tag="${IMAGE_TAG:-$(git -C "$repo_root" rev-parse --short=12 HEAD 2>/dev/null || printf 'local')}"
account_id="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
instance_type="${SAGEMAKER_INSTANCE_TYPE:-ml.g5.xlarge}"
instance_count="${SAGEMAKER_INSTANCE_COUNT:-1}"
startup_timeout="${SAGEMAKER_STARTUP_TIMEOUT_SECONDS:-900}"

case "$service" in
  legacy)
    ecr_repository="${ECR_REPOSITORY:?Set ECR_REPOSITORY}"
    endpoint_name="${SAGEMAKER_ENDPOINT_NAME:?Set SAGEMAKER_ENDPOINT_NAME}"
    : "${QDRANT_URL:?Set QDRANT_URL}"
    : "${CORS_ORIGINS:?Set CORS_ORIGINS to the deployed Vercel origin}"
    if [[ -z "${QDRANT_API_KEY:-}" && -z "${QDRANT_API_KEY_SECRET_ARN:-}" ]]; then
      printf 'Set QDRANT_API_KEY_SECRET_ARN (recommended) or QDRANT_API_KEY\n' >&2
      exit 1
    fi
    container_env="$({
      jq -n \
        --arg app_env "${APP_ENV:-production}" \
        --arg enable_profiling "${ENABLE_PROFILING:-false}" \
        --arg log_level "${LOG_LEVEL:-INFO}" \
        --arg require_cuda "${REQUIRE_CUDA:-1}" \
        --arg aws_region "$AWS_REGION" \
        --arg bedrock_model "${BEDROCK_MODEL_ID:-qwen.qwen3-coder-next}" \
        --arg cors "$CORS_ORIGINS" \
        --arg qdrant_url "$QDRANT_URL" \
        --arg qdrant_collection "${QDRANT_COLLECTION:-code_compass_qwen3_embedding_0_6b_last_token_cache_v2}" \
        --arg repo_cache_dir "${REPO_CACHE_DIR:-/opt/ml/codecompass/repos}" \
        --arg secret_arn "${QDRANT_API_KEY_SECRET_ARN:-}" \
        --arg api_key "${QDRANT_API_KEY:-}" \
        --arg session_ttl "${SESSION_TTL_MINUTES:-120}" \
        '{APP_ENV:$app_env,ENABLE_PROFILING:$enable_profiling,LOG_LEVEL:$log_level,REQUIRE_CUDA:$require_cuda,AWS_REGION:$aws_region,BEDROCK_MODEL_ID:$bedrock_model,CORS_ORIGINS:$cors,QDRANT_URL:$qdrant_url,QDRANT_COLLECTION:$qdrant_collection,REPO_CACHE_DIR:$repo_cache_dir,SESSION_TTL_MINUTES:$session_ttl}
         + (if $secret_arn != "" then {QDRANT_API_KEY_SECRET_ARN:$secret_arn} else {} end)
         + (if $api_key != "" then {QDRANT_API_KEY:$api_key} else {} end)'
    })"
    ;;
  inference)
    ecr_repository="${ECR_INFERENCE_REPOSITORY:?Set ECR_INFERENCE_REPOSITORY}"
    endpoint_name="${SAGEMAKER_INFERENCE_ENDPOINT_NAME:?Set SAGEMAKER_INFERENCE_ENDPOINT_NAME}"
    container_env="$({
      jq -n \
        --arg enable_profiling "${ENABLE_PROFILING:-false}" \
        --arg log_level "${LOG_LEVEL:-INFO}" \
        --arg require_cuda "${REQUIRE_CUDA:-1}" \
        --arg max_concurrent "${GPU_MAX_CONCURRENT_REQUESTS:-1}" \
        --arg max_queued "${GPU_MAX_QUEUED_REQUESTS:-32}" \
        --arg queue_wait "${GPU_QUEUE_WAIT_SECONDS:-15.0}" \
        --arg logits_mode "${RERANKER_LOGITS_MODE:-last_token_logits}" \
        --arg embedding_batch "${QWEN_EMBEDDING_BATCH_SIZE:-16}" \
        --arg embedding_tokens "${QWEN_EMBEDDING_MAX_BATCH_TOKENS:-16384}" \
        --arg rerank_batch "${RAG_RERANK_BATCH_SIZE:-8}" \
        --arg rerank_tokens "${RAG_RERANK_MAX_BATCH_TOKENS:-16384}" \
        --arg embedding_model "${EMBEDDING_MODEL_ID:-Qwen/Qwen3-Embedding-0.6B}" \
        --arg reranker_model "${RERANKER_MODEL_ID:-Qwen/Qwen3-Reranker-0.6B}" \
        --arg embedding_rev "${EMBEDDING_MODEL_REVISION:-97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3}" \
        --arg reranker_rev "${RERANKER_MODEL_REVISION:-e61197ed45024b0ed8a2d74b80b4d909f1255473}" \
        '{ENABLE_PROFILING:$enable_profiling,LOG_LEVEL:$log_level,REQUIRE_CUDA:$require_cuda,GPU_MAX_CONCURRENT_REQUESTS:$max_concurrent,GPU_MAX_QUEUED_REQUESTS:$max_queued,GPU_QUEUE_WAIT_SECONDS:$queue_wait,RERANKER_LOGITS_MODE:$logits_mode,QWEN_EMBEDDING_BATCH_SIZE:$embedding_batch,QWEN_EMBEDDING_MAX_BATCH_TOKENS:$embedding_tokens,RAG_RERANK_BATCH_SIZE:$rerank_batch,RAG_RERANK_MAX_BATCH_TOKENS:$rerank_tokens,EMBEDDING_MODEL_ID:$embedding_model,RERANKER_MODEL_ID:$reranker_model}
         + (if $embedding_rev != "" then {EMBEDDING_MODEL_REVISION:$embedding_rev} else {} end)
         + (if $reranker_rev != "" then {RERANKER_MODEL_REVISION:$reranker_rev} else {} end)'
    })"
    ;;
  *)
    printf 'SERVICE must be one of: legacy, inference\n' >&2
    exit 1
    ;;
esac

if [[ "$service" == "inference" && "$instance_count" != "1" ]]; then
  printf 'The inference endpoint must use exactly one GPU instance\n' >&2
  exit 1
fi

image_uri="${IMAGE_URI:-$account_id.dkr.ecr.$AWS_REGION.amazonaws.com/$ecr_repository:$image_tag}"

deployment_hash="$(printf '%s\n%s\n%s\n%s\n%s' \
  "$image_uri" "$container_env" "$instance_type" "$instance_count" "$startup_timeout" \
  | openssl dgst -sha256 | awk '{print substr($NF,1,10)}')"
name_prefix="$(printf '%s' "$endpoint_name" | tr -cs 'A-Za-z0-9-' '-' | sed 's/^-//;s/-$//')"
model_name="$(printf '%.52s-%s' "$name_prefix" "$deployment_hash")"
endpoint_config_name="$model_name"

if ! aws sagemaker describe-model --region "$AWS_REGION" --model-name "$model_name" >/dev/null 2>&1; then
  primary_container="$(jq -n --arg image "$image_uri" --argjson env "$container_env" '{Image:$image,Environment:$env}')"
  aws sagemaker create-model \
    --region "$AWS_REGION" \
    --model-name "$model_name" \
    --execution-role-arn "$SAGEMAKER_EXECUTION_ROLE_ARN" \
    --primary-container "$primary_container" >/dev/null
fi

if ! aws sagemaker describe-endpoint-config \
  --region "$AWS_REGION" \
  --endpoint-config-name "$endpoint_config_name" >/dev/null 2>&1; then
  production_variants="$(jq -n \
    --arg model "$model_name" \
    --arg instance_type "$instance_type" \
    --argjson instance_count "$instance_count" \
    --argjson startup_timeout "$startup_timeout" \
    '[{VariantName:"AllTraffic",ModelName:$model,InitialInstanceCount:$instance_count,InstanceType:$instance_type,InitialVariantWeight:1.0,ContainerStartupHealthCheckTimeoutInSeconds:$startup_timeout}]')"
  aws sagemaker create-endpoint-config \
    --region "$AWS_REGION" \
    --endpoint-config-name "$endpoint_config_name" \
    --production-variants "$production_variants" >/dev/null
fi

create_endpoint() {
  aws sagemaker create-endpoint \
    --region "$AWS_REGION" \
    --endpoint-name "$endpoint_name" \
    --endpoint-config-name "$endpoint_config_name" >/dev/null
}

if endpoint_description="$(aws sagemaker describe-endpoint \
  --region "$AWS_REGION" \
  --endpoint-name "$endpoint_name" 2>/dev/null)"; then
  endpoint_status="$(jq -r '.EndpointStatus' <<<"$endpoint_description")"

  if [[ "$endpoint_status" == "Failed" ]]; then
    printf 'Deleting failed SageMaker endpoint %s before recreating it\n' \
      "$endpoint_name"
    aws sagemaker delete-endpoint \
      --region "$AWS_REGION" \
      --endpoint-name "$endpoint_name"
    aws sagemaker wait endpoint-deleted \
      --region "$AWS_REGION" \
      --endpoint-name "$endpoint_name"
    create_endpoint
  elif [[ "$endpoint_status" == "Deleting" ]]; then
    printf 'Waiting for SageMaker endpoint %s to finish deleting before recreating it\n' \
      "$endpoint_name"
    aws sagemaker wait endpoint-deleted \
      --region "$AWS_REGION" \
      --endpoint-name "$endpoint_name"
    create_endpoint
  else
    if [[ "$endpoint_status" != "InService" ]]; then
      aws sagemaker wait endpoint-in-service \
        --region "$AWS_REGION" \
        --endpoint-name "$endpoint_name"
      endpoint_description="$(aws sagemaker describe-endpoint \
        --region "$AWS_REGION" \
        --endpoint-name "$endpoint_name")"
    fi

    current_config="$(jq -r '.EndpointConfigName' <<<"$endpoint_description")"
    if [[ "$current_config" != "$endpoint_config_name" ]]; then
      if [[ "${SAGEMAKER_RECREATE_ON_UPDATE:-1}" == "1" && "$instance_count" == "1" ]]; then
        # When ml.g5.xlarge endpoint quota is 1, an in-place update cannot launch
        # a replacement instance alongside the active one. Delete first, then create.
        printf 'Recreating SageMaker endpoint %s (quota-safe 1-instance replacement)\n' \
          "$endpoint_name"
        aws sagemaker delete-endpoint \
          --region "$AWS_REGION" \
          --endpoint-name "$endpoint_name"
        aws sagemaker wait endpoint-deleted \
          --region "$AWS_REGION" \
          --endpoint-name "$endpoint_name"
        create_endpoint
      else
        aws sagemaker update-endpoint \
          --region "$AWS_REGION" \
          --endpoint-name "$endpoint_name" \
          --endpoint-config-name "$endpoint_config_name" >/dev/null
      fi
    fi
  fi
else
  create_endpoint
fi

aws sagemaker wait endpoint-in-service \
  --region "$AWS_REGION" \
  --endpoint-name "$endpoint_name"

printf 'SageMaker endpoint %s is InService with %s\n' \
  "$endpoint_name" "$endpoint_config_name"
