#!/usr/bin/env bash
set -euo pipefail

: "${AWS_REGION:?Set AWS_REGION}"
: "${SAGEMAKER_INFERENCE_ENDPOINT_NAME:?Set SAGEMAKER_INFERENCE_ENDPOINT_NAME}"
command -v jq >/dev/null || { printf 'jq is required\n' >&2; exit 1; }

response_file="$(mktemp)"
trap 'rm -f "$response_file"' EXIT

invoke() {
  local body="$1"
  aws sagemaker-runtime invoke-endpoint \
    --region "$AWS_REGION" \
    --endpoint-name "$SAGEMAKER_INFERENCE_ENDPOINT_NAME" \
    --content-type application/json \
    --accept application/json \
    --cli-binary-format raw-in-base64-out \
    --body "$body" \
    "$response_file" >/dev/null
}

invoke '{"action":"metadata","payload":{}}'
embedding_dim="$(jq -er '.embedding_dim | select(type == "number" and . > 0)' "$response_file")"

embedding_request="$(jq -cn \
  '{action:"embed_text",payload:{text:"Where is request validation handled?"}}')"
invoke "$embedding_request"
jq -e --argjson dim "$embedding_dim" \
  '(.embedding | length) == $dim and all(.embedding[]; type == "number")' \
  "$response_file" >/dev/null

batch_request="$(jq -cn \
  '{action:"embed_batch",payload:{texts:["def validate(): pass","class Router: pass"]}}')"
invoke "$batch_request"
jq -e --argjson dim "$embedding_dim" \
  '(.embeddings | length) == 2 and all(.embeddings[]; length == $dim)' \
  "$response_file" >/dev/null

rerank_request="$(jq -cn \
  '{action:"score_relevance_batch",payload:{query:"Where is request validation handled?",documents:["validation handler","unrelated documentation"]}}')"
invoke "$rerank_request"
jq -e \
  '(.scores | length) == 2 and all(.scores[]; type == "number" and . >= 0 and . <= 1)' \
  "$response_file" >/dev/null

printf 'Inference endpoint %s passed metadata, embed_text, embed_batch, and reranking checks (dimension %s)\n' \
  "$SAGEMAKER_INFERENCE_ENDPOINT_NAME" "$embedding_dim"
