#!/usr/bin/env bash
set -euo pipefail

: "${AWS_REGION:?Set AWS_REGION}"
: "${STACK_NAME:=code-compass-prod}"
: "${PARAMETERS_FILE:?Set PARAMETERS_FILE to your CloudFormation parameters JSON}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
template_file="$repo_root/infra/code-compass-infra.yaml"

aws cloudformation validate-template \
  --region "$AWS_REGION" \
  --template-body "file://${template_file}" >/dev/null

deploy_args=(
  --region "$AWS_REGION"
  --stack-name "$STACK_NAME"
  --template-body "file://${template_file}"
  --parameters "file://${PARAMETERS_FILE}"
  --capabilities CAPABILITY_NAMED_IAM
)

if [[ "${EXECUTE_CHANGESET:-0}" != "1" ]]; then
  changeset_name="preview-$(date +%Y%m%d%H%M%S)"
  change_type="CREATE"
  if aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$STACK_NAME" >/dev/null 2>&1; then
    change_type="UPDATE"
  fi
  aws cloudformation create-change-set \
    "${deploy_args[@]}" \
    --change-set-name "$changeset_name" \
    --change-set-type "$change_type" >/dev/null
  aws cloudformation wait change-set-create-complete \
    --region "$AWS_REGION" \
    --stack-name "$STACK_NAME" \
    --change-set-name "$changeset_name" || true
  aws cloudformation describe-change-set \
    --region "$AWS_REGION" \
    --stack-name "$STACK_NAME" \
    --change-set-name "$changeset_name" \
    --query '{Status:Status,Reason:StatusReason,Changes:Changes[].ResourceChange.{Action:Action,LogicalId:LogicalResourceId,Type:ResourceType,Replacement:Replacement}}' \
    --output json
  printf '\nPreview only. Re-run with EXECUTE_CHANGESET=1 to apply changes.\n'
  exit 0
fi

aws cloudformation deploy \
  --region "$AWS_REGION" \
  --stack-name "$STACK_NAME" \
  --template-file "$template_file" \
  --parameter-overrides "file://${PARAMETERS_FILE}" \
  --capabilities CAPABILITY_NAMED_IAM
