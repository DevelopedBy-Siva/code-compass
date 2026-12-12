# Secret containers are provisioned by Terraform; populate values out-of-band via
# AWS Secrets Manager CLI or Console so secret values never enter Terraform state.
resource "aws_secretsmanager_secret" "qdrant_api_key" {
  name                    = "code-compass/${var.environment}/qdrant-api-key"
  description             = "Qdrant Cloud API key for Code Compass (populate out-of-band before enable_ecs_service=true)"
  recovery_window_in_days = 0
}

resource "aws_secretsmanager_secret" "proxy_shared_secret" {
  name                    = "code-compass/${var.environment}/proxy-shared-secret"
  description             = "High-entropy X-Proxy-Secret shared between Vercel proxy and ECS FastAPI (populate out-of-band)"
  recovery_window_in_days = 0
}

resource "aws_secretsmanager_secret" "metrics_api_token" {
  name                    = "code-compass/${var.environment}/metrics-api-token"
  description             = "Token required in X-Metrics-Token for /api/metrics/cache (populate out-of-band)"
  recovery_window_in_days = 0
}

resource "aws_secretsmanager_secret" "evaluation_capture_token" {
  name                    = "code-compass/${var.environment}/evaluation-capture-token"
  description             = "Server-side token authorizing protected evaluation capture on Code Compass ECS API"
  recovery_window_in_days = 0
}

resource "aws_secretsmanager_secret" "redis_url" {
  name                    = "code-compass/${var.environment}/redis-url"
  description             = "Authenticated Redis URL (redis://:<password>@<private-ip>:6379/0) shared by dedicated Redis EC2 and ECS (populate out-of-band)"
  recovery_window_in_days = 0
}
