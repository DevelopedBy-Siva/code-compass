output "backend_api_url" {
  description = "Default CloudFront HTTPS endpoint for Vercel BACKEND_API_URL."
  value       = "https://${aws_cloudfront_distribution.api.domain_name}"
}

output "cloudfront_distribution_id" {
  value = aws_cloudfront_distribution.api.id
}

output "cloudfront_vpc_origin_id" {
  value = aws_cloudfront_vpc_origin.alb.id
}

output "internal_alb_dns_name" {
  value = aws_lb.internal.dns_name
}

output "private_subnet_ids" {
  value = aws_subnet.private[*].id
}

output "cpu_ecr_repository_url" {
  value = aws_ecr_repository.cpu.repository_url
}

output "inference_ecr_repository_url" {
  value = aws_ecr_repository.inference.repository_url
}

output "ecs_cluster_name" {
  value = aws_ecs_cluster.main.name
}

output "ecs_service_name" {
  value = var.enable_ecs_service ? aws_ecs_service.api[0].name : var.ecs_service_name
}

output "sagemaker_endpoint_name" {
  value = var.enable_sagemaker_endpoint ? aws_sagemaker_endpoint.inference[0].name : var.sagemaker_endpoint_name
}

output "github_deploy_role_arn" {
  value = aws_iam_role.github_deploy.arn
}

output "sagemaker_execution_role_arn" {
  value = aws_iam_role.sagemaker_execution.arn
}

output "ecs_task_execution_role_arn" {
  value = aws_iam_role.ecs_execution.arn
}

output "ecs_task_role_arn" {
  value = aws_iam_role.ecs_task.arn
}

output "qdrant_api_key_secret_arn" {
  value = aws_secretsmanager_secret.qdrant_api_key.arn
}

output "proxy_shared_secret_arn" {
  value = aws_secretsmanager_secret.proxy_shared_secret.arn
}

output "metrics_api_token_secret_arn" {
  value = aws_secretsmanager_secret.metrics_api_token.arn
}

output "redis_url_secret_arn" {
  value = aws_secretsmanager_secret.redis_url.arn
}

output "redis_ec2_instance_id" {
  value = var.enable_redis_ec2 ? aws_instance.redis[0].id : ""
}

output "redis_ec2_private_ip" {
  value = var.enable_redis_ec2 ? aws_instance.redis[0].private_ip : ""
}
