resource "aws_ecs_cluster" "main" {
  name = var.ecs_cluster_name
}

locals {
  redis_sidecar_containers = var.use_external_redis ? [] : [
    {
      name              = "redis"
      image             = var.redis_image_uri
      essential         = false
      memory            = 512
      memoryReservation = 256
      stopTimeout       = 15
      command = [
        "redis-server",
        "--bind",
        "127.0.0.1",
        "--port",
        "6379",
        "--maxmemory",
        "256mb",
        "--maxmemory-policy",
        "allkeys-lru",
        "--save",
        "",
        "--appendonly",
        "no",
        "--protected-mode",
        "yes",
      ]
      healthCheck = {
        command     = ["CMD-SHELL", "redis-cli -h 127.0.0.1 -p 6379 ping | grep -q PONG"]
        interval    = 10
        timeout     = 3
        retries     = 5
        startPeriod = 5
      }
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.ecs.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "redis"
        }
      }
    }
  ]

  api_environment_base = [
    { name = "APP_ENV", value = "production" },
    { name = "PORT", value = "8000" },
    { name = "LOG_LEVEL", value = "INFO" },
    { name = "ENABLE_PROFILING", value = "false" },
    { name = "AWS_REGION", value = var.aws_region },
    { name = "BEDROCK_REGION", value = local.bedrock_region },
    { name = "BEDROCK_MODEL_ID", value = var.bedrock_model_id },
    { name = "INFERENCE_MODE", value = "sagemaker" },
    { name = "SAGEMAKER_INFERENCE_ENDPOINT_NAME", value = var.sagemaker_endpoint_name },
    { name = "QDRANT_URL", value = var.qdrant_url },
    { name = "QDRANT_COLLECTION", value = var.qdrant_collection },
    { name = "CORS_ORIGINS", value = var.cors_origins },
    { name = "REPO_CACHE_DIR", value = "/opt/codecompass/repos" },
  ]

  api_environment_tail = [
    { name = "REDIS_KEY_PREFIX", value = "cc:v2" },
    { name = "GRACEFUL_SHUTDOWN_SECONDS", value = "30" },
    { name = "MAX_CONCURRENT_INDEX_JOBS", value = "2" },
    { name = "QWEN_EMBEDDING_BATCH_SIZE", value = tostring(var.qwen_embedding_batch_size) },
    { name = "REMOTE_RERANK_BATCH_SIZE", value = "16" },
    { name = "RERANKER_LOGITS_MODE", value = var.reranker_logits_mode },
    { name = "RAG_RERANK_BATCH_SIZE", value = tostring(var.rag_rerank_batch_size) },
    { name = "RAG_RERANK_MAX_BATCH_TOKENS", value = tostring(var.rag_rerank_max_batch_tokens) },
  ]

  api_secrets_base = [
    { name = "QDRANT_API_KEY", valueFrom = aws_secretsmanager_secret.qdrant_api_key.arn },
    { name = "PROXY_SHARED_SECRET", valueFrom = aws_secretsmanager_secret.proxy_shared_secret.arn },
    { name = "METRICS_API_TOKEN", valueFrom = aws_secretsmanager_secret.metrics_api_token.arn },
  ]

  api_container = merge(
    {
      name              = var.ecs_service_name
      image             = var.cpu_image_uri
      essential         = true
      memoryReservation = 4096
      stopTimeout       = 45
      portMappings = [{
        containerPort = 8000
        hostPort      = 8000
        protocol      = "tcp"
      }]
      environment = concat(
        local.api_environment_base,
        var.use_external_redis ? [] : [{ name = "REDIS_URL", value = "redis://127.0.0.1:6379/0" }],
        local.api_environment_tail,
      )
      secrets = concat(
        local.api_secrets_base,
        var.use_external_redis ? [{ name = "REDIS_URL", valueFrom = aws_secretsmanager_secret.redis_url.arn }] : [],
      )
      healthCheck = {
        command     = ["CMD-SHELL", "python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)\""]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 30
      }
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.ecs.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "api"
        }
      }
    },
    var.use_external_redis ? {} : {
      dependsOn = [{
        containerName = "redis"
        condition     = "HEALTHY"
      }]
    },
  )
}

# Stage C: FastAPI CPU orchestration (+ optional Redis sidecar during Stage 1 / rollback).
resource "aws_ecs_task_definition" "api" {
  count = var.enable_ecs_service ? 1 : 0

  family                   = "${local.name_prefix}-api"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = tostring(var.ecs_task_cpu)
  memory                   = tostring(var.ecs_task_memory)
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  task_role_arn            = aws_iam_role.ecs_task.arn

  runtime_platform {
    cpu_architecture        = "X86_64"
    operating_system_family = "LINUX"
  }

  container_definitions = jsonencode(concat(
    local.redis_sidecar_containers,
    [local.api_container],
  ))
}

resource "aws_ecs_service" "api" {
  count = var.enable_ecs_service ? 1 : 0

  name                               = var.ecs_service_name
  cluster                            = aws_ecs_cluster.main.id
  task_definition                    = aws_ecs_task_definition.api[0].arn
  desired_count                      = 1
  launch_type                        = "FARGATE"
  health_check_grace_period_seconds  = 60
  deployment_minimum_healthy_percent = 0
  deployment_maximum_percent         = 100

  network_configuration {
    subnets          = var.public_subnet_ids
    security_groups  = [aws_security_group.ecs.id]
    assign_public_ip = true
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.api.arn
    container_name   = var.ecs_service_name
    container_port   = 8000
  }

  depends_on = [aws_lb_listener.http]
}
