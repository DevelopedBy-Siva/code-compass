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
    { name = "S3_INDEX_ARTIFACTS_ENABLED", value = tostring(var.enable_s3_index_artifacts) },
    { name = "S3_INDEX_BUCKET", value = var.enable_s3_index_artifacts ? local.s3_index_bucket_name : "" },
    { name = "S3_INDEX_PREFIX", value = var.s3_index_prefix },
    { name = "QDRANT_RETAIN_GENERATIONS", value = tostring(var.qdrant_retain_generations) },
    { name = "QDRANT_AUTO_CLEANUP_ENABLED", value = tostring(var.qdrant_auto_cleanup_enabled) },
    { name = "QDRANT_MAX_COLLECTION_POINTS", value = "180000" },
    { name = "ECS_SCALE_IN_PROTECTION_ENABLED", value = tostring(var.enable_ecs_scale_in_protection) },
    { name = "LOCAL_INDEX_MAX_BYTES", value = "1073741824" },
    { name = "MAX_CONCURRENT_HYDRATIONS", value = "2" },
  ]

  api_environment_evaluation_capture = var.evaluation_capture_enabled ? [
    { name = "EVALUATION_CAPTURE_ENABLED", value = "true" },
  ] : []

  api_secrets_base = [
    { name = "QDRANT_API_KEY", valueFrom = aws_secretsmanager_secret.qdrant_api_key.arn },
    { name = "PROXY_SHARED_SECRET", valueFrom = aws_secretsmanager_secret.proxy_shared_secret.arn },
    { name = "METRICS_API_TOKEN", valueFrom = aws_secretsmanager_secret.metrics_api_token.arn },
  ]

  api_secrets_evaluation_capture = var.evaluation_capture_enabled ? [
    { name = "EVALUATION_CAPTURE_TOKEN", valueFrom = aws_secretsmanager_secret.evaluation_capture_token.arn },
  ] : []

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
        local.api_environment_evaluation_capture,
      )
      secrets = concat(
        local.api_secrets_base,
        var.use_external_redis ? [{ name = "REDIS_URL", valueFrom = aws_secretsmanager_secret.redis_url.arn }] : [],
        local.api_secrets_evaluation_capture,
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

  lifecycle {
    precondition {
      condition = (
        (var.ecs_task_cpu == 1024 && var.ecs_task_memory <= 8192) ||
        (var.ecs_task_cpu == 2048 && var.ecs_task_memory >= 4096 && var.ecs_task_memory <= 16384) ||
        (var.ecs_task_cpu == 4096 && var.ecs_task_memory >= 8192)
      )
      error_message = "ecs_task_cpu and ecs_task_memory must form a valid AWS Fargate CPU/memory combination."
    }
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
  desired_count                      = var.ecs_desired_count
  launch_type                        = "FARGATE"
  health_check_grace_period_seconds  = 60
  deployment_minimum_healthy_percent = var.ecs_deployment_minimum_healthy_percent
  deployment_maximum_percent         = var.ecs_deployment_maximum_percent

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

  lifecycle {
    ignore_changes = [desired_count]

    precondition {
      condition = var.enable_ecs_multi_replica || (
        var.ecs_desired_count == 1 &&
        !var.enable_ecs_autoscaling &&
        var.ecs_deployment_minimum_healthy_percent == 0 &&
        var.ecs_deployment_maximum_percent == 100
      )
      error_message = "Multi-replica or overlapping ECS deployments are blocked until distributed session state and indexing coordination are validated (enable_ecs_multi_replica = false)."
    }
  }

  depends_on = [aws_lb_listener.http]
}

resource "aws_appautoscaling_target" "ecs" {
  count = var.enable_ecs_service && var.enable_ecs_autoscaling ? 1 : 0

  max_capacity       = var.ecs_max_capacity
  min_capacity       = var.ecs_min_capacity
  resource_id        = "service/${aws_ecs_cluster.main.name}/${aws_ecs_service.api[0].name}"
  scalable_dimension = "ecs:service:DesiredCount"
  service_namespace  = "ecs"

  lifecycle {
    precondition {
      condition     = var.enable_ecs_multi_replica && var.ecs_min_capacity <= var.ecs_max_capacity
      error_message = "ECS autoscaling requires enable_ecs_multi_replica = true and ecs_min_capacity <= ecs_max_capacity."
    }
  }
}

resource "aws_appautoscaling_policy" "ecs_alb_request_count" {
  count = var.enable_ecs_service && var.enable_ecs_autoscaling ? 1 : 0

  name               = "${local.name_prefix}-ecs-alb-request-count-target-tracking"
  policy_type        = "TargetTrackingScaling"
  resource_id        = aws_appautoscaling_target.ecs[0].resource_id
  scalable_dimension = aws_appautoscaling_target.ecs[0].scalable_dimension
  service_namespace  = aws_appautoscaling_target.ecs[0].service_namespace

  target_tracking_scaling_policy_configuration {
    target_value       = var.ecs_alb_request_count_target
    scale_out_cooldown = var.ecs_scale_out_cooldown_seconds
    scale_in_cooldown  = var.ecs_scale_in_cooldown_seconds

    predefined_metric_specification {
      predefined_metric_type = "ALBRequestCountPerTarget"
      resource_label         = "${aws_lb.internal.arn_suffix}/${aws_lb_target_group.api.arn_suffix}"
    }
  }
}
