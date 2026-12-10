# Stage B: SageMaker real-time inference endpoint (ml.g5.xlarge; quota L-1928E07B = 2 in us-east-2).
# Never use create_before_destroy on the endpoint/config; keep sagemaker_initial_instance_count = 1
# and scale runtime replicas via aws_appautoscaling_target rather than replacing endpoint config.
resource "aws_sagemaker_model" "inference" {
  count = var.enable_sagemaker_endpoint ? 1 : 0

  name               = "${var.sagemaker_endpoint_name}-model"
  execution_role_arn = aws_iam_role.sagemaker_execution.arn

  primary_container {
    image = var.inference_image_uri
    environment = {
      ENABLE_PROFILING                = "false"
      LOG_LEVEL                       = "INFO"
      REQUIRE_CUDA                    = "1"
      GPU_MAX_CONCURRENT_REQUESTS     = tostring(var.gpu_max_concurrent_requests)
      GPU_MAX_QUEUED_REQUESTS         = tostring(var.gpu_max_queued_requests)
      GPU_QUEUE_WAIT_SECONDS          = tostring(var.gpu_queue_wait_seconds)
      RERANKER_LOGITS_MODE            = var.reranker_logits_mode
      QWEN_EMBEDDING_BATCH_SIZE       = tostring(var.qwen_embedding_batch_size)
      QWEN_EMBEDDING_MAX_BATCH_TOKENS = tostring(var.qwen_embedding_max_batch_tokens)
      RAG_RERANK_BATCH_SIZE           = tostring(var.rag_rerank_batch_size)
      RAG_RERANK_MAX_BATCH_TOKENS     = tostring(var.rag_rerank_max_batch_tokens)
      EMBEDDING_MODEL_ID              = var.embedding_model_id
      EMBEDDING_MODEL_REVISION        = var.embedding_model_revision
      RERANKER_MODEL_ID               = var.reranker_model_id
      RERANKER_MODEL_REVISION         = var.reranker_model_revision
    }
  }

  lifecycle {
    create_before_destroy = false
  }
}

resource "aws_sagemaker_endpoint_configuration" "inference" {
  count = var.enable_sagemaker_endpoint ? 1 : 0

  name = "${var.sagemaker_endpoint_name}-config"

  production_variants {
    variant_name                                      = var.sagemaker_variant_name
    model_name                                        = aws_sagemaker_model.inference[0].name
    initial_instance_count                            = var.sagemaker_initial_instance_count
    instance_type                                     = var.sagemaker_instance_type
    initial_variant_weight                            = 1.0
    container_startup_health_check_timeout_in_seconds = var.sagemaker_startup_timeout_seconds
  }

  lifecycle {
    create_before_destroy = false

    precondition {
      condition     = !(var.enable_sagemaker_capacity_target || var.enable_sagemaker_autoscaling) || var.sagemaker_initial_instance_count == 1
      error_message = "Keep sagemaker_initial_instance_count = 1 when managing runtime replica count via Application Auto Scaling to avoid replacing the live endpoint configuration."
    }

    precondition {
      condition     = var.sagemaker_initial_instance_count <= var.sagemaker_endpoint_quota_limit
      error_message = "sagemaker_initial_instance_count exceeds sagemaker_endpoint_quota_limit."
    }
  }
}

resource "aws_sagemaker_endpoint" "inference" {
  count = var.enable_sagemaker_endpoint ? 1 : 0

  name                 = var.sagemaker_endpoint_name
  endpoint_config_name = aws_sagemaker_endpoint_configuration.inference[0].name

  depends_on = [aws_cloudwatch_log_group.sagemaker]

  lifecycle {
    create_before_destroy = false
  }
}

resource "aws_appautoscaling_target" "sagemaker" {
  count = var.enable_sagemaker_endpoint && (var.enable_sagemaker_capacity_target || var.enable_sagemaker_autoscaling) ? 1 : 0

  max_capacity       = var.sagemaker_max_capacity
  min_capacity       = var.sagemaker_min_capacity
  resource_id        = "endpoint/${aws_sagemaker_endpoint.inference[0].name}/variant/${var.sagemaker_variant_name}"
  scalable_dimension = "sagemaker:variant:DesiredInstanceCount"
  service_namespace  = "sagemaker"

  lifecycle {
    precondition {
      condition     = var.sagemaker_min_capacity <= var.sagemaker_max_capacity && var.sagemaker_max_capacity <= var.sagemaker_endpoint_quota_limit
      error_message = "SageMaker capacity bounds must satisfy sagemaker_min_capacity <= sagemaker_max_capacity <= sagemaker_endpoint_quota_limit."
    }
  }
}

resource "aws_appautoscaling_policy" "sagemaker" {
  count = var.enable_sagemaker_endpoint && var.enable_sagemaker_autoscaling ? 1 : 0

  name               = "${var.sagemaker_endpoint_name}-target-tracking"
  policy_type        = "TargetTrackingScaling"
  resource_id        = aws_appautoscaling_target.sagemaker[0].resource_id
  scalable_dimension = aws_appautoscaling_target.sagemaker[0].scalable_dimension
  service_namespace  = aws_appautoscaling_target.sagemaker[0].service_namespace

  target_tracking_scaling_policy_configuration {
    target_value       = var.sagemaker_target_tracking_value
    scale_out_cooldown = var.sagemaker_scale_out_cooldown_seconds
    scale_in_cooldown  = var.sagemaker_scale_in_cooldown_seconds

    predefined_metric_specification {
      predefined_metric_type = var.sagemaker_target_tracking_metric
    }
  }
}
