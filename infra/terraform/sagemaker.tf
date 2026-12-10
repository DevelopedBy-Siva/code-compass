# Stage B: SageMaker real-time inference endpoint (ml.g5.xlarge, 1 instance).
# Account quota L-1928E07B = 1.0: never use create_before_destroy; when updating
# image/env config, first apply enable_sagemaker_endpoint=false, then apply true.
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
    variant_name                                      = "AllTraffic"
    model_name                                        = aws_sagemaker_model.inference[0].name
    initial_instance_count                            = 1
    instance_type                                     = var.sagemaker_instance_type
    initial_variant_weight                            = 1.0
    container_startup_health_check_timeout_in_seconds = var.sagemaker_startup_timeout_seconds
  }

  lifecycle {
    create_before_destroy = false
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
