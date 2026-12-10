variable "aws_region" {
  description = "AWS region for infrastructure (us-east-2 allowed by account SCP)."
  type        = string
  default     = "us-east-2"
}

variable "environment" {
  description = "Deployment environment label."
  type        = string
  default     = "prod"

  validation {
    condition     = contains(["prod", "staging"], var.environment)
    error_message = "environment must be prod or staging."
  }
}

variable "vpc_id" {
  description = "Existing default VPC ID in us-east-2 with an attached Internet Gateway."
  type        = string
  default     = "vpc-055ec1a79925e409f"
}

variable "public_subnet_ids" {
  description = "Existing public subnets in us-east-2 for ECS Fargate outbound internet access without a NAT Gateway."
  type        = list(string)
  default     = ["subnet-098ab2d13ff8c5d70", "subnet-0d4371b686b526ad7"]

  validation {
    condition     = length(var.public_subnet_ids) >= 2
    error_message = "Provide at least two public subnet IDs."
  }
}

variable "private_subnet_cidrs" {
  description = "Two non-overlapping private subnet CIDRs inside the default VPC for the internal ALB and CloudFront VPC origin."
  type        = list(string)
  default     = ["172.31.48.0/24", "172.31.49.0/24"]

  validation {
    condition     = length(var.private_subnet_cidrs) == 2 && var.private_subnet_cidrs[0] != var.private_subnet_cidrs[1]
    error_message = "Provide exactly two distinct private subnet CIDRs."
  }
}

variable "cloudfront_origin_read_timeout" {
  description = "CloudFront VPC origin response timeout in seconds (verified account quota L-AECE9FA7 = 120s)."
  type        = number
  default     = 120

  validation {
    condition     = var.cloudfront_origin_read_timeout >= 1 && var.cloudfront_origin_read_timeout <= 120
    error_message = "cloudfront_origin_read_timeout must be between 1 and 120 seconds."
  }
}

variable "cpu_ecr_repository_name" {
  description = "ECR repository name for the CPU FastAPI orchestration image."
  type        = string
  default     = "code-compass-cpu"
}

variable "inference_ecr_repository_name" {
  description = "ECR repository name for the GPU SageMaker inference image."
  type        = string
  default     = "code-compass-inference"
}

variable "legacy_ecr_repository_name" {
  description = "Optional legacy ECR repository name retained in IAM pull permissions for rollback."
  type        = string
  default     = "code-compass-legacy"
}

variable "ecs_cluster_name" {
  description = "ECS cluster name."
  type        = string
  default     = "code-compass-cluster"
}

variable "ecs_service_name" {
  description = "ECS service and FastAPI container name."
  type        = string
  default     = "code-compass-api"
}

variable "ecs_task_cpu" {
  description = "ECS Fargate task CPU units (2048 = 2 vCPUs)."
  type        = number
  default     = 2048

  validation {
    condition     = contains([1024, 2048, 4096], var.ecs_task_cpu)
    error_message = "ecs_task_cpu must be 1024, 2048, or 4096."
  }
}

variable "ecs_task_memory" {
  description = "ECS Fargate task memory in MiB (8192 = 8 GB)."
  type        = number
  default     = 8192

  validation {
    condition     = contains([4096, 8192, 16384], var.ecs_task_memory)
    error_message = "ecs_task_memory must be 4096, 8192, or 16384."
  }
}

variable "enable_ecs_service" {
  description = "Stage C toggle: set true after Secrets Manager values are populated, CPU image is pushed, and SageMaker is ready."
  type        = bool
  default     = false
}

variable "cpu_image_uri" {
  description = "Immutable CPU ECR image URI (e.g., <account>.dkr.ecr.us-east-2.amazonaws.com/code-compass-cpu@sha256:...)."
  type        = string
  default     = ""

  validation {
    condition     = !var.enable_ecs_service || length(trimspace(var.cpu_image_uri)) > 0
    error_message = "cpu_image_uri must be set when enable_ecs_service is true."
  }
}

variable "redis_image_uri" {
  description = "Pinned Redis sidecar container image URI (retained for Stage 1 migration and rollback)."
  type        = string
  default     = "public.ecr.aws/docker/library/redis:7.4.8-alpine@sha256:7aec734b2bb298a1d769fd8729f13b8514a41bf90fcdd1f38ec52267fbaa8ee6"
}

variable "enable_redis_ec2" {
  description = "Provision dedicated ARM64 EC2 Docker Redis instance, SG, and secret permissions."
  type        = bool
  default     = true
}

variable "use_external_redis" {
  description = "Stage 2 Redis cutover: true removes ECS Redis sidecar and injects REDIS_URL from Secrets Manager; false retains sidecar for safe Stage 1 / rollback."
  type        = bool
  default     = false

  validation {
    condition     = !var.use_external_redis || var.enable_redis_ec2
    error_message = "use_external_redis requires enable_redis_ec2 to be true."
  }
}

variable "redis_ec2_instance_type" {
  description = "EC2 instance type for the dedicated Redis container host."
  type        = string
  default     = "t4g.micro"
}

variable "redis_ec2_root_volume_size_gb" {
  description = "Encrypted gp3 root volume size (GiB) for the dedicated Redis EC2 instance."
  type        = number
  default     = 8
}

variable "redis_ec2_image_uri" {
  description = "Pinned Linux ARM64 manifest digest for official Redis 7.4.8 Alpine on t4g.micro."
  type        = string
  default     = "public.ecr.aws/docker/library/redis:7.4.8-alpine@sha256:d6550289be540d3c543ffa836fce6e74c265773c0d833953d0461d347729bb70"
}

variable "enable_sagemaker_endpoint" {
  description = "Stage B toggle: set true after GPU inference image is pushed to ECR."
  type        = bool
  default     = false
}

variable "inference_image_uri" {
  description = "Immutable GPU inference ECR image URI (e.g., <account>.dkr.ecr.us-east-2.amazonaws.com/code-compass-inference@sha256:...)."
  type        = string
  default     = ""

  validation {
    condition     = !var.enable_sagemaker_endpoint || length(trimspace(var.inference_image_uri)) > 0
    error_message = "inference_image_uri must be set when enable_sagemaker_endpoint is true."
  }
}

variable "sagemaker_endpoint_name" {
  description = "SageMaker inference endpoint name."
  type        = string
  default     = "code-compass-inference"
}

variable "sagemaker_instance_type" {
  description = "SageMaker GPU instance type."
  type        = string
  default     = "ml.g5.xlarge"
}

variable "sagemaker_startup_timeout_seconds" {
  description = "SageMaker container startup health check timeout in seconds."
  type        = number
  default     = 900
}

variable "embedding_model_id" {
  description = "Embedding Hugging Face model ID."
  type        = string
  default     = "Qwen/Qwen3-Embedding-0.6B"
}

variable "embedding_model_revision" {
  description = "Pinned Hugging Face commit hash for the embedding model."
  type        = string
  default     = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
}

variable "reranker_model_id" {
  description = "Reranker Hugging Face model ID."
  type        = string
  default     = "Qwen/Qwen3-Reranker-0.6B"
}

variable "reranker_model_revision" {
  description = "Pinned Hugging Face commit hash for the reranker model."
  type        = string
  default     = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
}

variable "reranker_logits_mode" {
  description = "Validated reranker logits mode."
  type        = string
  default     = "last_token_logits"
}

variable "rag_rerank_batch_size" {
  description = "Reranker batch size."
  type        = number
  default     = 8
}

variable "rag_rerank_max_batch_tokens" {
  description = "Maximum estimated tokens per reranker batch."
  type        = number
  default     = 16384
}

variable "qwen_embedding_batch_size" {
  description = "Embedding batch size."
  type        = number
  default     = 16
}

variable "qwen_embedding_max_batch_tokens" {
  description = "Maximum estimated tokens per embedding batch."
  type        = number
  default     = 16384
}

variable "gpu_max_concurrent_requests" {
  description = "Maximum concurrent requests executed on the GPU endpoint."
  type        = number
  default     = 1
}

variable "gpu_max_queued_requests" {
  description = "Maximum queued requests before HTTP 503 backpressure."
  type        = number
  default     = 32
}

variable "gpu_queue_wait_seconds" {
  description = "Maximum queue wait timeout in seconds."
  type        = number
  default     = 15.0
}

variable "bedrock_model_id" {
  description = "Amazon Bedrock model ID active in bedrock_region."
  type        = string
  default     = "qwen.qwen3-coder-30b-a3b-v1:0"
}

variable "bedrock_region" {
  description = "Optional Bedrock region override (defaults to aws_region)."
  type        = string
  default     = ""
}

variable "cors_origins" {
  description = "Comma-separated allowed frontend origins without trailing slash (e.g., https://code-compass-gamma.vercel.app)."
  type        = string
}

variable "qdrant_url" {
  description = "Qdrant Cloud HTTPS endpoint."
  type        = string
}

variable "qdrant_collection" {
  description = "Qdrant collection name."
  type        = string
  default     = "code_compass_qwen3_embedding_0_6b_last_token_cache_v2"
}

variable "github_repository" {
  description = "GitHub owner/repo allowed to assume the CI/CD OIDC deployment role."
  type        = string
  default     = "DevelopedBy-Siva/code-compass"
}

variable "existing_github_oidc_provider_arn" {
  description = "Existing IAM OIDC provider ARN for token.actions.githubusercontent.com; leave empty on a fresh account."
  type        = string
  default     = ""
}

variable "alert_email" {
  description = "Optional email address for AWS Budgets and CloudWatch alarm notifications."
  type        = string
  default     = ""
}

variable "monthly_budget_limit_usd" {
  description = "Monthly AWS Budgets alert threshold in USD (alerts only; does not stop resources)."
  type        = number
  default     = 50
}

variable "log_retention_days" {
  description = "CloudWatch Log Group retention in days."
  type        = number
  default     = 14
}
