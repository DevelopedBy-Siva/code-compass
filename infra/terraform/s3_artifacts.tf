locals {
  s3_index_bucket_name = "code-compass-${var.environment}-index-artifacts-${local.account_id}"
  s3_index_bucket_arn  = var.enable_s3_index_artifacts ? aws_s3_bucket.index_artifacts[0].arn : ""
}

resource "aws_s3_bucket" "index_artifacts" {
  count         = var.enable_s3_index_artifacts ? 1 : 0
  bucket        = local.s3_index_bucket_name
  force_destroy = var.s3_artifact_force_destroy

  tags = {
    Name        = local.s3_index_bucket_name
    Environment = var.environment
    Component   = "index-artifacts"
  }
}

resource "aws_s3_bucket_ownership_controls" "index_artifacts" {
  count  = var.enable_s3_index_artifacts ? 1 : 0
  bucket = aws_s3_bucket.index_artifacts[0].id

  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_public_access_block" "index_artifacts" {
  count                   = var.enable_s3_index_artifacts ? 1 : 0
  bucket                  = aws_s3_bucket.index_artifacts[0].id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "index_artifacts" {
  count  = var.enable_s3_index_artifacts ? 1 : 0
  bucket = aws_s3_bucket.index_artifacts[0].id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_policy" "index_artifacts" {
  count  = var.enable_s3_index_artifacts ? 1 : 0
  bucket = aws_s3_bucket.index_artifacts[0].id

  depends_on = [aws_s3_bucket_public_access_block.index_artifacts]

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "DenyInsecureTransport"
        Effect    = "Deny"
        Principal = "*"
        Action    = "s3:*"
        Resource = [
          aws_s3_bucket.index_artifacts[0].arn,
          "${aws_s3_bucket.index_artifacts[0].arn}/*",
        ]
        Condition = {
          Bool = {
            "aws:SecureTransport" = "false"
          }
        }
      },
    ]
  })
}

resource "aws_s3_bucket_lifecycle_configuration" "index_artifacts" {
  count  = var.enable_s3_index_artifacts ? 1 : 0
  bucket = aws_s3_bucket.index_artifacts[0].id

  rule {
    id     = "cleanup-incomplete-multipart-and-expire-old-artifacts"
    status = "Enabled"

    filter {
      prefix = "${var.s3_index_prefix}/"
    }

    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }

    expiration {
      days = var.s3_artifact_retention_days
    }
  }
}

data "aws_route_tables" "s3_gateway_vpc" {
  count  = var.enable_s3_index_artifacts && var.enable_s3_vpc_endpoint ? 1 : 0
  vpc_id = var.vpc_id
}

resource "aws_vpc_endpoint" "s3" {
  count             = var.enable_s3_index_artifacts && var.enable_s3_vpc_endpoint ? 1 : 0
  vpc_id            = var.vpc_id
  service_name      = "com.amazonaws.${var.aws_region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = data.aws_route_tables.s3_gateway_vpc[0].ids

  tags = {
    Name        = "code-compass-${var.environment}-s3-gateway"
    Environment = var.environment
    Component   = "index-artifacts"
  }
}
