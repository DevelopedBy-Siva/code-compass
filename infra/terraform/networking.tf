data "aws_caller_identity" "current" {}

data "aws_availability_zones" "available" {
  state = "available"
}

data "aws_vpc" "selected" {
  id = var.vpc_id
}

data "aws_subnet" "public" {
  for_each = toset(var.public_subnet_ids)
  id       = each.value
}

data "aws_ec2_managed_prefix_list" "cloudfront_origin_facing" {
  name = "com.amazonaws.global.cloudfront.origin-facing"
}

locals {
  name_prefix    = "code-compass-${var.environment}"
  bedrock_region = trimspace(var.bedrock_region) != "" ? trimspace(var.bedrock_region) : var.aws_region
  public_cidrs   = [for s in values(data.aws_subnet.public) : s.cidr_block]
  private_azs    = slice(data.aws_availability_zones.available.names, 0, 2)

  # Exact 32-bit IPv4 CIDR range bounds for non-overlap and VPC containment checks.
  vpc_start = sum([for i, o in split(".", cidrhost(data.aws_vpc.selected.cidr_block, 0)) : tonumber(o) * pow(256, 3 - i)])
  vpc_end   = local.vpc_start + pow(2, 32 - tonumber(split("/", data.aws_vpc.selected.cidr_block)[1])) - 1

  public_ranges = [for c in local.public_cidrs : {
    start = sum([for i, o in split(".", cidrhost(c, 0)) : tonumber(o) * pow(256, 3 - i)])
    end   = sum([for i, o in split(".", cidrhost(c, 0)) : tonumber(o) * pow(256, 3 - i)]) + pow(2, 32 - tonumber(split("/", c)[1])) - 1
  }]

  private_ranges = [for c in var.private_subnet_cidrs : {
    start = sum([for i, o in split(".", cidrhost(c, 0)) : tonumber(o) * pow(256, 3 - i)])
    end   = sum([for i, o in split(".", cidrhost(c, 0)) : tonumber(o) * pow(256, 3 - i)]) + pow(2, 32 - tonumber(split("/", c)[1])) - 1
  }]

  cidrs_in_vpc      = alltrue([for r in local.private_ranges : r.start >= local.vpc_start && r.end <= local.vpc_end])
  no_public_overlap = !anytrue(flatten([for priv in local.private_ranges : [for pub in local.public_ranges : priv.start <= pub.end && pub.start <= priv.end]]))
  no_self_overlap   = !(local.private_ranges[0].start <= local.private_ranges[1].end && local.private_ranges[1].start <= local.private_ranges[0].end)
}

# Private route table (local VPC routing only; no Internet Gateway route).
resource "aws_route_table" "private" {
  vpc_id = data.aws_vpc.selected.id

  tags = {
    Name = "${local.name_prefix}-private-rt"
  }
}

# Minimum two private subnets in separate AZs for the internal ALB and CloudFront VPC origin.
resource "aws_subnet" "private" {
  count = 2

  vpc_id                  = data.aws_vpc.selected.id
  cidr_block              = var.private_subnet_cidrs[count.index]
  availability_zone       = local.private_azs[count.index]
  map_public_ip_on_launch = false

  lifecycle {
    precondition {
      condition     = local.no_public_overlap && local.no_self_overlap
      error_message = "private_subnet_cidrs must not overlap each other or existing public_subnet_ids."
    }
    precondition {
      condition     = alltrue([for s in values(data.aws_subnet.public) : s.vpc_id == data.aws_vpc.selected.id])
      error_message = "All public_subnet_ids must belong to vpc_id."
    }
    precondition {
      condition     = local.cidrs_in_vpc
      error_message = "Each private_subnet_cidrs block must fall inside the selected VPC CIDR."
    }
  }

  tags = {
    Name = "${local.name_prefix}-private-az${count.index + 1}"
  }
}

resource "aws_route_table_association" "private" {
  count = 2

  subnet_id      = aws_subnet.private[count.index].id
  route_table_id = aws_route_table.private.id
}

resource "aws_security_group" "alb" {
  name        = "${local.name_prefix}-alb-sg"
  description = "Internal ALB HTTP ingress restricted to CloudFront VPC Origin private subnets and origin-facing prefix list."
  vpc_id      = data.aws_vpc.selected.id

  ingress {
    description = "HTTP from CloudFront VPC Origin ENIs inside the private ALB subnets"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = var.private_subnet_cidrs
  }

  ingress {
    description     = "HTTP from AWS CloudFront origin-facing managed prefix list"
    from_port       = 80
    to_port         = 80
    protocol        = "tcp"
    prefix_list_ids = [data.aws_ec2_managed_prefix_list.cloudfront_origin_facing.id]
  }

  tags = {
    Name = "${local.name_prefix}-alb-sg"
  }
}

resource "aws_security_group" "ecs" {
  name        = "${local.name_prefix}-ecs-sg"
  description = "ECS Fargate ingress restricted to internal ALB port 8000 only (Redis 6379 is localhost-only)."
  vpc_id      = data.aws_vpc.selected.id

  ingress {
    description     = "FastAPI backend traffic from internal ALB only"
    from_port       = 8000
    to_port         = 8000
    protocol        = "tcp"
    security_groups = [aws_security_group.alb.id]
  }

  egress {
    description = "HTTPS egress for GitHub clone, Bedrock, SageMaker, ECR, and Secrets Manager"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description = "Qdrant Cloud TLS REST/gRPC ports"
    from_port   = 6333
    to_port     = 6334
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  dynamic "egress" {
    for_each = var.enable_redis_ec2 ? [1] : []
    content {
      description     = "Authenticated Redis TCP 6379 strictly to dedicated Redis EC2 security group"
      from_port       = 6379
      to_port         = 6379
      protocol        = "tcp"
      security_groups = [aws_security_group.redis[0].id]
    }
  }

  tags = {
    Name = "${local.name_prefix}-ecs-sg"
  }
}

resource "aws_vpc_security_group_egress_rule" "alb_to_ecs" {
  security_group_id            = aws_security_group.alb.id
  description                  = "Forward HTTP requests from internal ALB to ECS backend port 8000"
  from_port                    = 8000
  to_port                      = 8000
  ip_protocol                  = "tcp"
  referenced_security_group_id = aws_security_group.ecs.id
}
