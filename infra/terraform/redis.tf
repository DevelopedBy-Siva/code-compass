data "aws_ssm_parameter" "al2023_arm64" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64"
}

resource "aws_security_group" "redis" {
  count = var.enable_redis_ec2 ? 1 : 0

  name        = "${local.name_prefix}-redis-sg"
  description = "Dedicated Redis EC2 ingress restricted strictly to ECS backend SG on port 6379."
  vpc_id      = data.aws_vpc.selected.id

  egress {
    description = "HTTPS egress for package install, ECR Public image pull, Secrets Manager, and SSM"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "${local.name_prefix}-redis-sg"
  }
}

resource "aws_vpc_security_group_ingress_rule" "redis_from_ecs" {
  count = var.enable_redis_ec2 ? 1 : 0

  security_group_id            = aws_security_group.redis[0].id
  description                  = "Authenticated Redis traffic from ECS Fargate tasks only"
  from_port                    = 6379
  to_port                      = 6379
  ip_protocol                  = "tcp"
  referenced_security_group_id = aws_security_group.ecs.id
}

resource "aws_iam_role" "redis" {
  count = var.enable_redis_ec2 ? 1 : 0

  name = "${local.name_prefix}-redis-ec2-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "redis_ssm" {
  count = var.enable_redis_ec2 ? 1 : 0

  role       = aws_iam_role.redis[0].name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy" "redis_secret_read" {
  count = var.enable_redis_ec2 ? 1 : 0

  name = "ReadRedisUrlSecretOnly"
  role = aws_iam_role.redis[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["secretsmanager:GetSecretValue"]
      Resource = [aws_secretsmanager_secret.redis_url.arn]
    }]
  })
}

resource "aws_iam_instance_profile" "redis" {
  count = var.enable_redis_ec2 ? 1 : 0

  name = "${local.name_prefix}-redis-ec2-profile"
  role = aws_iam_role.redis[0].name
}

resource "aws_instance" "redis" {
  count = var.enable_redis_ec2 ? 1 : 0

  ami                         = data.aws_ssm_parameter.al2023_arm64.value
  instance_type               = var.redis_ec2_instance_type
  subnet_id                   = var.public_subnet_ids[0]
  vpc_security_group_ids      = [aws_security_group.redis[0].id]
  associate_public_ip_address = true
  iam_instance_profile        = aws_iam_instance_profile.redis[0].name

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.redis_ec2_root_volume_size_gb
    encrypted             = true
    delete_on_termination = true
  }

  user_data_base64 = base64encode(<<-EOF
    #!/usr/bin/env bash
    set -euo pipefail

    dnf install -y docker
    systemctl enable --now docker

    cat <<'SCRIPT' > /usr/local/bin/start-code-compass-redis.sh
    #!/usr/bin/env bash
    set -euo pipefail

    SECRET_ARN="${aws_secretsmanager_secret.redis_url.arn}"
    AWS_REGION="${var.aws_region}"
    REDIS_IMAGE="${var.redis_ec2_image_uri}"
    ENV_FILE="/run/code-compass-redis.env"

    IMDS_TOKEN="$(curl -sS -X PUT -H "X-aws-ec2-metadata-token-ttl-seconds: 60" http://169.254.169.254/latest/api/token)"
    PRIVATE_IP="$(curl -sS -H "X-aws-ec2-metadata-token: $${IMDS_TOKEN}" http://169.254.169.254/latest/meta-data/local-ipv4)"

    SECRET_STRING="$(aws secretsmanager get-secret-value --region "$AWS_REGION" --secret-id "$SECRET_ARN" --query SecretString --output text 2>/dev/null || true)"
    if [ -z "$SECRET_STRING" ] || [ "$SECRET_STRING" = "None" ]; then
      echo "Waiting for Secrets Manager secret $SECRET_ARN to be populated..." >&2
      exit 1
    fi

    umask 077
    REDIS_SECRET_STRING="$SECRET_STRING" python3 - "$ENV_FILE" <<'PY'
    import os
    import sys
    from urllib.parse import urlsplit

    raw_url = os.environ.get("REDIS_SECRET_STRING", "").strip()
    env_path = sys.argv[1]
    parsed = urlsplit(raw_url)
    password = parsed.password or ""
    if parsed.scheme != "redis" or not password:
        raise SystemExit("REDIS_URL must be redis://:<password>@<private-ip>:6379/0")
    with open(env_path, "w", encoding="utf-8") as fh:
        fh.write(f"REDIS_PASSWORD={password}\n")
        fh.write(f"REDISCLI_AUTH={password}\n")
    PY
    unset SECRET_STRING
    chmod 600 "$ENV_FILE"

    docker rm -f code-compass-redis >/dev/null 2>&1 || true
    docker pull "$REDIS_IMAGE" >/dev/null

    exec docker run \
      --name code-compass-redis \
      --rm \
      --init \
      --memory 512m \
      --memory-swap 512m \
      --env-file "$ENV_FILE" \
      -p "$${PRIVATE_IP}:6379:6379" \
      --health-cmd 'redis-cli -h 127.0.0.1 -p 6379 ping | grep -q PONG' \
      --health-interval 10s \
      --health-timeout 3s \
      --health-retries 5 \
      --health-start-period 5s \
      "$REDIS_IMAGE" \
      sh -c 'exec redis-server --bind 0.0.0.0 --port 6379 --requirepass "$REDIS_PASSWORD" --maxmemory 256mb --maxmemory-policy allkeys-lru --save "" --appendonly no --protected-mode yes'
    SCRIPT

    chmod 750 /usr/local/bin/start-code-compass-redis.sh

    cat <<'UNIT' > /etc/systemd/system/code-compass-redis.service
    [Unit]
    Description=Code Compass Authenticated Redis Container
    After=network-online.target docker.service
    Wants=network-online.target
    Requires=docker.service

    [Service]
    Type=simple
    ExecStart=/usr/local/bin/start-code-compass-redis.sh
    ExecStop=/usr/bin/docker stop -t 10 code-compass-redis
    Restart=always
    RestartSec=10

    [Install]
    WantedBy=multi-user.target
    UNIT

    systemctl daemon-reload
    systemctl enable --now code-compass-redis.service
  EOF
  )

  tags = {
    Name = "${local.name_prefix}-redis"
  }
}
