import json
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import boto3


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if value < 1:
        raise RuntimeError(f"{name} must be greater than zero")
    return value


def _positive_float(name: str, default: float) -> float:
    raw_value = os.getenv(name, str(default))
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero")
    return value


def _secret_value(secret_arn: str, region: str) -> str:
    response = boto3.client("secretsmanager", region_name=region).get_secret_value(
        SecretId=secret_arn
    )
    value = response.get("SecretString", "")
    if not value:
        raise RuntimeError(f"Secret {secret_arn!r} does not contain SecretString")

    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return value
    if isinstance(payload, dict):
        for key in (
            "api_key",
            "QDRANT_API_KEY",
            "redis_url",
            "REDIS_URL",
            "proxy_shared_secret",
            "PROXY_SHARED_SECRET",
            "secret",
            "value",
        ):
            if payload.get(key):
                return str(payload[key])
    raise RuntimeError(
        f"Secret {secret_arn!r} must be a plain string or contain a supported secret key"
    )


@dataclass(frozen=True)
class Settings:
    app_env: str
    aws_region: str
    bedrock_model_id: str
    cors_origins: tuple[str, ...]
    embedding_model_id: str
    inference_mode: str
    log_level: str
    qdrant_api_key: Optional[str]
    qdrant_collection: str
    qdrant_timeout_seconds: int
    qdrant_upsert_batch_size: int
    qdrant_url: str
    repo_cache_dir: str
    rerank_batch_size: int
    reranker_logits_mode: str
    reranker_model_id: str
    sagemaker_endpoint_name: Optional[str]
    session_ttl_minutes: int
    bedrock_region: Optional[str] = None
    embedding_batch_size: int = 8
    enable_profiling: bool = False
    inference_service_url: Optional[str] = None
    max_concurrent_index_jobs: int = 2
    proxy_shared_secret: Optional[str] = None
    redis_connect_timeout_seconds: float = 1.0
    redis_job_ttl_seconds: int = 3600
    redis_key_prefix: str = "cc:v2"
    redis_max_connections: int = 16
    redis_max_value_bytes: int = 1_048_576
    redis_operation_timeout_seconds: float = 1.0
    redis_query_embedding_ttl_seconds: int = 86400
    redis_repo_metadata_ttl_seconds: int = 3600
    redis_retrieval_ttl_seconds: int = 1800
    redis_session_ttl_seconds: int = 3600
    redis_session_max_lifetime_seconds: int = 86400
    conversation_max_turns: int = 10
    conversation_max_chars: int = 24000
    redis_ssl_ca_certs: Optional[str] = None
    redis_url: Optional[str] = None
    s3_index_artifacts_enabled: bool = False
    s3_index_bucket: Optional[str] = None
    s3_index_prefix: str = "index-artifacts"
    s3_endpoint_url: Optional[str] = None
    s3_timeout_seconds: float = 10.0
    s3_max_artifact_bytes: int = 134_217_728
    local_index_max_bytes: int = 1_073_741_824
    local_index_max_repos: int = 16
    max_concurrent_hydrations: int = 2
    qdrant_retain_generations: int = 2
    qdrant_auto_cleanup_enabled: bool = False
    qdrant_max_collection_points: int = 180_000
    ecs_scale_in_protection_enabled: bool = False

    @classmethod
    def from_env(cls, *, require_external_services: bool = True) -> "Settings":
        app_env = os.getenv("APP_ENV", "local").strip().lower()
        region = os.getenv(
            "AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "us-east-1")
        ).strip()
        qdrant_url = os.getenv("QDRANT_URL", "").strip()
        if require_external_services and not qdrant_url:
            raise RuntimeError("QDRANT_URL is required")

        inference_mode = os.getenv("INFERENCE_MODE", "local").strip().lower()
        if inference_mode not in {"local", "sagemaker", "http"}:
            raise RuntimeError("INFERENCE_MODE must be 'local', 'sagemaker', or 'http'")
        sagemaker_endpoint_name = (
            os.getenv("SAGEMAKER_INFERENCE_ENDPOINT_NAME", "").strip() or None
        )
        inference_service_url = (
            os.getenv("INFERENCE_SERVICE_URL", "").strip() or None
        )
        if (
            require_external_services
            and inference_mode == "sagemaker"
            and not sagemaker_endpoint_name
        ):
            raise RuntimeError(
                "SAGEMAKER_INFERENCE_ENDPOINT_NAME is required when "
                "INFERENCE_MODE=sagemaker"
            )
        if require_external_services and inference_mode == "http":
            if not inference_service_url:
                raise RuntimeError(
                    "INFERENCE_SERVICE_URL is required when INFERENCE_MODE=http"
                )
            if not inference_service_url.startswith(("http://", "https://")):
                raise RuntimeError(
                    "INFERENCE_SERVICE_URL must start with http:// or https://"
                )

        api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
        secret_arn = os.getenv("QDRANT_API_KEY_SECRET_ARN", "").strip()
        if not api_key and secret_arn and require_external_services:
            api_key = _secret_value(secret_arn, region)

        redis_url = os.getenv("REDIS_URL", "").strip() or None
        redis_secret_arn = os.getenv("REDIS_URL_SECRET_ARN", "").strip()
        if not redis_url and redis_secret_arn and require_external_services:
            redis_url = _secret_value(redis_secret_arn, region).strip() or None

        proxy_shared_secret = os.getenv("PROXY_SHARED_SECRET", "").strip() or None
        proxy_secret_arn = os.getenv("PROXY_SHARED_SECRET_ARN", "").strip()
        if not proxy_shared_secret and proxy_secret_arn and require_external_services:
            proxy_shared_secret = _secret_value(proxy_secret_arn, region).strip() or None

        if (
            require_external_services
            and app_env == "production"
            and inference_mode == "sagemaker"
            and not proxy_shared_secret
        ):
            raise RuntimeError(
                "PROXY_SHARED_SECRET is required in production when INFERENCE_MODE=sagemaker"
            )

        origins = tuple(
            origin.strip()
            for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
            if origin.strip()
        )
        if not origins:
            raise RuntimeError("CORS_ORIGINS must contain at least one origin")

        s3_index_bucket = os.getenv("S3_INDEX_BUCKET", "").strip() or None
        s3_index_artifacts_enabled = _bool_env(
            "S3_INDEX_ARTIFACTS_ENABLED",
            default=False,
        )
        s3_endpoint_url = os.getenv("S3_ENDPOINT_URL", "").strip() or None
        if s3_endpoint_url and not s3_endpoint_url.startswith(("http://", "https://")):
            raise RuntimeError("S3_ENDPOINT_URL must start with http:// or https://")

        return cls(
            app_env=app_env,
            aws_region=region,
            bedrock_model_id=os.getenv(
                "BEDROCK_MODEL_ID", "qwen.qwen3-coder-next"
            ).strip(),
            bedrock_region=os.getenv("BEDROCK_REGION", "").strip() or region,
            cors_origins=origins,
            embedding_batch_size=_positive_int("QWEN_EMBEDDING_BATCH_SIZE", 8),
            embedding_model_id=os.getenv(
                "EMBEDDING_MODEL_ID", "Qwen/Qwen3-Embedding-0.6B"
            ).strip(),
            inference_mode=inference_mode,
            inference_service_url=inference_service_url,
            enable_profiling=os.getenv("ENABLE_PROFILING", "false").strip().lower()
            in {"1", "true", "yes", "on"},
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            qdrant_api_key=api_key,
            qdrant_collection=os.getenv(
                "QDRANT_COLLECTION",
                "code_compass_qwen3_embedding_0_6b_last_token_cache_v2",
            ).strip(),
            qdrant_timeout_seconds=_positive_int("QDRANT_TIMEOUT_SECONDS", 60),
            qdrant_upsert_batch_size=_positive_int("QDRANT_UPSERT_BATCH_SIZE", 64),
            qdrant_url=qdrant_url,
            repo_cache_dir=os.getenv("REPO_CACHE_DIR", "/opt/ml/codecompass/repos"),
            rerank_batch_size=_positive_int("RAG_RERANK_BATCH_SIZE", 4),
            reranker_logits_mode=os.getenv(
                "RERANKER_LOGITS_MODE", "full_logits"
            ).strip(),
            reranker_model_id=os.getenv(
                "RERANKER_MODEL_ID", "Qwen/Qwen3-Reranker-0.6B"
            ).strip(),
            sagemaker_endpoint_name=sagemaker_endpoint_name,
            session_ttl_minutes=_positive_int("SESSION_TTL_MINUTES", 120),
            max_concurrent_index_jobs=_positive_int("MAX_CONCURRENT_INDEX_JOBS", 2),
            proxy_shared_secret=proxy_shared_secret,
            redis_connect_timeout_seconds=_positive_float(
                "REDIS_CONNECT_TIMEOUT_SECONDS", 1.0
            ),
            redis_job_ttl_seconds=_positive_int("REDIS_JOB_TTL_SECONDS", 3600),
            redis_key_prefix=(
                os.getenv("REDIS_KEY_PREFIX", "cc:v2").strip() or "cc:v2"
            ),
            redis_max_connections=_positive_int("REDIS_MAX_CONNECTIONS", 16),
            redis_max_value_bytes=_positive_int("REDIS_MAX_VALUE_BYTES", 1_048_576),
            redis_operation_timeout_seconds=_positive_float(
                "REDIS_OPERATION_TIMEOUT_SECONDS", 1.0
            ),
            redis_query_embedding_ttl_seconds=_positive_int(
                "REDIS_QUERY_EMBEDDING_TTL_SECONDS", 86400
            ),
            redis_repo_metadata_ttl_seconds=_positive_int(
                "REDIS_REPO_METADATA_TTL_SECONDS", 3600
            ),
            redis_retrieval_ttl_seconds=_positive_int(
                "REDIS_RETRIEVAL_TTL_SECONDS", 1800
            ),
            redis_session_ttl_seconds=_positive_int(
                "REDIS_SESSION_TTL_SECONDS", 3600
            ),
            redis_session_max_lifetime_seconds=_positive_int(
                "REDIS_SESSION_MAX_LIFETIME_SECONDS", 86400
            ),
            conversation_max_turns=_positive_int("CONVERSATION_MAX_TURNS", 10),
            conversation_max_chars=_positive_int("CONVERSATION_MAX_CHARS", 24000),
            redis_ssl_ca_certs=os.getenv("REDIS_SSL_CA_CERTS", "").strip() or None,
            redis_url=redis_url,
            s3_index_artifacts_enabled=s3_index_artifacts_enabled,
            s3_index_bucket=s3_index_bucket,
            s3_index_prefix=(
                os.getenv("S3_INDEX_PREFIX", "index-artifacts").strip().strip("/")
                or "index-artifacts"
            ),
            s3_endpoint_url=s3_endpoint_url,
            s3_timeout_seconds=_positive_float("S3_TIMEOUT_SECONDS", 10.0),
            s3_max_artifact_bytes=_positive_int("S3_MAX_ARTIFACT_BYTES", 134_217_728),
            local_index_max_bytes=_positive_int("LOCAL_INDEX_MAX_BYTES", 1_073_741_824),
            local_index_max_repos=_positive_int("LOCAL_INDEX_MAX_REPOS", 16),
            max_concurrent_hydrations=_positive_int("MAX_CONCURRENT_HYDRATIONS", 2),
            qdrant_retain_generations=_positive_int("QDRANT_RETAIN_GENERATIONS", 2),
            qdrant_auto_cleanup_enabled=_bool_env(
                "QDRANT_AUTO_CLEANUP_ENABLED",
                default=False,
            ),
            qdrant_max_collection_points=_positive_int(
                "QDRANT_MAX_COLLECTION_POINTS", 180_000
            ),
            ecs_scale_in_protection_enabled=_bool_env(
                "ECS_SCALE_IN_PROTECTION_ENABLED",
                default=False,
            ),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
