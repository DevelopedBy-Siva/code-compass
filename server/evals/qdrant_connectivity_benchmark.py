"""Verify the development Qdrant collection and benchmark read-only queries."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models


SERVER_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_COLLECTION = (
    "code_compass_eval_qwen3_embedding_0_6b_last_token_cache_v2"
)
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from src.config import Settings


def percentile(values: list[float], percentile_value: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * percentile_value / 100
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def exception_summary(exc: Exception) -> dict[str, Any]:
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    result = {
        "type": type(exc).__name__,
        "status_code": status_code,
    }
    if isinstance(exc, AttributeError):
        result["attribute"] = getattr(exc, "name", None)
        result["object_type"] = type(getattr(exc, "obj", None)).__name__
    return result


def vector_configuration(collection: Any) -> tuple[int, models.Distance]:
    vectors = collection.config.params.vectors
    if isinstance(vectors, dict):
        if len(vectors) != 1:
            raise RuntimeError("Expected one unnamed vector configuration")
        vector_name, vectors = next(iter(vectors.items()))
        if vector_name:
            raise RuntimeError("Named vectors are not supported by this probe")
    size = getattr(vectors, "size", None)
    distance = getattr(vectors, "distance", None)
    if not isinstance(size, int) or size <= 0 or distance is None:
        raise RuntimeError("Could not read the evaluation vector configuration")
    return size, distance


def run_disposable_probe(
    client: QdrantClient,
    vector_size: int,
    distance: models.Distance,
    *,
    authorized: bool = False,
) -> dict[str, Any]:
    if not authorized:
        raise PermissionError(
            "Disposable collection writes require --allow-disposable-write"
        )
    collection_name = f"cc_dev_probe_{uuid4().hex}"
    vector = [1.0] + [0.0] * (vector_size - 1)
    created = False
    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=distance),
        )
        created = True
        client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=1,
                    vector=vector,
                    payload={"probe_marker": "qdrant-connectivity"},
                )
            ],
            wait=True,
        )
        response = client.query_points(
            collection_name=collection_name,
            query=vector,
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        success = (
            len(response.points) == 1
            and response.points[0].payload.get("probe_marker")
            == "qdrant-connectivity"
        )
        if not success:
            raise RuntimeError("Disposable collection query returned no probe point")
        return {"create": True, "upsert": True, "query": True}
    finally:
        if created:
            client.delete_collection(collection_name=collection_name)


def benchmark_read_queries(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    warmups: int,
    iterations: int,
) -> dict[str, Any]:
    query = np.zeros(vector_size, dtype=np.float32)
    query[0] = 1.0
    latencies_ms: list[float] = []
    errors: list[dict[str, Any]] = []

    for index in range(warmups + iterations):
        started = time.perf_counter()
        try:
            client.query_points(
                collection_name=collection_name,
                query=query.tolist(),
                limit=8,
                with_payload=False,
                with_vectors=False,
            )
        except Exception as exc:
            if index >= warmups:
                errors.append(exception_summary(exc))
            else:
                raise
        else:
            if index >= warmups:
                latencies_ms.append((time.perf_counter() - started) * 1000)

    elapsed_seconds = sum(latencies_ms) / 1000
    return {
        "warmup_iterations": warmups,
        "measured_iterations": iterations,
        "success_count": len(latencies_ms),
        "error_count": len(errors),
        "errors": errors,
        "latency_ms": {
            "min": round(min(latencies_ms), 3) if latencies_ms else None,
            "mean": round(statistics.fmean(latencies_ms), 3) if latencies_ms else None,
            "p50": round(percentile(latencies_ms, 50), 3) if latencies_ms else None,
            "p95": round(percentile(latencies_ms, 95), 3) if latencies_ms else None,
            "p99": round(percentile(latencies_ms, 99), 3) if latencies_ms else None,
            "max": round(max(latencies_ms), 3) if latencies_ms else None,
        },
        "throughput_per_second": (
            round(len(latencies_ms) / elapsed_seconds, 3)
            if elapsed_seconds > 0
            else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--allow-disposable-write",
        action="store_true",
        help="Authorize creating, writing to, querying, and deleting a disposable collection",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("qdrant_connectivity_benchmark.json"),
    )
    args = parser.parse_args()
    if args.warmups < 0 or args.iterations < 1:
        parser.error("--warmups must be non-negative and --iterations must be positive")

    load_dotenv(SERVER_ROOT / ".env")
    eval_collection = os.getenv(
        "QDRANT_EVAL_COLLECTION", DEFAULT_EVAL_COLLECTION
    ).strip()
    config_presence = {
        "QDRANT_URL": bool(os.getenv("QDRANT_URL", "").strip()),
        "QDRANT_API_KEY": bool(os.getenv("QDRANT_API_KEY", "").strip()),
        "QDRANT_EVAL_COLLECTION": bool(eval_collection),
    }
    result: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "failed",
        "config_presence": config_presence,
        "server": {},
        "collection": {},
        "disposable_probe": {},
        "read_query_benchmark": {},
        "error": None,
    }

    client = None
    try:
        if not all(config_presence.values()):
            raise RuntimeError("Required Qdrant configuration is missing")

        # Do not resolve an optional AWS Secrets Manager reference in this
        # manual development probe; require the direct local API key above.
        settings = Settings.from_env(require_external_services=False)
        if not settings.qdrant_url or not settings.qdrant_api_key:
            raise RuntimeError("Qdrant URL and direct API key are required")
        if eval_collection == settings.qdrant_collection:
            raise RuntimeError(
                "The evaluation collection must differ from QDRANT_COLLECTION"
            )

        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=settings.qdrant_timeout_seconds,
        )
        collections = client.get_collections()
        result["server"]["connectivity"] = "ok"
        result["server"]["collection_count"] = len(collections.collections)
        try:
            info = client.info()
            result["server"]["version"] = getattr(info, "version", None)
        except Exception as exc:
            result["server"]["version_error"] = exception_summary(exc)

        collection = client.get_collection(collection_name=eval_collection)
        vector_size, distance = vector_configuration(collection)
        result["collection"] = {
            "name": eval_collection,
            "exists": True,
            "status": str(getattr(collection.status, "value", collection.status)),
            "vector_size": vector_size,
            "distance": str(getattr(distance, "value", distance)),
            "points_count": getattr(collection, "points_count", None),
            "vectors_count": getattr(collection, "vectors_count", None),
        }
        if args.allow_disposable_write:
            result["disposable_probe"] = run_disposable_probe(
                client,
                vector_size,
                distance,
                authorized=True,
            )
        else:
            result["disposable_probe"] = {
                "status": "skipped",
                "reason": "explicit_authorization_not_provided",
            }
        result["read_query_benchmark"] = benchmark_read_queries(
            client,
            eval_collection,
            vector_size,
            args.warmups,
            args.iterations,
        )
        result["status"] = (
            "ok"
            if result["read_query_benchmark"]["error_count"] == 0
            else "completed_with_query_errors"
        )
    except Exception as exc:
        result["error"] = exception_summary(exc)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception as exc:
                result["client_close_error"] = exception_summary(exc)
                if result["status"] == "ok":
                    result["status"] = "completed_with_cleanup_error"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
