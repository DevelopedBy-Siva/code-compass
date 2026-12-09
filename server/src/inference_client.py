import io
import json
import os
import random
import time
from typing import Callable, List, Optional

import boto3
import httpx
import numpy as np
from botocore.config import Config as BotoConfig


class _HttpEndpointRuntime:
    """Minimal SageMaker-compatible HTTP transport for local/split-process GPU inference."""

    def __init__(self, endpoint_url: str, *, timeout_seconds: float = 180.0):
        base = endpoint_url.rstrip("/")
        self.invocations_url = (
            base if base.endswith("/invocations") else f"{base}/invocations"
        )
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds, connect=10.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    def invoke_endpoint(
        self,
        *,
        EndpointName: str,
        ContentType: str,
        Accept: str,
        Body: bytes,
    ) -> dict:
        headers = {"Content-Type": ContentType, "Accept": Accept}
        shared_secret = os.getenv("INFERENCE_SHARED_SECRET", "").strip()
        if shared_secret:
            headers["X-Inference-Token"] = shared_secret
        response = self._client.post(
            self.invocations_url,
            content=Body,
            headers=headers,
        )
        if response.status_code >= 400:
            err = RuntimeError(
                f"Inference endpoint returned HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )
            err.status_code = response.status_code
            raise err
        return {"Body": io.BytesIO(response.content)}

    def close(self) -> None:
        self._client.close()


class SageMakerInferenceClient:
    """CPU-side client for the private SageMaker or local HTTP inference endpoint."""

    MAX_REQUEST_BYTES = 5_000_000
    MAX_RETRYABLE_ATTEMPTS = 5
    # Both Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B truncate at 8,192 tokens,
    # so clamping texts above 200,000 characters avoids HTTP 413 rejections on
    # dense/minified chunks without discarding tokens the models could process.
    MAX_TEXT_CHARS = 200_000

    def __init__(
        self,
        endpoint_name: Optional[str] = None,
        region: Optional[str] = None,
        *,
        endpoint_url: Optional[str] = None,
        runtime_client=None,
        embedding_batch_size: Optional[int] = None,
        rerank_batch_size: Optional[int] = None,
    ):
        if not endpoint_url and not endpoint_name:
            raise ValueError("A SageMaker inference endpoint name is required")
        self.endpoint_name = endpoint_name or "local-http-inference"
        self.endpoint_url = endpoint_url
        default_embed_batch = max(1, int(os.getenv("QWEN_EMBEDDING_BATCH_SIZE", "8")))
        default_rerank_batch = max(1, min(32, int(os.getenv("REMOTE_RERANK_BATCH_SIZE", "16"))))
        self.embedding_batch_size = max(
            1,
            embedding_batch_size if embedding_batch_size is not None else default_embed_batch,
        )
        self.rerank_batch_size = max(
            1,
            rerank_batch_size if rerank_batch_size is not None else default_rerank_batch,
        )
        self._owns_runtime_client = False
        if runtime_client is not None:
            self.runtime_client = runtime_client
        elif endpoint_url:
            self.runtime_client = _HttpEndpointRuntime(endpoint_url)
            self._owns_runtime_client = True
        else:
            self.runtime_client = boto3.client(
                "sagemaker-runtime",
                region_name=region,
                config=BotoConfig(
                    connect_timeout=10,
                    read_timeout=180,
                    max_pool_connections=16,
                    retries={"max_attempts": 2, "mode": "standard"},
                ),
            )
        self.embedding_dim: Optional[int] = None
        self.last_profile = {}

    def close(self) -> None:
        if self._owns_runtime_client:
            close = getattr(self.runtime_client, "close", None)
            if close:
                close()

    def get_embedding_dim(self) -> int:
        if self.embedding_dim is None:
            result = self._invoke("metadata", {})
            try:
                embedding_dim = int(result["embedding_dim"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Inference endpoint returned invalid embedding metadata"
                ) from exc
            if embedding_dim < 1:
                raise RuntimeError(
                    "Inference endpoint returned a non-positive embedding dimension"
                )
            self.embedding_dim = embedding_dim
        return self.embedding_dim

    def _clamp_text(self, text: str) -> str:
        if len(text) <= self.MAX_TEXT_CHARS:
            return text
        stripped = text.strip()
        return stripped[: self.MAX_TEXT_CHARS] if stripped else text[: self.MAX_TEXT_CHARS]

    def embed_text(self, text: str) -> np.ndarray:
        result = self._invoke("embed_text", {"text": self._clamp_text(text)})
        return self._embedding_array(result, expected_count=1)[0]

    def embed_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        if not texts:
            return np.array([], dtype="float32")

        effective_batch_size = max(1, batch_size or self.embedding_batch_size)
        clamped_texts = [self._clamp_text(text) for text in texts]
        embeddings = []
        profiles = []
        started_at = time.perf_counter()
        total = len(clamped_texts)
        for batch in self._iter_text_batches(
            "embed_batch",
            "texts",
            clamped_texts,
            effective_batch_size,
            {},
        ):
            result = self._invoke("embed_batch", {"texts": batch})
            embeddings.append(
                self._embedding_array(result, expected_count=len(batch))
            )
            if isinstance(result.get("profile"), dict):
                profiles.append(result["profile"])
            completed = sum(len(item) for item in embeddings)
            if progress_callback:
                progress_callback(completed, total)

        self.last_profile = {
            "device": "remote",
            "chunks": total,
            "total_seconds": time.perf_counter() - started_at,
            "remote_batches": len(embeddings),
            "remote_profiles": profiles,
        }
        return np.vstack(embeddings).astype("float32")

    def score_relevance_batch(self, query: str, documents: List[str]) -> List[float]:
        scores = []
        clamped_query = query[:4_000] if len(query) > 4_000 else query
        clamped_docs = [self._clamp_text(doc) for doc in documents]
        for batch in self._iter_text_batches(
            "score_relevance_batch",
            "documents",
            clamped_docs,
            self.rerank_batch_size,
            {"query": clamped_query},
        ):
            result = self._invoke(
                "score_relevance_batch",
                {"query": clamped_query, "documents": batch},
            )
            batch_scores = result.get("scores")
            if (
                not isinstance(batch_scores, list)
                or len(batch_scores) != len(batch)
            ):
                raise RuntimeError(
                    "Inference endpoint returned an invalid reranking response"
                )
            try:
                scores.extend(float(score) for score in batch_scores)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Inference endpoint returned a non-numeric reranking score"
                ) from exc
        if not np.all(np.isfinite(scores)):
            raise RuntimeError("Inference endpoint returned a non-finite reranking score")
        if any(score < 0.0 or score > 1.0 for score in scores):
            raise RuntimeError("Inference endpoint returned an out-of-range reranking score")
        return scores

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code in {429, 502, 503, 504}:
            return True
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            meta_status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            err_code = response.get("Error", {}).get("Code", "")
            if meta_status in {429, 502, 503, 504} or err_code in {
                "ServiceUnavailable",
                "ModelNotReadyException",
                "ThrottlingException",
            }:
                return True
        if isinstance(exc, (httpx.ConnectError, httpx.ReadTimeout, httpx.PoolTimeout)):
            return True
        return False

    def _invoke(self, action: str, payload: dict) -> dict:
        body = self._encode_request(action, payload)
        last_exc: Optional[Exception] = None
        for attempt in range(self.MAX_RETRYABLE_ATTEMPTS):
            try:
                response = self.runtime_client.invoke_endpoint(
                    EndpointName=self.endpoint_name,
                    ContentType="application/json",
                    Accept="application/json",
                    Body=body,
                )
                break
            except Exception as exc:
                last_exc = exc
                if (
                    attempt + 1 >= self.MAX_RETRYABLE_ATTEMPTS
                    or not self._is_retryable_error(exc)
                ):
                    raise
                delay = min(1.0, 0.05 * (2**attempt)) + random.uniform(0.0, 0.05)
                time.sleep(delay)
        else:  # pragma: no cover
            assert last_exc is not None
            raise last_exc

        raw_body = response["Body"].read()
        try:
            result = json.loads(raw_body)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "Inference endpoint returned invalid JSON"
            ) from exc
        if not isinstance(result, dict):
            raise RuntimeError("Inference endpoint response must be a JSON object")
        return result

    def _iter_text_batches(
        self,
        action: str,
        field: str,
        values: List[str],
        max_count: int,
        fixed_payload: dict,
    ):
        batch = []
        for value in values:
            if len(batch) >= max_count:
                yield batch
                batch = []

            candidate = [*batch, value]
            try:
                self._encode_request(
                    action,
                    {**fixed_payload, field: candidate},
                )
            except ValueError:
                if not batch:
                    raise
                yield batch
                batch = [value]
                self._encode_request(action, {**fixed_payload, field: batch})
            else:
                batch = candidate
        if batch:
            yield batch

    def _encode_request(self, action: str, payload: dict) -> bytes:
        body = json.dumps(
            {"action": action, "payload": payload},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(body) > self.MAX_REQUEST_BYTES:
            raise ValueError(
                f"Inference request exceeds the {self.MAX_REQUEST_BYTES}-byte limit"
            )
        return body

    def _embedding_array(self, result: dict, expected_count: int) -> np.ndarray:
        raw_embeddings = result.get("embedding")
        if raw_embeddings is None:
            raw_embeddings = result.get("embeddings")
        try:
            embeddings = np.asarray(raw_embeddings, dtype="float32")
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "Inference endpoint returned invalid embeddings"
            ) from exc
        if embeddings.ndim == 1 and expected_count == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.ndim != 2 or embeddings.shape[0] != expected_count:
            raise RuntimeError(
                "Inference endpoint returned an unexpected embedding shape"
            )
        if embeddings.shape[1] < 1 or not np.all(np.isfinite(embeddings)):
            raise RuntimeError("Inference endpoint returned invalid embedding values")
        if self.embedding_dim is not None and embeddings.shape[1] != self.embedding_dim:
            raise RuntimeError(
                "Inference endpoint embedding dimension does not match its metadata"
            )
        return embeddings
