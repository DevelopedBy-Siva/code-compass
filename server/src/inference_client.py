import json
import time
from typing import Callable, List, Optional

import boto3
import numpy as np
from botocore.config import Config as BotoConfig


class SageMakerInferenceClient:
    """CPU-side client for the private SageMaker embedding/reranking endpoint."""

    MAX_REQUEST_BYTES = 5_000_000

    def __init__(
        self,
        endpoint_name: str,
        region: str,
        *,
        runtime_client=None,
        embedding_batch_size: int = 8,
        rerank_batch_size: int = 16,
    ):
        if not endpoint_name:
            raise ValueError("A SageMaker inference endpoint name is required")
        self.endpoint_name = endpoint_name
        self.embedding_batch_size = max(1, embedding_batch_size)
        self.rerank_batch_size = max(1, rerank_batch_size)
        self.runtime_client = runtime_client or boto3.client(
            "sagemaker-runtime",
            region_name=region,
            config=BotoConfig(
                connect_timeout=10,
                read_timeout=180,
                max_pool_connections=4,
                retries={"max_attempts": 2, "mode": "standard"},
            ),
        )
        self.embedding_dim: Optional[int] = None
        self.last_profile = {}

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

    def embed_text(self, text: str) -> np.ndarray:
        result = self._invoke("embed_text", {"text": text})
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
        embeddings = []
        profiles = []
        started_at = time.perf_counter()
        total = len(texts)
        for batch in self._iter_text_batches(
            "embed_batch",
            "texts",
            texts,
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
        for batch in self._iter_text_batches(
            "score_relevance_batch",
            "documents",
            documents,
            self.rerank_batch_size,
            {"query": query},
        ):
            result = self._invoke(
                "score_relevance_batch",
                {"query": query, "documents": batch},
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

    def _invoke(self, action: str, payload: dict) -> dict:
        body = self._encode_request(action, payload)
        response = self.runtime_client.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=body,
        )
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
