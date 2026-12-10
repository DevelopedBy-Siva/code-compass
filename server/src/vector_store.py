import os
import statistics
import time
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple
from uuid import NAMESPACE_URL, uuid4, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from src.app_logging import get_logger, profiling_enabled
from src.performance import (
    profile_increment,
    profile_observe,
    profile_sample,
    profile_span,
)


startup_logger = get_logger("startup")


class QdrantVectorStore:
    def __init__(
        self,
        embedding_dim: int,
        client: Optional[QdrantClient] = None,
        collection_name: Optional[str] = None,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        upsert_batch_size: Optional[int] = None,
        enable_profiling: Optional[bool] = None,
        read_only: bool = False,
    ):
        self.embedding_dim = int(embedding_dim)
        # Keep the model size and pooling strategy in the collection name.
        # Vectors from another model or pooling strategy are incompatible.
        self.collection_name = collection_name or os.getenv(
            "QDRANT_COLLECTION",
            "code_compass_qwen3_embedding_0_6b_last_token_cache_v2",
        )
        self.upsert_batch_size = max(
            1, upsert_batch_size or int(os.getenv("QDRANT_UPSERT_BATCH_SIZE", "64"))
        )
        self.timeout_seconds = max(
            1, timeout_seconds or int(os.getenv("QDRANT_TIMEOUT_SECONDS", "60"))
        )
        self.enable_profiling = (
            profiling_enabled() if enable_profiling is None else enable_profiling
        )
        self.read_only = read_only

        if client is None:
            self.url = (url if url is not None else os.getenv("QDRANT_URL", "")).strip()
            if not self.url:
                raise RuntimeError(
                    "QDRANT_URL is required. Set it to your Qdrant cluster endpoint."
                )
            api_key = api_key or os.getenv("QDRANT_API_KEY", "").strip() or None
            self.client = QdrantClient(
                url=self.url,
                api_key=api_key,
                timeout=self.timeout_seconds,
            )
        else:
            # Dependency injection keeps unit tests independent of cloud
            # credentials while exercising the same Qdrant operations.
            self.url = None
            self.client = client

        self._collection_ready = False
        self._ensure_collection()
        startup_logger.info("Qdrant connected")

    def _ensure_collection(self) -> bool:
        if self.client.collection_exists(collection_name=self.collection_name):
            collection = self.client.get_collection(
                collection_name=self.collection_name,
            )
            self._validate_collection_dimension(collection)
            if not self.read_only:
                self._ensure_repository_payload_index(collection)
            self._collection_ready = True
            return True

        if self.read_only:
            raise RuntimeError(
                f"Qdrant collection {self.collection_name!r} does not exist in read-only mode"
            )

        # The evaluation runner asks for a cached-vector count before loading
        # the embedding model. At that point its dimension is intentionally 0;
        # report an empty store and let the fully initialized RAG system create
        # the collection with the real dimension.
        if self.embedding_dim <= 0:
            self._collection_ready = False
            return False

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.embedding_dim,
                distance=models.Distance.COSINE,
            ),
        )
        collection = self.client.get_collection(
            collection_name=self.collection_name,
        )
        self._ensure_repository_payload_index(collection)
        self._collection_ready = True
        return True

    def _ensure_repository_payload_index(self, collection) -> None:
        payload_schema = getattr(collection, "payload_schema", None) or {}
        required_indexes = {
            "repository_key": models.PayloadSchemaType.KEYWORD,
            "cache_generation": models.PayloadSchemaType.KEYWORD,
            "cache_ready": models.PayloadSchemaType.BOOL,
            "source_revision": models.PayloadSchemaType.KEYWORD,
        }
        for field_name, field_schema in required_indexes.items():
            if field_name in payload_schema:
                continue
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_schema,
                wait=True,
            )

    def _validate_collection_dimension(self, collection) -> None:
        if self.embedding_dim <= 0:
            return
        vector_config = collection.config.params.vectors
        existing_dim = getattr(vector_config, "size", None)
        if existing_dim is None and isinstance(vector_config, dict):
            default_config = vector_config.get("")
            existing_dim = getattr(default_config, "size", None)
        if existing_dim is not None and int(existing_dim) != self.embedding_dim:
            raise RuntimeError(
                f"Qdrant collection {self.collection_name!r} uses vector dimension "
                f"{existing_dim}, but the embedding model produces {self.embedding_dim}. "
                "Use a new QDRANT_COLLECTION name and re-index."
            )

    def _require_collection(self) -> None:
        if self._collection_ready:
            return
        if not self._ensure_collection():
            raise RuntimeError(
                "Cannot create the Qdrant collection without a positive embedding dimension."
            )

    def _require_writable(self) -> None:
        if self.read_only:
            raise RuntimeError("Qdrant vector store is read-only")

    def add_embeddings(self, embeddings: np.ndarray, metadata: List[dict]) -> List[str]:
        self._require_writable()
        if embeddings.size == 0:
            return []

        embeddings = embeddings.astype("float32")
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a one- or two-dimensional array")
        if len(metadata) != embeddings.shape[0]:
            raise ValueError(
                "Embedding and metadata counts differ: "
                f"{embeddings.shape[0]} embeddings for {len(metadata)} metadata rows"
            )
        if self.embedding_dim > 0 and embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension {embeddings.shape[1]} does not match "
                f"the configured dimension {self.embedding_dim}"
            )
        if not np.isfinite(embeddings).all():
            bad_rows = np.where(~np.isfinite(embeddings).all(axis=1))[0][:10].tolist()
            raise ValueError(f"Embeddings contain NaN or Infinity values at rows: {bad_rows}")

        self._require_collection()
        ids: List[str] = []
        for idx, meta in enumerate(metadata):
            repo_key = str(meta.get("repository_key") or "")
            generation = str(meta.get("cache_generation") or "")
            chunk_hash = str(meta.get("chunk_hash") or "")
            if repo_key and generation:
                ids.append(
                    str(
                        uuid5(
                            NAMESPACE_URL,
                            f"{repo_key}:{generation}:{idx}:{chunk_hash}",
                        )
                    )
                )
            else:
                ids.append(str(uuid4()))
        total_points = len(ids)
        request_profiles = []
        upload_started_at = time.perf_counter()

        for start in range(0, total_points, self.upsert_batch_size):
            end = start + self.upsert_batch_size
            batch_ids = ids[start:end]
            batch_embeddings = embeddings[start:end]
            batch_metadata = metadata[start:end]
            points = []

            for point_id, vector, meta in zip(
                batch_ids,
                batch_embeddings,
                batch_metadata,
            ):
                payload = self._sanitize_payload(meta)
                payload["id"] = point_id
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=vector.tolist(),
                        payload=payload,
                    )
                )

            batch_number = (start // self.upsert_batch_size) + 1
            total_batches = (
                total_points + self.upsert_batch_size - 1
            ) // self.upsert_batch_size
            request_started_at = time.perf_counter()
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            request_seconds = time.perf_counter() - request_started_at
            request_profile = {
                "request": batch_number,
                "total_requests": total_batches,
                "points": len(points),
                "seconds": request_seconds,
                "points_per_second": (
                    len(points) / request_seconds if request_seconds else 0.0
                ),
            }
            request_profiles.append(request_profile)
        total_upload_seconds = time.perf_counter() - upload_started_at
        latencies = [item["seconds"] for item in request_profiles]
        points_per_request = [item["points"] for item in request_profiles]
        self.last_upsert_profile = {
            "upsert_calls": len(request_profiles),
            "total_points": total_points,
            "configured_batch_size": self.upsert_batch_size,
            "points_per_request": points_per_request,
            "average_points_per_request": statistics.mean(points_per_request),
            "average_request_seconds": statistics.mean(latencies),
            "total_upload_seconds": total_upload_seconds,
            "insertion_mode": (
                "individual" if max(points_per_request) == 1 else "batched"
            ),
        }
        return ids

    def get_repository_chunks(
        self,
        repository_key: str,
        generation: Optional[str] = None,
        ready_only: bool = True,
    ) -> List[dict]:
        if not self._collection_ready and not self._ensure_collection():
            return []

        target_generation = generation
        if target_generation is None and ready_only:
            summary = self.get_repository_index_summary(repository_key)
            if summary is None:
                return []
            target_generation = summary["cache_generation"]

        chunks = []
        offset = None
        repository_filter = self._repository_filter(
            repository_key,
            generation=target_generation,
            ready_only=ready_only,
        )

        scroll_limit = max(self.upsert_batch_size, 512)
        while True:
            records, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=repository_filter,
                limit=scroll_limit,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = dict(record.payload or {})
                payload["id"] = payload.get("id") or str(record.id)
                payload["content"] = str(payload.get("content") or "")
                payload.setdefault(
                    "searchable_text",
                    self._build_searchable_text(payload),
                )
                chunks.append(payload)

            if next_offset is None:
                break
            offset = next_offset

        return chunks

    def _summarize_generation_payload(
        self,
        repository_key: str,
        payload: dict,
        chunk_count: int,
    ) -> Optional[dict]:
        generation = str(payload.get("cache_generation") or "")
        if not generation or chunk_count <= 0:
            return None
        expected_chunks = int(payload.get("repo_chunk_count") or 0)
        if expected_chunks > 0 and chunk_count != expected_chunks:
            return None
        return {
            "repository_key": repository_key,
            "cache_generation": generation,
            "source_revision": str(payload.get("source_revision") or "") or None,
            "branch": str(payload.get("branch") or "") or None,
            "indexed_at": str(payload.get("indexed_at") or "") or None,
            "activated_at": str(payload.get("activated_at") or payload.get("indexed_at") or "") or None,
            "index_config_signature": str(payload.get("index_config_signature") or "") or None,
            "chunking_config_version": str(payload.get("chunking_config_version") or "") or None,
            "embedding_model_revision": str(payload.get("embedding_model_revision") or "") or None,
            "owner": str(payload.get("owner") or "") or None,
            "repository_name": str(payload.get("repository_name") or "") or None,
            "source_url": str(payload.get("source_url") or "") or None,
            "file_count": int(payload.get("repo_file_count") or 0),
            "chunk_count": int(chunk_count),
            "status": "indexed",
        }

    def list_ready_generations(
        self,
        repository_key: str,
        *,
        source_revision: Optional[str] = None,
        max_scan: int = 12,
    ) -> List[dict]:
        """Discover verified completed generations for repository_key in O(generations) Qdrant calls."""
        if not self._collection_ready and not self._ensure_collection():
            return []

        seen_generations: List[str] = []
        summaries: List[dict] = []
        total_ready_remaining: Optional[int] = None

        for _ in range(max(1, max_scan)):
            scan_filter = self._repository_filter(
                repository_key,
                source_revision=source_revision,
                ready_only=True,
                exclude_generations=seen_generations or None,
            )
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scan_filter,
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
            if not records:
                break
            payload = dict(records[0].payload or {})
            generation = str(payload.get("cache_generation") or "")
            if not generation:
                break
            seen_generations.append(generation)
            gen_filter = self._repository_filter(
                repository_key,
                generation=generation,
                ready_only=True,
            )
            chunk_count = int(
                self.client.count(
                    collection_name=self.collection_name,
                    count_filter=gen_filter,
                    exact=True,
                ).count
            )
            summary = self._summarize_generation_payload(repository_key, payload, chunk_count)
            if summary is not None:
                summaries.append(summary)

            if total_ready_remaining is None:
                total_ready_remaining = int(
                    self.client.count(
                        collection_name=self.collection_name,
                        count_filter=self._repository_filter(
                            repository_key,
                            source_revision=source_revision,
                            ready_only=True,
                        ),
                        exact=True,
                    ).count
                )
            total_ready_remaining -= chunk_count
            if total_ready_remaining <= 0:
                break

        summaries.sort(
            key=lambda item: (
                item.get("indexed_at") or "",
                item.get("activated_at") or "",
                item.get("cache_generation") or "",
            ),
            reverse=True,
        )
        return summaries

    def get_repository_index_summary(
        self,
        repository_key: str,
        *,
        source_revision: Optional[str] = None,
        generation: Optional[str] = None,
    ) -> Optional[dict]:
        """Return authoritative committed index metadata for a repository/commit/generation from Qdrant."""
        if not self._collection_ready and not self._ensure_collection():
            return None
        if generation is not None:
            gen_filter = self._repository_filter(
                repository_key,
                generation=generation,
                source_revision=source_revision,
                ready_only=True,
            )
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=gen_filter,
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
            if not records:
                return None
            payload = dict(records[0].payload or {})
            chunk_count = int(
                self.client.count(
                    collection_name=self.collection_name,
                    count_filter=gen_filter,
                    exact=True,
                ).count
            )
            return self._summarize_generation_payload(repository_key, payload, chunk_count)

        if source_revision:
            try:
                commit_matches = self.list_ready_generations(
                    repository_key,
                    source_revision=source_revision,
                )
            except Exception as exc:
                # Read-only strict-mode collections may lack source_revision payload index
                # prior to writable ECS startup; fall back to repository scan + Python match.
                if "source_revision" not in str(exc):
                    raise
                commit_matches = [
                    item
                    for item in self.list_ready_generations(repository_key)
                    if (item.get("source_revision") or "").lower()
                    == source_revision.lower()
                ]
            if commit_matches:
                return commit_matches[0]

        all_ready = self.list_ready_generations(repository_key)
        return all_ready[0] if all_ready else None

    def get_vectors_by_ids(self, point_ids: List[str]) -> Dict[str, np.ndarray]:
        """Fetch existing vectors from Qdrant by point ID in bounded batches."""
        if not point_ids:
            return {}
        if not self._collection_ready and not self._ensure_collection():
            return {}

        vectors: Dict[str, np.ndarray] = {}
        batch_size = max(64, min(self.upsert_batch_size * 4, 256))
        for start in range(0, len(point_ids), batch_size):
            batch_ids = point_ids[start : start + batch_size]
            records = self.client.retrieve(
                collection_name=self.collection_name,
                ids=batch_ids,
                with_payload=False,
                with_vectors=True,
            )
            for record in records:
                raw_vec = record.vector
                if isinstance(raw_vec, dict):
                    raw_vec = raw_vec.get("")
                if raw_vec is None:
                    continue
                arr = np.asarray(raw_vec, dtype="float32").reshape(-1)
                if arr.size == 0 or not np.isfinite(arr).all():
                    continue
                if self.embedding_dim > 0 and arr.shape[0] != self.embedding_dim:
                    continue
                vectors[str(record.id)] = arr
        return vectors

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 10,
        repository_key: Optional[str] = None,
        generation: Optional[str] = None,
    ) -> List[Tuple[float, dict]]:
        if not self._collection_ready and not self._ensure_collection():
            return []
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype("float32")
        if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
            raise ValueError("Query embedding must contain exactly one vector")
        if self.embedding_dim > 0 and query_embedding.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Query dimension {query_embedding.shape[1]} does not match "
                f"the configured dimension {self.embedding_dim}"
            )
        if not np.isfinite(query_embedding).all():
            raise ValueError("Query embedding contains NaN or Infinity values")

        with profile_span("qdrant.filter_construction"):
            query_filter = (
                self._repository_filter(repository_key, generation=generation)
                if repository_key is not None
                else None
            )
        with profile_span("qdrant.query_vector_materialization"):
            query_vector = query_embedding[0].tolist()
        started = time.perf_counter()
        cpu_started = time.process_time()
        with profile_span("qdrant.query_points"):
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=max(1, int(k)),
                with_payload=True,
                with_vectors=False,
            )
        request_wall_ms = (time.perf_counter() - started) * 1000
        request_cpu_ms = (time.process_time() - cpu_started) * 1000
        profile_increment("qdrant.query_points.calls")
        profile_sample("qdrant.query_points.wall_ms", request_wall_ms)
        profile_sample("qdrant.query_points.cpu_ms", request_cpu_ms)
        profile_sample(
            "qdrant.query_points.non_cpu_wait_ms",
            max(0.0, request_wall_ms - request_cpu_ms),
        )
        profile_observe("qdrant.query_points.limit", max(1, int(k)))
        profile_observe("qdrant.query_points.with_payload", True)

        hits = []
        with profile_span("qdrant.payload_materialization"):
            for point in response.points:
                payload = dict(point.payload or {})
                payload["id"] = payload.get("id") or str(point.id)
                payload["content"] = str(payload.get("content") or "")
                hits.append((self._normalize_score(point.score), payload))
        profile_observe("qdrant.query_points.returned_points", len(hits))
        return hits

    def get_collection_capacity_info(self, max_points: int = 180_000) -> dict:
        stats = self.get_stats()
        total = int(stats.get("total_vectors") or 0)
        cap = max(1, int(max_points))
        return {
            "total_vectors": total,
            "max_collection_points": cap,
            "utilization_ratio": round(total / cap, 4),
            "headroom_points": max(0, cap - total),
            "near_capacity": total >= int(cap * 0.85),
        }

    def activate_repository_generation(
        self,
        repository_key: str,
        generation: str,
        *,
        expected_count: Optional[int] = None,
        expected_source_revision: Optional[str] = None,
        retain_previous_generations: int = 0,
        protected_generations: Optional[Set[str]] = None,
        max_collection_points: int = 180_000,
        prune_old_generations: bool = True,
    ) -> dict:
        """Publish one complete generation after verification; prune older generations only when enabled."""
        self._require_writable()
        self._require_collection()
        generation_filter = self._repository_filter(
            repository_key,
            generation=generation,
            ready_only=False,
        )
        staged_count = int(
            self.client.count(
                collection_name=self.collection_name,
                count_filter=generation_filter,
                exact=True,
            ).count
        )
        if staged_count <= 0:
            raise RuntimeError("Cannot activate an empty repository index")
        if expected_count is not None and staged_count != int(expected_count):
            raise RuntimeError(
                f"Staged generation {generation} point count mismatch: "
                f"expected {expected_count}, found {staged_count}"
            )

        activated_at = datetime.utcnow().isoformat()
        self.client.set_payload(
            collection_name=self.collection_name,
            payload={"cache_ready": True, "activated_at": activated_at},
            points=generation_filter,
            wait=True,
        )
        verified_ready_count = int(
            self.client.count(
                collection_name=self.collection_name,
                count_filter=self._repository_filter(
                    repository_key,
                    generation=generation,
                    ready_only=True,
                ),
                exact=True,
            ).count
        )
        if verified_ready_count != staged_count:
            raise RuntimeError(
                f"Generation {generation} readiness verification failed: "
                f"expected {staged_count}, ready {verified_ready_count}"
            )

        summary = self.get_repository_index_summary(
            repository_key,
            generation=generation,
        )
        if summary is None or summary.get("cache_generation") != generation:
            raise RuntimeError(
                f"Generation {generation} identity verification failed after activation"
            )
        if (
            expected_source_revision
            and summary.get("source_revision")
            and summary["source_revision"].lower() != expected_source_revision.lower()
        ):
            raise RuntimeError(
                f"Generation {generation} commit mismatch: expected {expected_source_revision}, "
                f"found {summary.get('source_revision')}"
            )

        capacity = self.get_collection_capacity_info(max_collection_points)
        if capacity["near_capacity"]:
            startup_logger.warning(
                "Qdrant collection near capacity (%s/%s vectors)",
                capacity["total_vectors"],
                capacity["max_collection_points"],
            )
        if not prune_old_generations:
            return {
                "activated_generation": generation,
                "verified_count": verified_ready_count,
                "retained_generations": [generation],
                "deleted_generations": [],
                "capacity": capacity,
                "auto_cleanup_enabled": False,
            }

        retain_extra = max(0, int(retain_previous_generations))
        if capacity["near_capacity"]:
            retain_extra = 0

        if retain_extra == 0 and not protected_generations:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[self._match("repository_key", repository_key)],
                        must_not=[self._match("cache_generation", generation)],
                    )
                ),
                wait=True,
            )
            return {
                "activated_generation": generation,
                "verified_count": verified_ready_count,
                "retained_generations": [generation],
                "deleted_generations": [],
                "capacity": capacity,
            }

        protected = set(protected_generations or ())
        protected.add(generation)
        existing = self.list_ready_generations(repository_key)
        other_gens = [
            item["cache_generation"]
            for item in existing
            if item["cache_generation"] != generation
        ]
        keep_gens = set(protected)
        for gen in other_gens:
            if len([g for g in keep_gens if g != generation]) >= retain_extra and gen not in protected:
                continue
            if gen in protected:
                keep_gens.add(gen)
            elif len([g for g in keep_gens if g != generation and g not in protected]) < retain_extra:
                keep_gens.add(gen)

        deleted: List[str] = []
        for gen in other_gens:
            if gen not in keep_gens:
                self.remove_generation(repository_key, gen)
                deleted.append(gen)

        return {
            "activated_generation": generation,
            "verified_count": verified_ready_count,
            "retained_generations": sorted(keep_gens),
            "deleted_generations": deleted,
            "capacity": capacity,
        }

    def remove_generation(self, repository_key: str, generation: str) -> None:
        self._require_writable()
        if not self._collection_ready and not self._ensure_collection():
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=self._repository_filter(
                    repository_key,
                    generation=generation,
                    ready_only=False,
                ),
            ),
            wait=True,
        )

    def delete_repository_cache(self, repository_key: str) -> None:
        self._require_writable()
        if not self._collection_ready and not self._ensure_collection():
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=self._repository_filter(repository_key, ready_only=False),
            ),
            wait=True,
        )

    def clear(self):
        self._require_writable()
        if self.client.collection_exists(collection_name=self.collection_name):
            self.client.delete_collection(collection_name=self.collection_name)
        self._collection_ready = False
        if self.embedding_dim > 0:
            self._ensure_collection()

    def close(self):
        close = getattr(self.client, "close", None)
        if close:
            close()

    def get_stats(self) -> dict:
        if not self.client.collection_exists(collection_name=self.collection_name):
            total_vectors = 0
        else:
            total_vectors = self.client.count(
                collection_name=self.collection_name,
                exact=True,
            ).count
        return {
            "total_vectors": int(total_vectors),
            "embedding_dim": self.embedding_dim,
            "collection_name": self.collection_name,
            "provider": "qdrant",
            "url": self.url,
        }

    @classmethod
    def _repository_filter(
        cls,
        repository_key: str,
        generation: Optional[str] = None,
        ready_only: bool = True,
        source_revision: Optional[str] = None,
        exclude_generations: Optional[List[str]] = None,
    ) -> models.Filter:
        must = [cls._match("repository_key", repository_key)]
        if generation is not None:
            must.append(cls._match("cache_generation", generation))
        if source_revision is not None:
            must.append(cls._match("source_revision", source_revision))
        if ready_only:
            must.append(cls._match("cache_ready", True))
        must_not = [
            cls._match("cache_generation", excluded)
            for excluded in (exclude_generations or ())
        ]
        return models.Filter(
            must=must,
            must_not=must_not or None,
        )

    @staticmethod
    def _match(key: str, value) -> models.FieldCondition:
        return models.FieldCondition(
            key=key,
            match=models.MatchValue(value=value),
        )

    @staticmethod
    def _build_searchable_text(chunk: dict) -> str:
        return "\n".join(
            str(value or "")
            for value in (
                chunk.get("file_path"),
                chunk.get("symbol_name"),
                chunk.get("signature"),
                chunk.get("content"),
            )
        )

    @staticmethod
    def _sanitize_payload(meta: dict) -> dict:
        sanitized = {}
        for key, value in meta.items():
            if value is None:
                sanitized[key] = ""
            elif isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        return sanitized

    @staticmethod
    def _normalize_score(score: float) -> float:
        if score is None:
            return 0.0
        return max(0.0, min(1.0, float(score)))
