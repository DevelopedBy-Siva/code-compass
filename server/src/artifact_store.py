"""Optional S3 prebuilt lexical index artifact store (safe, versioned, fail-open)."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
import zipfile
from datetime import datetime
from typing import Any, Dict, List, Optional

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError
import numpy as np

from src.app_logging import fields, get_logger
from src.hybrid_search import FastBM25Index
from src.code_graph import CodeGraph, CodeGraphProvider, GRAPH_SCHEMA_VERSION
from src.path_index import _RepoPathIndex
from src.performance import profile_duration_ms, profile_increment, profile_observe
from src.redis_cache import canonical_hash


artifact_logger = get_logger("index")
error_logger = get_logger("error")

INDEX_ARTIFACT_FORMAT_VERSION = "ccidx-v2"
RETRIEVAL_ARTIFACT_CONFIG_VERSION = "bm25-okapi-1.5-0.75-0.25-path-v1-graph-v1"

_EXPECTED_BUNDLE_ENTRIES = frozenset(
    {
        "doc_norm.npy",
        "idf.npy",
        "indptr.npy",
        "doc_ids.npy",
        "tfs.npy",
        "bm25_meta.json",
        "vocab.json",
        "path_index.json",
        "chunks.json",
        "code_graph.json",
    }
)


def _load_npy_safe(raw: bytes) -> np.ndarray:
    buf = io.BytesIO(raw)
    arr = np.load(buf, allow_pickle=False)
    if not isinstance(arr, np.ndarray):
        raise ValueError("Expected NumPy ndarray in artifact")
    return arr


def _save_npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


class S3IndexArtifactStore:
    """Immutable, manifest-verified S3 store for CPU-side lexical index artifacts."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        bucket: Optional[str] = None,
        prefix: str = "index-artifacts",
        region: str = "us-east-2",
        endpoint_url: Optional[str] = None,
        timeout_seconds: float = 10.0,
        max_artifact_bytes: int = 134_217_728,
        max_uncompressed_bytes: int = 536_870_912,
        client: Optional[Any] = None,
    ):
        self.bucket = (bucket or "").strip() or None
        self.prefix = (prefix or "index-artifacts").strip().strip("/")
        self.region = region
        self.endpoint_url = (endpoint_url or "").strip() or None
        self.max_artifact_bytes = max(1024, int(max_artifact_bytes))
        self.max_uncompressed_bytes = max(
            self.max_artifact_bytes, int(max_uncompressed_bytes)
        )
        self._enabled = bool(enabled and self.bucket)

        self._metrics_lock = threading.Lock()
        self._metrics = {
            "hits": 0,
            "misses": 0,
            "writes": 0,
            "skips": 0,
            "corrupt_or_incompatible": 0,
            "errors": 0,
            "bytes_uploaded": 0,
            "bytes_downloaded": 0,
        }

        if client is not None:
            self._client = client
            if self.bucket:
                self._enabled = bool(enabled)
        elif self._enabled:
            client_kwargs: Dict[str, Any] = {
                "region_name": self.region,
                "config": BotoConfig(
                    connect_timeout=min(5.0, float(timeout_seconds)),
                    read_timeout=float(timeout_seconds),
                    retries={"max_attempts": 2, "mode": "standard"},
                    s3={"addressing_style": "path"} if self.endpoint_url else {},
                ),
            }
            if self.endpoint_url:
                client_kwargs["endpoint_url"] = self.endpoint_url
            self._client = boto3.client("s3", **client_kwargs)
        else:
            self._client = None

    @property
    def enabled(self) -> bool:
        return bool(self._enabled and self._client is not None and self.bucket)

    @staticmethod
    def retrieval_config_signature() -> str:
        return canonical_hash(
            {
                "format_version": INDEX_ARTIFACT_FORMAT_VERSION,
                "retrieval_artifact_version": RETRIEVAL_ARTIFACT_CONFIG_VERSION,
                "k1": 1.5,
                "b": 0.75,
                "epsilon": 0.25,
            }
        )[:16]

    def build_artifact_keys(
        self,
        *,
        repository_key: str,
        source_revision: Optional[str],
        cache_generation: str,
        retrieval_cfg_sig: Optional[str] = None,
    ) -> dict[str, str]:
        repo_hash = canonical_hash(repository_key)[:24]
        commit_part = (source_revision or "unresolved").strip().lower() or "unresolved"
        gen_part = cache_generation.strip()
        cfg_part = retrieval_cfg_sig or self.retrieval_config_signature()
        base = (
            f"{self.prefix}/{repo_hash}/{commit_part}/{gen_part}/"
            f"{INDEX_ARTIFACT_FORMAT_VERSION}/{cfg_part}"
        )
        return {
            "base_prefix": base,
            "bundle_key": f"{base}/bundle.zip",
            "manifest_key": f"{base}/manifest.json",
        }

    def serialize_bundle(
        self,
        *,
        chunks: List[dict],
        bm25: FastBM25Index,
        path_index: _RepoPathIndex,
        code_graph: Optional[CodeGraph] = None,
    ) -> tuple[bytes, dict]:
        """Serialize chunks, CSR BM25 arrays, and precomputed path index safely without pickle."""
        started = time.perf_counter()
        vocab, idf_arr, doc_norm, indptr, doc_ids, tfs_arr, bm25_meta = bm25.to_csr_arrays()

        columns = {
            "id": [c["id"] for c in chunks],
            "file_path": [c["file_path"] for c in chunks],
            "language": [c["language"] for c in chunks],
            "symbol_name": [c["symbol_name"] for c in chunks],
            "symbol_type": [c["symbol_type"] for c in chunks],
            "line_start": [c["line_start"] for c in chunks],
            "line_end": [c["line_end"] for c in chunks],
            "signature": [c["signature"] for c in chunks],
            "content": [c["content"] for c in chunks],
            "searchable_text": [c["searchable_text"] for c in chunks],
            "file_hash": [c.get("file_hash") or "" for c in chunks],
            "chunk_hash": [c.get("chunk_hash") or "" for c in chunks],
            "metadata_json": [c.get("metadata_json") or {} for c in chunks],
        }
        graph_bytes = json.dumps(
            (code_graph or CodeGraphProvider().build("", None, [])).to_serializable(),
            separators=(",", ":"), ensure_ascii=False,
        ).encode("utf-8")
        entries: list[tuple[str, bytes]] = [
            ("doc_norm.npy", _save_npy_bytes(doc_norm)),
            ("idf.npy", _save_npy_bytes(idf_arr)),
            ("indptr.npy", _save_npy_bytes(indptr)),
            ("doc_ids.npy", _save_npy_bytes(doc_ids)),
            ("tfs.npy", _save_npy_bytes(tfs_arr)),
            (
                "bm25_meta.json",
                json.dumps(bm25_meta, separators=(",", ":")).encode("utf-8"),
            ),
            (
                "vocab.json",
                json.dumps(vocab, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
            ),
            (
                "path_index.json",
                json.dumps(
                    path_index.to_serializable(),
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8"),
            ),
            (
                "chunks.json",
                json.dumps(columns, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
            ),
            ("code_graph.json", graph_bytes),
        ]

        uncompressed_bytes = sum(len(raw) for _, raw in entries)
        buf = io.BytesIO()
        with zipfile.ZipFile(
            buf,
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=3,
        ) as zf:
            for name, raw in entries:
                zf.writestr(name, raw)

        bundle_bytes = buf.getvalue()
        bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()
        serialize_ms = (time.perf_counter() - started) * 1000
        profile_duration_ms("artifact.serialize_ms", serialize_ms)
        return bundle_bytes, {
            "bundle_sha256": bundle_sha256,
            "bundle_compressed_bytes": len(bundle_bytes),
            "bundle_uncompressed_bytes": uncompressed_bytes,
            "vocab_size": len(vocab),
            "chunk_count": len(chunks),
            "graph_serialized_bytes": len(graph_bytes),
            "serialize_ms": round(serialize_ms, 2),
        }

    def deserialize_bundle(
        self,
        bundle_bytes: bytes,
        manifest: dict,
    ) -> tuple[List[dict], FastBM25Index, _RepoPathIndex]:
        """Validate checksum/sizes and reconstruct CPU-side structures without pickle."""
        started = time.perf_counter()
        if len(bundle_bytes) > self.max_artifact_bytes:
            raise ValueError("Artifact bundle exceeds configured size cap")
        expected_size = int(manifest.get("bundle_compressed_bytes") or 0)
        if expected_size <= 0 or len(bundle_bytes) != expected_size:
            raise ValueError(
                f"Artifact bundle byte size mismatch: expected {expected_size}, got {len(bundle_bytes)}"
            )
        expected_sha = str(manifest.get("bundle_sha256") or "")
        actual_sha = hashlib.sha256(bundle_bytes).hexdigest()
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError("Artifact bundle SHA-256 verification failed")

        with zipfile.ZipFile(io.BytesIO(bundle_bytes), "r") as zf:
            infos = zf.infolist()
            names = {info.filename for info in infos}
            if names != _EXPECTED_BUNDLE_ENTRIES:
                raise ValueError("Artifact bundle entry list mismatch")
            total_uncompressed = sum(info.file_size for info in infos)
            if total_uncompressed > self.max_uncompressed_bytes:
                raise ValueError("Artifact uncompressed size exceeds safety cap")

            doc_norm = _load_npy_safe(zf.read("doc_norm.npy"))
            idf_arr = _load_npy_safe(zf.read("idf.npy"))
            indptr = _load_npy_safe(zf.read("indptr.npy"))
            doc_ids = _load_npy_safe(zf.read("doc_ids.npy"))
            tfs_arr = _load_npy_safe(zf.read("tfs.npy"))
            bm25_meta = json.loads(zf.read("bm25_meta.json").decode("utf-8"))
            vocab = json.loads(zf.read("vocab.json").decode("utf-8"))
            path_payload = json.loads(zf.read("path_index.json").decode("utf-8"))
            cols = json.loads(zf.read("chunks.json").decode("utf-8"))
            graph_payload = json.loads(zf.read("code_graph.json").decode("utf-8"))

        bm25 = FastBM25Index.from_csr_arrays(
            vocab=vocab,
            idf_arr=idf_arr,
            doc_norm=doc_norm,
            indptr=indptr,
            doc_ids=doc_ids,
            tfs_arr=tfs_arr,
            meta=bm25_meta,
        )
        path_index = _RepoPathIndex.from_serializable(path_payload)

        n_chunks = len(cols["id"])
        expected_chunks = int(manifest.get("chunk_count") or 0)
        if n_chunks <= 0 or n_chunks != expected_chunks:
            raise ValueError(
                f"Artifact chunk count mismatch: expected {expected_chunks}, got {n_chunks}"
            )
        if bm25.corpus_size != n_chunks or len(path_index.chunk_file_path_lower) != n_chunks:
            raise ValueError("Artifact internal structure count mismatch")

        chunks = [
            {
                "id": cols["id"][i],
                "file_path": cols["file_path"][i],
                "language": cols["language"][i],
                "symbol_name": cols["symbol_name"][i],
                "symbol_type": cols["symbol_type"][i],
                "line_start": cols["line_start"][i],
                "line_end": cols["line_end"][i],
                "signature": cols["signature"][i],
                "content": cols["content"][i],
                "searchable_text": cols["searchable_text"][i],
                "file_hash": cols["file_hash"][i],
                "chunk_hash": cols["chunk_hash"][i],
                "metadata_json": cols["metadata_json"][i],
            }
            for i in range(n_chunks)
        ]
        if graph_payload.get("schema_version") != GRAPH_SCHEMA_VERSION:
            raise ValueError("Artifact code graph schema mismatch")
        graph_ids = {str(node.get("chunk_id")) for node in graph_payload.get("nodes", ())}
        chunk_ids = {str(chunk["id"]) for chunk in chunks}
        if not graph_ids.issubset(chunk_ids):
            raise ValueError("Artifact code graph references missing chunks")
        manifest["code_graph_payload"] = graph_payload
        profile_duration_ms(
            "artifact.deserialize_ms",
            (time.perf_counter() - started) * 1000,
        )
        return chunks, bm25, path_index

    def publish_artifact(
        self,
        *,
        repository_key: str,
        branch: str,
        source_revision: Optional[str],
        cache_generation: str,
        index_config_signature: str,
        chunking_config_version: str,
        embedding_model_id: str,
        embedding_model_revision: str,
        file_count: int,
        chunks: List[dict],
        bm25: FastBM25Index,
        path_index: _RepoPathIndex,
        code_graph: Optional[CodeGraph] = None,
    ) -> dict:
        """Build and publish bundle.zip then manifest.json immutably to S3."""
        if not self.enabled:
            return {"published": False, "reason": "disabled"}

        code_graph = code_graph or CodeGraphProvider().build(
            repository_key, source_revision, chunks
        )

        retrieval_sig = self.retrieval_config_signature()
        keys = self.build_artifact_keys(
            repository_key=repository_key,
            source_revision=source_revision,
            cache_generation=cache_generation,
            retrieval_cfg_sig=retrieval_sig,
        )
        try:
            bundle_bytes, stats = self.serialize_bundle(
                chunks=chunks,
                bm25=bm25,
                path_index=path_index,
                code_graph=code_graph,
            )
            if len(bundle_bytes) > self.max_artifact_bytes:
                self._inc("skips")
                return {"published": False, "reason": "exceeds_max_bytes"}

            manifest = {
                "format_version": INDEX_ARTIFACT_FORMAT_VERSION,
                "retrieval_config_signature": retrieval_sig,
                "retrieval_artifact_version": RETRIEVAL_ARTIFACT_CONFIG_VERSION,
                "repository_key": repository_key,
                "branch": branch,
                "source_revision": source_revision,
                "cache_generation": cache_generation,
                "index_config_signature": index_config_signature,
                "chunking_config_version": chunking_config_version,
                "embedding_model_id": embedding_model_id,
                "embedding_model_revision": embedding_model_revision,
                "file_count": int(file_count),
                "chunk_count": stats["chunk_count"],
                "graph_schema_version": GRAPH_SCHEMA_VERSION,
                "graph_node_count": len(code_graph.nodes),
                "graph_edge_count": len(code_graph.edges),
                "graph_serialized_bytes": stats["graph_serialized_bytes"],
                "vocab_size": stats["vocab_size"],
                "bundle_key": keys["bundle_key"],
                "bundle_sha256": stats["bundle_sha256"],
                "bundle_compressed_bytes": stats["bundle_compressed_bytes"],
                "bundle_uncompressed_bytes": stats["bundle_uncompressed_bytes"],
                "created_at": datetime.utcnow().isoformat(),
            }
            manifest_bytes = json.dumps(
                manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")

            upload_started = time.perf_counter()
            # Phase 1: upload bundle.zip first; readers only look for manifest.json.
            self._put_object_if_absent(
                key=keys["bundle_key"],
                body=bundle_bytes,
                content_type="application/zip",
            )
            # Phase 2: commit manifest.json last so incomplete uploads stay invisible.
            self._put_object_if_absent(
                key=keys["manifest_key"],
                body=manifest_bytes,
                content_type="application/json",
            )
            upload_ms = (time.perf_counter() - upload_started) * 1000
            profile_duration_ms("artifact.s3_upload_ms", upload_ms)
            self._inc("writes")
            self._inc("bytes_uploaded", len(bundle_bytes) + len(manifest_bytes))
            artifact_logger.info(
                "%s",
                fields(
                    operation="s3_artifact_publish",
                    generation=cache_generation,
                    chunks=stats["chunk_count"],
                    compressed_bytes=stats["bundle_compressed_bytes"],
                    upload_ms=round(upload_ms, 2),
                ),
            )
            return {
                "published": True,
                "manifest_key": keys["manifest_key"],
                "bundle_key": keys["bundle_key"],
                **stats,
                "upload_ms": round(upload_ms, 2),
            }
        except Exception as exc:
            self._inc("errors")
            error_logger.warning(
                "%s",
                fields(
                    operation="s3_artifact_publish",
                    generation=cache_generation,
                    error_type=type(exc).__name__,
                    message="S3 artifact publication failed; Qdrant snapshot remains authoritative",
                ),
            )
            return {"published": False, "reason": type(exc).__name__}

    def load_artifact(
        self,
        *,
        repository_key: str,
        source_revision: Optional[str],
        cache_generation: str,
        index_config_signature: str,
    ) -> Optional[dict]:
        """Fetch, verify, and deserialize S3 artifact for an immutable generation, failing open."""
        if not self.enabled:
            return None

        retrieval_sig = self.retrieval_config_signature()
        keys = self.build_artifact_keys(
            repository_key=repository_key,
            source_revision=source_revision,
            cache_generation=cache_generation,
            retrieval_cfg_sig=retrieval_sig,
        )
        started = time.perf_counter()
        try:
            manifest_bytes = self._get_object_bytes(keys["manifest_key"])
            if manifest_bytes is None:
                self._inc("misses")
                profile_increment("artifact.s3.miss")
                return None

            manifest = json.loads(manifest_bytes.decode("utf-8"))
            if not self._is_manifest_compatible(
                manifest,
                repository_key=repository_key,
                source_revision=source_revision,
                cache_generation=cache_generation,
                index_config_signature=index_config_signature,
                retrieval_config_signature=retrieval_sig,
            ):
                self._inc("corrupt_or_incompatible")
                profile_increment("artifact.s3.incompatible")
                return None

            bundle_key = str(manifest.get("bundle_key") or keys["bundle_key"])
            if bundle_key != keys["bundle_key"]:
                self._inc("corrupt_or_incompatible")
                return None

            bundle_bytes = self._get_object_bytes(bundle_key)
            if bundle_bytes is None:
                self._inc("misses")
                return None

            chunks, bm25, path_index = self.deserialize_bundle(bundle_bytes, manifest)
            graph_started = time.perf_counter()
            code_graph = CodeGraph.from_serializable(
                manifest["code_graph_payload"], repository_key=repository_key,
                revision=source_revision,
            )
            profile_duration_ms("graph.deserialize_ms", (time.perf_counter() - graph_started) * 1000)
            profile_observe("graph.serialized_bytes", int(manifest.get("graph_serialized_bytes") or 0))
            if (len(code_graph.nodes) != int(manifest.get("graph_node_count") or 0)
                    or len(code_graph.edges) != int(manifest.get("graph_edge_count") or 0)):
                raise ValueError("Code graph manifest count mismatch")
            total_ms = (time.perf_counter() - started) * 1000
            self._inc("hits")
            self._inc("bytes_downloaded", len(manifest_bytes) + len(bundle_bytes))
            profile_increment("artifact.s3.hit")
            profile_observe("artifact.s3.load_ms", round(total_ms, 2))
            return {
                "chunks": chunks,
                "bm25": bm25,
                "path_index": path_index,
                "code_graph": code_graph,
                "manifest": manifest,
                "load_ms": round(total_ms, 2),
            }
        except (ValueError, KeyError, TypeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
            self._inc("corrupt_or_incompatible")
            profile_increment("artifact.s3.corrupt")
            error_logger.warning(
                "%s",
                fields(
                    operation="s3_artifact_load",
                    generation=cache_generation,
                    error_type=type(exc).__name__,
                    message="S3 artifact corrupt or incompatible; falling back to Qdrant",
                ),
            )
            return None
        except Exception as exc:
            self._inc("errors")
            profile_increment("artifact.s3.error")
            error_logger.warning(
                "%s",
                fields(
                    operation="s3_artifact_load",
                    generation=cache_generation,
                    error_type=type(exc).__name__,
                    message="S3 artifact unavailable; falling back to Qdrant",
                ),
            )
            return None

    @staticmethod
    def _is_manifest_compatible(
        manifest: Any,
        *,
        repository_key: str,
        source_revision: Optional[str],
        cache_generation: str,
        index_config_signature: str,
        retrieval_config_signature: str,
    ) -> bool:
        if not isinstance(manifest, dict):
            return False
        if manifest.get("format_version") != INDEX_ARTIFACT_FORMAT_VERSION:
            return False
        if manifest.get("graph_schema_version") != GRAPH_SCHEMA_VERSION:
            return False
        if manifest.get("retrieval_config_signature") != retrieval_config_signature:
            return False
        if manifest.get("repository_key") != repository_key:
            return False
        if manifest.get("cache_generation") != cache_generation:
            return False
        if index_config_signature and manifest.get("index_config_signature") != index_config_signature:
            return False
        if source_revision and manifest.get("source_revision") != source_revision:
            return False
        if int(manifest.get("chunk_count") or 0) <= 0:
            return False
        return True

    def _put_object_if_absent(self, *, key: str, body: bytes, content_type: str) -> None:
        try:
            self._client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
                IfNoneMatch="*",
            )
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code") or "")
            status = int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") or 0)
            if code in {"PreconditionFailed", "412"} or status == 412:
                # Immutable key already written by an identical generation publish.
                return
            raise

    def _get_object_bytes(self, key: str) -> Optional[bytes]:
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=key)
            body = resp["Body"]
            try:
                return body.read()
            finally:
                close_fn = getattr(body, "close", None)
                if callable(close_fn):
                    close_fn()
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code") or "")
            status = int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") or 0)
            if code in {"NoSuchKey", "404", "NotFound"} or status == 404:
                return None
            raise

    def _inc(self, field_name: str, amount: int = 1) -> None:
        with self._metrics_lock:
            self._metrics[field_name] += int(amount)

    def get_metrics(self) -> dict:
        with self._metrics_lock:
            snapshot = dict(self._metrics)
        return {
            "enabled": self.enabled,
            "format_version": INDEX_ARTIFACT_FORMAT_VERSION,
            "prefix": self.prefix,
            **snapshot,
        }
