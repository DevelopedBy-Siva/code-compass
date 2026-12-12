"""Bounded, generation-keyed local in-memory index cache with singleflight hydration."""

from __future__ import annotations

import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple

from src.hybrid_search import FastBM25Index
from src.path_index import _RepoPathIndex
from src.code_graph import CodeGraph, CodeGraphProvider, GRAPH_SCHEMA_VERSION


SnapshotKey = Tuple[str, str, str]


def estimate_chunks_bytes(chunks: List[dict]) -> int:
    total = len(chunks) * 128
    for chunk in chunks:
        total += (
            len(str(chunk.get("id") or ""))
            + len(str(chunk.get("file_path") or ""))
            + len(str(chunk.get("symbol_name") or ""))
            + len(str(chunk.get("signature") or ""))
            + len(str(chunk.get("content") or ""))
            + len(str(chunk.get("searchable_text") or ""))
            + len(str(chunk.get("file_hash") or ""))
            + len(str(chunk.get("chunk_hash") or ""))
            + 256
        )
    return total


@dataclass
class LocalRepoSnapshot:
    repository_key: str
    cache_generation: str
    source_revision: Optional[str]
    file_count: int
    chunk_count: int
    indexed_at: datetime
    chunks: List[dict]
    bm25: FastBM25Index
    path_index: _RepoPathIndex
    code_graph: CodeGraph
    estimated_bytes: int
    hydrated_from: str = "qdrant"
    pin_count: int = 0


class _InflightHydration:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.snapshot: Optional[LocalRepoSnapshot] = None
        self.error: Optional[BaseException] = None


class LocalIndexRegistry:
    """Thread-safe LRU cache of generation-isolated CPU retrieval indexes."""

    def __init__(
        self,
        *,
        max_bytes: int = 2_147_483_648,
        max_repos: int = 16,
        max_concurrent_hydrations: int = 2,
    ):
        self.max_bytes = max(1_048_576, int(max_bytes))
        self.max_repos = max(1, int(max_repos))
        self._lock = threading.Lock()
        self._entries: OrderedDict[SnapshotKey, LocalRepoSnapshot] = OrderedDict()
        self._inflight: Dict[SnapshotKey, _InflightHydration] = {}
        self._hydration_semaphore = threading.BoundedSemaphore(
            max(1, int(max_concurrent_hydrations))
        )
        self._total_bytes = 0
        self._evictions = 0
        self._hits = 0
        self._misses = 0
        self._deduped_hydrations = 0

    @staticmethod
    def build_snapshot(
        *,
        repository_key: str,
        cache_generation: str,
        source_revision: Optional[str],
        file_count: int,
        indexed_at: datetime,
        chunks: List[dict],
        bm25: FastBM25Index,
        path_index: _RepoPathIndex,
        hydrated_from: str,
        code_graph: Optional[CodeGraph] = None,
    ) -> LocalRepoSnapshot:
        if code_graph is None:
            try:
                code_graph = CodeGraphProvider().build(
                    repository_key, source_revision, chunks
                )
            except Exception:
                # Graph indexing is optional; never prevent a verified snapshot from loading.
                code_graph = CodeGraphProvider().build(repository_key, source_revision, [])
        est_bytes = (
            estimate_chunks_bytes(chunks)
            + bm25.estimated_bytes()
            + path_index.estimated_bytes()
            + code_graph.estimated_bytes()
        )
        return LocalRepoSnapshot(
            repository_key=repository_key,
            cache_generation=cache_generation,
            source_revision=source_revision,
            file_count=int(file_count),
            chunk_count=len(chunks),
            indexed_at=indexed_at,
            chunks=chunks,
            bm25=bm25,
            path_index=path_index,
            code_graph=code_graph,
            estimated_bytes=est_bytes,
            hydrated_from=hydrated_from,
            pin_count=0,
        )

    def get(self, repository_key: str, cache_generation: str) -> Optional[LocalRepoSnapshot]:
        key = (repository_key, cache_generation, GRAPH_SCHEMA_VERSION)
        with self._lock:
            snap = self._entries.get(key)
            if snap is None:
                return None
            self._entries.move_to_end(key)
            return snap

    def put(self, snapshot: LocalRepoSnapshot) -> LocalRepoSnapshot:
        key = (snapshot.repository_key, snapshot.cache_generation, GRAPH_SCHEMA_VERSION)
        with self._lock:
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._total_bytes -= existing.estimated_bytes
                snapshot.pin_count = existing.pin_count
            self._entries[key] = snapshot
            self._total_bytes += snapshot.estimated_bytes
            self._evict_unpinned_locked()
            return snapshot

    @contextmanager
    def pin_if_present(
        self,
        repository_key: str,
        cache_generation: str,
    ) -> Iterator[Optional[LocalRepoSnapshot]]:
        key = (repository_key, cache_generation, GRAPH_SCHEMA_VERSION)
        snap = None
        with self._lock:
            snap = self._entries.get(key)
            if snap is not None:
                self._entries.move_to_end(key)
                snap.pin_count += 1
                self._hits += 1
        try:
            yield snap
        finally:
            if snap is not None:
                self._release(snap)

    @contextmanager
    def pin_or_hydrate(
        self,
        repository_key: str,
        cache_generation: str,
        hydrate_fn: Callable[[], Optional[LocalRepoSnapshot]],
    ) -> Iterator[Optional[LocalRepoSnapshot]]:
        """Return a pinned snapshot from local LRU or singleflight-hydrate safely."""
        snap = self._acquire_or_hydrate(repository_key, cache_generation, hydrate_fn)
        try:
            yield snap
        finally:
            if snap is not None:
                self._release(snap)

    def _acquire_or_hydrate(
        self,
        repository_key: str,
        cache_generation: str,
        hydrate_fn: Callable[[], Optional[LocalRepoSnapshot]],
    ) -> Optional[LocalRepoSnapshot]:
        key = (repository_key, cache_generation, GRAPH_SCHEMA_VERSION)
        leader = False
        inflight: Optional[_InflightHydration] = None

        with self._lock:
            snap = self._entries.get(key)
            if snap is not None:
                self._entries.move_to_end(key)
                snap.pin_count += 1
                self._hits += 1
                return snap

            self._misses += 1
            inflight = self._inflight.get(key)
            if inflight is None:
                inflight = _InflightHydration()
                self._inflight[key] = inflight
                leader = True
            else:
                self._deduped_hydrations += 1

        if not leader:
            inflight.event.wait()
            if inflight.error is not None:
                raise inflight.error
            if inflight.snapshot is None:
                return None
            with self._lock:
                # Re-pin under lock; if evicted immediately after leader finished,
                # leader still returned a valid snapshot reference we can re-register.
                snap = self._entries.get(key)
                if snap is None:
                    snap = inflight.snapshot
                    self._entries[key] = snap
                    self._total_bytes += snap.estimated_bytes
                else:
                    self._entries.move_to_end(key)
                snap.pin_count += 1
                self._evict_unpinned_locked()
                return snap

        try:
            with self._hydration_semaphore:
                built = hydrate_fn()
            if built is not None:
                with self._lock:
                    existing = self._entries.pop(key, None)
                    if existing is not None:
                        self._total_bytes -= existing.estimated_bytes
                        built.pin_count = existing.pin_count
                    built.pin_count += 1
                    self._entries[key] = built
                    self._total_bytes += built.estimated_bytes
                    self._evict_unpinned_locked()
                    inflight.snapshot = built
                return built
            return None
        except BaseException as exc:
            inflight.error = exc
            raise
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            inflight.event.set()

    def _release(self, snapshot: LocalRepoSnapshot) -> None:
        with self._lock:
            snapshot.pin_count = max(0, snapshot.pin_count - 1)
            self._evict_unpinned_locked()

    def _evict_unpinned_locked(self) -> None:
        if (
            self._total_bytes <= self.max_bytes
            and len(self._entries) <= self.max_repos
        ):
            return
        for key in list(self._entries.keys()):
            if (
                self._total_bytes <= self.max_bytes
                and len(self._entries) <= self.max_repos
            ):
                break
            entry = self._entries[key]
            if entry.pin_count > 0:
                continue
            self._entries.pop(key)
            self._total_bytes = max(0, self._total_bytes - entry.estimated_bytes)
            self._evictions += 1

    def remove_generation(self, repository_key: str, cache_generation: str) -> bool:
        key = (repository_key, cache_generation, GRAPH_SCHEMA_VERSION)
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return False
            self._total_bytes = max(0, self._total_bytes - entry.estimated_bytes)
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0

    def active_generations_for_repo(self, repository_key: str) -> Set[str]:
        with self._lock:
            return {
                gen
                for (rkey, gen, _graph_schema), snap in self._entries.items()
                if rkey == repository_key and snap.pin_count > 0
            }

    def stats(self) -> dict:
        with self._lock:
            return {
                "cached_snapshots": len(self._entries),
                "total_estimated_bytes": self._total_bytes,
                "max_bytes": self.max_bytes,
                "max_repos": self.max_repos,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "deduped_hydrations": self._deduped_hydrations,
                "inflight_hydrations": len(self._inflight),
            }
