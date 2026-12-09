import heapq
import hmac
import os
import threading
import time
from contextlib import asynccontextmanager
from threading import BoundedSemaphore
from typing import Any, Callable, Dict, Literal, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from src import __version__
from src.app_logging import configure_logging
from src.embeddings import EmbeddingGenerator
from src.hybrid_search import HybridSearchEngine


INTERACTIVE_ACTIONS = frozenset({"metadata", "embed_text", "score_relevance_batch"})


class _InferenceGate:
    """Bounded priority queue gating access to GPU inference slots."""

    def __init__(
        self,
        slots: BoundedSemaphore,
        *,
        max_queued: int = 32,
        wait_timeout_seconds: float = 15.0,
    ):
        self._slots = slots
        self._max_queued = max(0, int(max_queued))
        self._wait_timeout = max(0.0, float(wait_timeout_seconds))
        self._cond = threading.Condition()
        self._waiters: list[tuple[int, int]] = []
        self._cancelled: set[tuple[int, int]] = set()
        self._seq = 0

    def _active_waiter_count(self) -> int:
        return len(self._waiters) - len(self._cancelled)

    def _peek_live_head(self) -> Optional[tuple[int, int]]:
        while self._waiters and self._waiters[0] in self._cancelled:
            self._cancelled.discard(heapq.heappop(self._waiters))
        return self._waiters[0] if self._waiters else None

    def acquire(self, *, priority: int) -> bool:
        with self._cond:
            head = self._peek_live_head()
            if (head is None or priority < head[0]) and self._slots.acquire(blocking=False):
                return True
            if self._wait_timeout <= 0.0 or self._active_waiter_count() >= self._max_queued:
                return False
            token = (priority, self._seq)
            self._seq += 1
            heapq.heappush(self._waiters, token)
            deadline = time.monotonic() + self._wait_timeout
            try:
                while True:
                    head = self._peek_live_head()
                    if head == token and self._slots.acquire(blocking=False):
                        heapq.heappop(self._waiters)
                        return True
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        self._cancelled.add(token)
                        self._cond.notify_all()
                        return False
                    self._cond.wait(timeout=remaining)
            except BaseException:
                self._cancelled.add(token)
                self._cond.notify_all()
                raise

    def release(self) -> None:
        self._slots.release()
        with self._cond:
            self._cond.notify_all()


class InferenceInvocation(BaseModel):
    action: Literal[
        "metadata",
        "embed_text",
        "embed_batch",
        "score_relevance_batch",
    ]
    payload: Dict[str, Any]


def _positive_int(value: str, name: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if parsed < 1:
        raise RuntimeError(f"{name} must be greater than zero")
    return parsed


def _load_models():
    embeddings = EmbeddingGenerator(
        model_name=os.getenv("EMBEDDING_MODEL_ID", "Qwen/Qwen3-Embedding-0.6B")
    )
    reranker = HybridSearchEngine(
        model_name=os.getenv("RERANKER_MODEL_ID", "Qwen/Qwen3-Reranker-0.6B"),
        batch_size=_positive_int(
            os.getenv("RAG_RERANK_BATCH_SIZE", "4"),
            "RAG_RERANK_BATCH_SIZE",
        ),
        logits_mode=os.getenv("RERANKER_LOGITS_MODE", "full_logits").strip(),
    )
    return embeddings, reranker


def _text(payload: dict, key: str, *, max_length: int = 250_000) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(status_code=400, detail=f"{key} must be a non-empty string")
    if len(value) > max_length:
        raise HTTPException(status_code=413, detail=f"{key} exceeds the size limit")
    return value


def _texts(
    payload: dict,
    key: str,
    *,
    max_count: int,
    max_length: int = 250_000,
) -> list[str]:
    values = payload.get(key)
    if not isinstance(values, list) or not values:
        raise HTTPException(status_code=400, detail=f"{key} must be a non-empty list")
    if len(values) > max_count:
        raise HTTPException(status_code=413, detail=f"{key} exceeds the item limit")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise HTTPException(
            status_code=400,
            detail=f"{key} must contain only non-empty strings",
        )
    if any(len(value) > max_length for value in values):
        raise HTTPException(status_code=413, detail=f"{key} contains an oversized item")
    return values


def _non_negative_float(value: str, name: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if parsed < 0.0:
        raise RuntimeError(f"{name} must not be negative")
    return parsed


def create_app(
    *,
    model_loader: Optional[Callable[[], tuple[Any, Any]]] = None,
    max_concurrent_requests: Optional[int] = None,
    max_queued_requests: Optional[int] = None,
    queue_wait_seconds: Optional[float] = None,
) -> FastAPI:
    max_concurrent = (
        _positive_int(
            os.getenv("GPU_MAX_CONCURRENT_REQUESTS", "1"),
            "GPU_MAX_CONCURRENT_REQUESTS",
        )
        if max_concurrent_requests is None
        else max_concurrent_requests
    )
    if max_concurrent < 1:
        raise RuntimeError("GPU_MAX_CONCURRENT_REQUESTS must be greater than zero")
    if max_concurrent > 4:
        raise RuntimeError("GPU_MAX_CONCURRENT_REQUESTS must not exceed 4")
    max_queued = (
        _positive_int(
            os.getenv("GPU_MAX_QUEUED_REQUESTS", "32"),
            "GPU_MAX_QUEUED_REQUESTS",
        )
        if max_queued_requests is None
        else max_queued_requests
    )
    wait_timeout = (
        _non_negative_float(
            os.getenv("GPU_QUEUE_WAIT_SECONDS", "15.0"),
            "GPU_QUEUE_WAIT_SECONDS",
        )
        if queue_wait_seconds is None
        else queue_wait_seconds
    )
    loader = model_loader or _load_models

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        configure_logging(os.getenv("LOG_LEVEL", "INFO"))
        application.state.ready = False
        application.state.models = loader()
        slots = BoundedSemaphore(max_concurrent)
        application.state.inference_slots = slots
        application.state.inference_gate = _InferenceGate(
            slots,
            max_queued=max_queued,
            wait_timeout_seconds=wait_timeout,
        )
        application.state.ready = True
        try:
            yield
        finally:
            application.state.ready = False
            application.state.models = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    application = FastAPI(
        title="Code Compass Inference",
        description="Embedding and reranking inference for Code Compass.",
        version=__version__,
        lifespan=lifespan,
    )
    application.state.ready = False

    @application.get("/ping")
    @application.post("/ping")
    async def ping(request: Request):
        if not getattr(request.app.state, "ready", False):
            raise HTTPException(status_code=503, detail="Service is starting")
        return {"status": "ok"}

    @application.post("/invocations")
    def invoke(
        invocation: InferenceInvocation,
        request: Request,
        x_inference_token: Optional[str] = Header(None, alias="X-Inference-Token"),
    ):
        if not getattr(request.app.state, "ready", False):
            raise HTTPException(status_code=503, detail="Service is starting")
        shared_secret = os.getenv("INFERENCE_SHARED_SECRET", "").strip()
        if shared_secret:
            if not x_inference_token or not hmac.compare_digest(
                x_inference_token.strip(), shared_secret
            ):
                raise HTTPException(status_code=403, detail="Forbidden")
        gate = request.app.state.inference_gate
        priority = 0 if invocation.action in INTERACTIVE_ACTIONS else 1
        if not gate.acquire(priority=priority):
            raise HTTPException(
                status_code=503,
                detail="Inference capacity is busy",
                headers={"Retry-After": "1"},
            )
        try:
            embeddings, reranker = request.app.state.models
            payload = invocation.payload
            if invocation.action == "metadata":
                return {"embedding_dim": embeddings.get_embedding_dim()}
            if invocation.action == "embed_text":
                vector = embeddings.embed_text(_text(payload, "text"))
                return {"embedding": vector.tolist()}
            if invocation.action == "embed_batch":
                texts = _texts(
                    payload,
                    "texts",
                    max_count=_positive_int(
                        os.getenv("QWEN_EMBEDDING_BATCH_SIZE", "8"),
                        "QWEN_EMBEDDING_BATCH_SIZE",
                    ),
                )
                vectors = embeddings.embed_batch(texts)
                return {"embeddings": vectors.tolist()}

            query = _text(payload, "query", max_length=4_000)
            documents = _texts(payload, "documents", max_count=32)
            scores = reranker.score_relevance_batch(query, documents)
            return {"scores": scores}
        finally:
            gate.release()

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "inference_app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
        reload=False,
        workers=1,
        access_log=False,
        log_level="warning",
    )
