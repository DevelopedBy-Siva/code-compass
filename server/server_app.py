import asyncio
import concurrent.futures
import hmac
import json
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, HttpUrl, ValidationError

from src import __version__
from src.app_logging import RequestIdMiddleware, configure_logging, fields, get_logger
from src.config import Settings
from src.performance import capture_performance, profile_duration_ms, profile_span
from src.rag_system import (
    CodebaseRAGSystem,
    SessionExpiredError,
    SessionStoreUnavailableError,
)

load_dotenv(Path(__file__).with_name(".env"))
startup_logger = get_logger("startup")
query_logger = get_logger("query")
error_logger = get_logger("error")


class _SlidingWindowRateLimiter:
    """Lightweight per-session/route sliding-window rate limiter."""

    def __init__(self):
        self._lock = threading.Lock()
        self._hits: Dict[tuple[str, str], deque[float]] = {}

    def allow(self, bucket: str, key: str, limit_per_minute: int) -> bool:
        if limit_per_minute <= 0:
            return True
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            entries = self._hits.setdefault((bucket, key), deque())
            while entries and entries[0] <= cutoff:
                entries.popleft()
            if len(entries) >= limit_per_minute:
                return False
            entries.append(now)
            if len(self._hits) > 4096:
                stale = [
                    k for k, v in self._hits.items() if not v or v[-1] <= cutoff
                ]
                for k in stale:
                    self._hits.pop(k, None)
            return True


_RATE_LIMITER = _SlidingWindowRateLimiter()
MAX_HTTP_REQUEST_BYTES = 1_048_576
_QUERY_CONCURRENCY_LIMIT = max(2, int(os.getenv("MAX_CONCURRENT_QUERY_REQUESTS", "16")))
_INDEX_CONCURRENCY_LIMIT = max(1, int(os.getenv("MAX_CONCURRENT_INDEX_REQUESTS", "8")))
_QUERY_SEMAPHORE = threading.BoundedSemaphore(_QUERY_CONCURRENCY_LIMIT)
_INDEX_SEMAPHORE = threading.BoundedSemaphore(_INDEX_CONCURRENCY_LIMIT)
_CAPACITY_LOCK = threading.Lock()
_CAPACITY_METRICS = {
    "active_query_requests": 0,
    "active_streaming_requests": 0,
    "active_index_submission_requests": 0,
    "queued_query_requests": 0,
    "queued_streaming_requests": 0,
    "queued_index_submission_requests": 0,
}


def _acquire_capacity(kind: str, semaphore: threading.BoundedSemaphore) -> bool:
    queued_key = f"queued_{kind}_requests"
    active_key = f"active_{kind}_requests"
    with _CAPACITY_LOCK:
        _CAPACITY_METRICS[queued_key] += 1
    acquired = semaphore.acquire(timeout=0.5)
    with _CAPACITY_LOCK:
        _CAPACITY_METRICS[queued_key] = max(0, _CAPACITY_METRICS[queued_key] - 1)
        if acquired:
            _CAPACITY_METRICS[active_key] += 1
    return acquired


def _release_capacity(kind: str, semaphore: threading.BoundedSemaphore) -> None:
    active_key = f"active_{kind}_requests"
    with _CAPACITY_LOCK:
        _CAPACITY_METRICS[active_key] = max(0, _CAPACITY_METRICS[active_key] - 1)
    semaphore.release()


class RepoIndexRequest(BaseModel):
    github_url: HttpUrl
    reindex: bool = False


class MessageTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class QueryRequest(BaseModel):
    repo_id: int = Field(..., ge=1)
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(8, ge=3, le=12)
    history: List[MessageTurn] = Field(default_factory=list, max_length=20)
    request_id: Optional[str] = Field(None, max_length=128)


class SessionResetRequest(BaseModel):
    repo_id: Optional[int] = Field(None, ge=1)


class SageMakerInvocation(BaseModel):
    action: Literal[
        "list_repositories",
        "get_repository",
        "index_repository",
        "query",
        "end_session",
    ]
    session_id: str = Field(..., min_length=8, max_length=256)
    payload: Dict[str, Any] = Field(default_factory=dict)


@asynccontextmanager
async def lifespan(application: FastAPI):
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    application.state.ready = False
    application.state.shutting_down = False
    application.state.shutdown_event = threading.Event()
    application.state.active_streams = 0
    application.state.active_streams_lock = threading.Lock()
    application.state.app_env = settings.app_env
    application.state.inference_mode = settings.inference_mode
    application.state.proxy_shared_secret = settings.proxy_shared_secret
    startup_logger.info("Application starting")
    application.state.rag_system = CodebaseRAGSystem(settings=settings)
    application.state.ready = True
    runtime_metrics_task = None

    async def _sample_runtime_metrics():
        interval = max(10.0, float(os.getenv("RUNTIME_METRICS_SAMPLE_SECONDS", "30")))
        while True:
            await asyncio.sleep(interval)
            rag_system = application.state.rag_system
            with _CAPACITY_LOCK:
                api_metrics = dict(_CAPACITY_METRICS)
            runtime = rag_system.get_runtime_metrics()
            startup_logger.info(
                "%s",
                fields(
                    operation="runtime_capacity_sample",
                    **runtime,
                    **api_metrics,
                ),
            )

    runtime_metrics_task = asyncio.create_task(_sample_runtime_metrics())
    startup_logger.info(
        "%s",
        fields(
            operation="application_ready",
            task_identity=getattr(application.state.rag_system, "task_identity", "local"),
        ),
    )
    try:
        yield
    finally:
        if runtime_metrics_task is not None:
            runtime_metrics_task.cancel()
            try:
                await runtime_metrics_task
            except asyncio.CancelledError:
                pass
        application.state.ready = False
        application.state.shutting_down = True
        shutdown_event = getattr(application.state, "shutdown_event", None)
        if shutdown_event is not None:
            shutdown_event.set()
        drain_deadline = time.monotonic() + min(
            10.0, float(os.getenv("GRACEFUL_SHUTDOWN_SECONDS", "30")) * 0.5
        )
        while time.monotonic() < drain_deadline:
            active = getattr(application.state, "active_streams", 0)
            if active <= 0:
                break
            await asyncio.sleep(0.1)
        application.state.rag_system.close()


def create_app() -> FastAPI:
    settings = Settings.from_env(require_external_services=False)
    application = FastAPI(
        title="Code Compass API",
        description="Index GitHub repositories and answer questions with grounded citations.",
        version=__version__,
        lifespan=lifespan,
    )
    application.state.ready = False
    application.state.shutting_down = False
    application.state.shutdown_event = threading.Event()
    application.state.active_streams = 0
    application.state.active_streams_lock = threading.Lock()
    application.add_middleware(RequestIdMiddleware)
    allow_credentials = "*" not in settings.cors_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Session-Id", "Authorization"],
    )

    @application.middleware("http")
    async def enforce_request_size_limit(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_HTTP_REQUEST_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": "Request payload too large"},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header"},
                )
        return await call_next(request)

    @application.middleware("http")
    async def measure_query_request(request: Request, call_next):
        if request.url.path not in {"/api/query", "/api/repos/index"}:
            return await call_next(request)

        enabled = any(
            os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}
            for name in (
                "ENABLE_PROFILING",
                "PERFORMANCE_BENCHMARK_MODE",
            )
        )
        benchmark_mode = (
            os.getenv("PERFORMANCE_BENCHMARK_MODE", "").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        started_at = time.perf_counter()
        with capture_performance(
            enabled=enabled,
            benchmark_mode=benchmark_mode,
        ) as profile:
            try:
                return await call_next(request)
            finally:
                profile_duration_ms(
                    "api.request.total",
                    (time.perf_counter() - started_at) * 1000,
                )
                if enabled:
                    query_logger.info(
                        "%s",
                        fields(
                            operation="request_performance",
                            path=request.url.path,
                            metrics=json.dumps(profile.as_dict(), sort_keys=True),
                        ),
                    )

    return application


app = create_app()


def get_rag_system(request: Request) -> CodebaseRAGSystem:
    rag_system = getattr(request.app.state, "rag_system", None)
    if rag_system is None or not request.app.state.ready:
        raise HTTPException(status_code=503, detail="Service is starting")
    return rag_system


def require_session_id(x_session_id: Optional[str] = Header(None, alias="X-Session-Id")) -> str:
    if not x_session_id or not x_session_id.strip():
        raise HTTPException(status_code=400, detail="Missing session id")
    session_id = x_session_id.strip()
    if len(session_id) > 256 or any(ord(ch) < 32 or ch.isspace() for ch in session_id):
        raise HTTPException(status_code=400, detail="Invalid session id")
    return session_id


def require_proxy_secret(
    request: Request,
    x_proxy_secret: Optional[str] = Header(None, alias="X-Proxy-Secret"),
) -> None:
    configured_secret = getattr(request.app.state, "proxy_shared_secret", None)
    if not configured_secret:
        configured_secret = os.getenv("PROXY_SHARED_SECRET", "").strip() or None
    if configured_secret:
        if not x_proxy_secret or not hmac.compare_digest(
            x_proxy_secret.strip(), configured_secret
        ):
            raise HTTPException(status_code=403, detail="Forbidden")
        return

    rag_system = getattr(request.app.state, "rag_system", None)
    app_env = getattr(
        request.app.state,
        "app_env",
        getattr(rag_system, "app_env", os.getenv("APP_ENV", "local").strip().lower()),
    )
    settings = getattr(rag_system, "settings", None)
    inference_mode = getattr(
        request.app.state,
        "inference_mode",
        getattr(
            settings,
            "inference_mode",
            os.getenv("INFERENCE_MODE", "local").strip().lower(),
        ),
    )
    if app_env == "production" and inference_mode == "sagemaker":
        raise HTTPException(
            status_code=503,
            detail="Proxy authentication is not configured",
        )


def require_evaluation_capture(
    x_evaluation_token: Optional[str] = Header(None, alias="X-Evaluation-Token"),
) -> bool:
    """Enable sensitive per-request capture only with an explicit server-side token."""
    if not x_evaluation_token:
        return False
    enabled = os.getenv("EVALUATION_CAPTURE_ENABLED", "").strip().lower() in {
        "1", "true", "yes", "on"
    }
    configured_token = os.getenv("EVALUATION_CAPTURE_TOKEN", "").strip()
    if (
        not enabled
        or not configured_token
        or not hmac.compare_digest(x_evaluation_token.strip(), configured_token)
    ):
        raise HTTPException(status_code=403, detail="Forbidden")
    return True


@app.get("/")
async def root():
    return {"status": "online", "message": "Code Compass API is running"}


def _health(request: Request):
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(status_code=503, detail="Service is starting")
    return {"status": "ok"}


@app.get("/api/health")
async def health(request: Request):
    return _health(request)


@app.get("/ping")
@app.post("/ping")
async def sagemaker_health(request: Request):
    return _health(request)


@app.get("/api/repos", dependencies=[Depends(require_proxy_secret)])
async def list_repositories(
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    try:
        return rag_system.list_repositories_for_session(session_id)
    except SessionStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/repos/{repo_id}", dependencies=[Depends(require_proxy_secret)])
async def get_repository(
    repo_id: int,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    try:
        repo = rag_system.get_repository_for_session(repo_id, session_id)
    except SessionStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not repo:
        return JSONResponse(
            status_code=404,
            content={"detail": "Repository not found", "code": "session_expired"},
        )
    return repo


def _parse_rate_limit(env_name: str, default_limit: int) -> int:
    try:
        return int(os.getenv(env_name, str(default_limit)))
    except ValueError:
        return default_limit


def _enforce_rate_limit(
    bucket: str,
    session_id: str,
    rag_system: Optional[CodebaseRAGSystem] = None,
) -> None:
    if bucket == "index":
        session_limit = _parse_rate_limit("RATE_LIMIT_INDEX_PER_MINUTE", 30)
        global_limit = _parse_rate_limit("RATE_LIMIT_GLOBAL_INDEX_PER_MINUTE", 60)
    else:
        session_limit = _parse_rate_limit("RATE_LIMIT_QUERY_PER_MINUTE", 120)
        global_limit = _parse_rate_limit("RATE_LIMIT_GLOBAL_QUERY_PER_MINUTE", 300)

    cache = getattr(rag_system, "cache", None) if rag_system is not None else None
    if cache is not None and getattr(cache, "enabled", False):
        status_s, allowed_s = cache.check_rate_limit(bucket, session_id, session_limit)
        status_g, allowed_g = cache.check_rate_limit(
            f"{bucket}_global", "__global__", global_limit
        )
        if status_s == "ok" and status_g == "ok":
            if not allowed_s or not allowed_g:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded; please retry shortly",
                    headers={"Retry-After": "60"},
                )
            # Local per-replica safeguard in case Redis evicted rate-limit keys.
            if not _RATE_LIMITER.allow(
                f"{bucket}_replica_guard", "__global__", max(global_limit, 1)
            ):
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded; please retry shortly",
                    headers={"Retry-After": "60"},
                )
            return

        # Redis outage: fail conservatively with reduced per-replica limits rather than unlimited access.
        divisor = max(1, _parse_rate_limit("REDIS_OUTAGE_RATE_DIVISOR", 3))
        outage_session_limit = max(1, session_limit // divisor)
        outage_global_limit = max(1, global_limit // divisor)
        if not _RATE_LIMITER.allow(
            bucket, session_id, outage_session_limit
        ) or not _RATE_LIMITER.allow(
            f"{bucket}_global", "__global__", outage_global_limit
        ):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded during degraded session state; please retry shortly",
                headers={"Retry-After": "60"},
            )
        return

    if not _RATE_LIMITER.allow(bucket, session_id, session_limit) or not _RATE_LIMITER.allow(
        f"{bucket}_global", "__global__", global_limit
    ):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded; please retry shortly",
            headers={"Retry-After": "60"},
        )


@app.post("/api/repos/index", dependencies=[Depends(require_proxy_secret)])
async def queue_repository_index(
    body: RepoIndexRequest,
    background_tasks: BackgroundTasks,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    _enforce_rate_limit("index", session_id, rag_system)
    if not _acquire_capacity("index_submission", _INDEX_SEMAPHORE):
        raise HTTPException(
            status_code=503,
            detail="Indexing queue is busy; please retry shortly",
            headers={"Retry-After": "5"},
        )
    try:
        repo = rag_system.create_or_reset_repository(
            str(body.github_url), session_id, reindex=body.reindex
        )
        cache_hit = repo.status == "indexed" and repo.cache_hit
        job = None
        if repo.status != "indexed" or repo.reindex_requested:
            job = rag_system.submit_indexing_job(repo.id)
        payload = {
            "success": True,
            "message": (
                "Loaded the existing repository index"
                if cache_hit
                else "Repository indexing started"
            ),
            "repo": rag_system.get_repository_for_session(repo.id, session_id),
        }
        if job is not None:
            payload["job"] = job
        return payload
    except SessionStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        _release_capacity("index_submission", _INDEX_SEMAPHORE)


@app.get("/api/jobs/{job_id}", dependencies=[Depends(require_proxy_secret)])
async def get_indexing_job(
    job_id: str,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    try:
        job = rag_system.get_job_status(job_id, session_key=session_id)
    except SessionStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not job:
        raise HTTPException(status_code=404, detail="Indexing job not found")
    return job


@app.get("/api/metrics/cache", dependencies=[Depends(require_proxy_secret)])
async def get_cache_metrics(
    x_metrics_token: Optional[str] = Header(None, alias="X-Metrics-Token"),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    configured_token = os.getenv("METRICS_API_TOKEN", "").strip()
    if configured_token:
        if not x_metrics_token or not hmac.compare_digest(
            x_metrics_token.strip(), configured_token
        ):
            raise HTTPException(status_code=403, detail="Forbidden")
    elif getattr(rag_system, "app_env", "local") != "local":
        raise HTTPException(status_code=403, detail="Metrics endpoint disabled")
    payload = rag_system.get_cache_metrics()
    with _CAPACITY_LOCK:
        payload["runtime_api"] = dict(_CAPACITY_METRICS)
    return payload


@app.post("/api/query", dependencies=[Depends(require_proxy_secret)])
async def query_repository(
    body: QueryRequest,
    session_id: str = Depends(require_session_id),
    evaluation_capture: bool = Depends(require_evaluation_capture),
    x_idempotency_key: Optional[str] = Header(None, alias="X-Idempotency-Key"),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    _enforce_rate_limit("query", session_id, rag_system)
    if not _acquire_capacity("query", _QUERY_SEMAPHORE):
        raise HTTPException(
            status_code=503,
            detail="Query capacity is saturated; please retry shortly",
            headers={"Retry-After": "2"},
        )
    started_at = time.perf_counter()
    question = body.question.strip()
    req_id = (body.request_id or x_idempotency_key or "").strip() or None
    query_logger.info(
        "%s",
        fields(
            operation="query",
            repo_id=body.repo_id,
            question_chars=len(question),
            history_turns=len(body.history),
        ),
    )
    try:
        with profile_span("api.query_handler"):
            response = rag_system.answer_question(
                repo_id=body.repo_id,
                session_key=session_id,
                question=question,
                top_k=body.top_k,
                history=body.history,
                request_id=req_id,
                evaluation_capture=evaluation_capture,
            )
        query_logger.info(
            "%s",
            fields(
                retrieved=len(response.get("sources", [])),
                latency=f"{time.perf_counter() - started_at:.2f}s",
            ),
        )
        return response
    except SessionExpiredError as exc:
        return JSONResponse(
            status_code=404,
            content={"detail": str(exc), "code": "session_expired"},
        )
    except SessionStoreUnavailableError as exc:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc), "code": "session_store_unavailable"},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        error_logger.exception(
            "%s",
            fields(
                operation="query",
                message="Query failed",
                error_type=type(exc).__name__,
            ),
        )
        raise HTTPException(status_code=500, detail="Query failed") from exc
    finally:
        _release_capacity("query", _QUERY_SEMAPHORE)


def _encode_sse_frame(event_type: str, payload: Dict[str, Any]) -> bytes:
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_type}\ndata: {data}\n\n".encode("utf-8")


@app.post("/api/query/stream", dependencies=[Depends(require_proxy_secret)])
async def query_repository_stream(
    request: Request,
    body: QueryRequest,
    session_id: str = Depends(require_session_id),
    evaluation_capture: bool = Depends(require_evaluation_capture),
    x_idempotency_key: Optional[str] = Header(None, alias="X-Idempotency-Key"),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    _enforce_rate_limit("query", session_id, rag_system)
    if not _acquire_capacity("streaming", _QUERY_SEMAPHORE):
        raise HTTPException(
            status_code=503,
            detail="Query capacity is saturated; please retry shortly",
            headers={"Retry-After": "2"},
        )
    started_at = time.perf_counter()
    question = body.question.strip()
    if not question:
        _release_capacity("streaming", _QUERY_SEMAPHORE)
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    req_id = (body.request_id or x_idempotency_key or "").strip() or None
    query_logger.info(
        "%s",
        fields(
            operation="query_stream",
            repo_id=body.repo_id,
            question_chars=len(question),
            history_turns=len(body.history),
        ),
    )

    stream_timeout_seconds = max(
        10.0, float(os.getenv("QUERY_STREAM_TIMEOUT_SECONDS", "115.0"))
    )
    heartbeat_interval_seconds = max(
        2.0, float(os.getenv("QUERY_STREAM_HEARTBEAT_SECONDS", "10.0"))
    )
    queue_maxsize = max(8, int(os.getenv("QUERY_STREAM_QUEUE_MAXSIZE", "64")))

    loop = asyncio.get_running_loop()
    event_queue: asyncio.Queue = asyncio.Queue(maxsize=queue_maxsize)
    cancel_event = threading.Event()
    deadline = time.monotonic() + stream_timeout_seconds
    shutdown_event = getattr(request.app.state, "shutdown_event", None)

    streams_lock = getattr(request.app.state, "active_streams_lock", None)
    if streams_lock is not None:
        with streams_lock:
            request.app.state.active_streams = (
                getattr(request.app.state, "active_streams", 0) + 1
            )

    def _enqueue_blocking(item: tuple[str, Optional[Dict[str, Any]]]) -> bool:
        fut = asyncio.run_coroutine_threadsafe(event_queue.put(item), loop)
        while not cancel_event.is_set():
            try:
                fut.result(timeout=0.2)
                return True
            except concurrent.futures.TimeoutError:
                if time.monotonic() >= deadline or (
                    shutdown_event is not None and shutdown_event.is_set()
                ):
                    cancel_event.set()
                    fut.cancel()
                    return False
            except Exception:
                fut.cancel()
                return False
        fut.cancel()
        return False

    def _enqueue_sentinel():
        def _put_nowait_safe():
            if event_queue.full():
                try:
                    event_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                event_queue.put_nowait(("__end__", None))
            except asyncio.QueueFull:
                pass

        try:
            loop.call_soon_threadsafe(_put_nowait_safe)
        except RuntimeError:
            pass

    def _produce_stream():
        try:
            for event in rag_system.answer_question_stream(
                repo_id=body.repo_id,
                session_key=session_id,
                question=question,
                top_k=body.top_k,
                history=body.history,
                cancel_event=cancel_event,
                request_id=req_id,
                evaluation_capture=evaluation_capture,
            ):
                event_type = event.get("type", "status")
                if not _enqueue_blocking((event_type, event)):
                    break
        except SessionExpiredError as exc:
            if not cancel_event.is_set():
                _enqueue_blocking(
                    (
                        "error",
                        {
                            "type": "error",
                            "error": str(exc),
                            "code": "session_expired",
                            "incomplete": True,
                        },
                    )
                )
        except SessionStoreUnavailableError as exc:
            if not cancel_event.is_set():
                _enqueue_blocking(
                    (
                        "error",
                        {
                            "type": "error",
                            "error": str(exc),
                            "code": "session_store_unavailable",
                            "incomplete": True,
                        },
                    )
                )
        except ValueError as exc:
            if not cancel_event.is_set():
                _enqueue_blocking(
                    (
                        "error",
                        {
                            "type": "error",
                            "error": str(exc),
                            "code": "invalid_request",
                            "incomplete": True,
                        },
                    )
                )
        except Exception as exc:
            error_logger.exception(
                "%s",
                fields(
                    operation="query_stream",
                    message="Streaming query failed",
                    error_type=type(exc).__name__,
                ),
            )
            if not cancel_event.is_set():
                _enqueue_blocking(
                    (
                        "error",
                        {
                            "type": "error",
                            "error": "Query failed before completion.",
                            "code": "internal_error",
                            "incomplete": True,
                        },
                    )
                )
        finally:
            _enqueue_sentinel()

    worker_task = asyncio.create_task(asyncio.to_thread(_produce_stream))

    async def event_stream():
        last_sent_at = time.monotonic()
        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                if shutdown_event is not None and shutdown_event.is_set():
                    cancel_event.set()
                    yield _encode_sse_frame(
                        "error",
                        {
                            "type": "error",
                            "error": "Server is shutting down; please retry your request.",
                            "code": "server_shutdown",
                            "incomplete": True,
                        },
                    )
                    break
                now = time.monotonic()
                if now >= deadline:
                    cancel_event.set()
                    yield _encode_sse_frame(
                        "error",
                        {
                            "type": "error",
                            "error": "Streaming query exceeded timeout before completion.",
                            "code": "timeout",
                            "incomplete": True,
                        },
                    )
                    break

                try:
                    event_type, payload = await asyncio.wait_for(
                        event_queue.get(), timeout=0.5
                    )
                except asyncio.TimeoutError:
                    if time.monotonic() - last_sent_at >= heartbeat_interval_seconds:
                        yield b": heartbeat\n\n"
                        last_sent_at = time.monotonic()
                    continue

                if event_type == "__end__":
                    break
                yield _encode_sse_frame(event_type, payload or {})
                last_sent_at = time.monotonic()
                if event_type == "done" and payload:
                    query_logger.info(
                        "%s",
                        fields(
                            stream=True,
                            retrieved=len(payload.get("sources", [])),
                            latency=f"{time.perf_counter() - started_at:.2f}s",
                        ),
                    )
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        finally:
            cancel_event.set()
            try:
                await asyncio.wait_for(worker_task, timeout=2.0)
            except Exception:
                pass
            if streams_lock is not None:
                with streams_lock:
                    request.app.state.active_streams = max(
                        0, getattr(request.app.state, "active_streams", 1) - 1
                    )
            _release_capacity("streaming", _QUERY_SEMAPHORE)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/session/reset", dependencies=[Depends(require_proxy_secret)])
async def reset_session_chat(
    repo_id: Optional[int] = Query(None, ge=1),
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    """Clear temporary conversation state for New Chat without deleting persistent repo data."""
    try:
        rag_system.reset_conversation(session_id, repo_id=repo_id)
        return {"success": True}
    except SessionStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/session/history", dependencies=[Depends(require_proxy_secret)])
async def get_session_history(
    repo_id: int = Query(..., ge=1),
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    try:
        turns = rag_system.get_conversation_history(session_id, repo_id)
        return {"repo_id": repo_id, "history": turns}
    except SessionStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/session/end", dependencies=[Depends(require_proxy_secret)])
async def end_session(
    session_id: Optional[str] = Query(None, min_length=8, max_length=256),
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    resolved_session_id = (x_session_id or session_id or "").strip()
    if (
        len(resolved_session_id) < 8
        or len(resolved_session_id) > 256
        or any(ord(ch) < 32 or ch.isspace() for ch in resolved_session_id)
    ):
        raise HTTPException(status_code=400, detail="Missing or invalid session id")
    rag_system.end_session(resolved_session_id)
    return {"success": True}


@app.post("/invocations", dependencies=[Depends(require_proxy_secret)])
async def invoke(
    invocation: SageMakerInvocation,
    background_tasks: BackgroundTasks,
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    """Dispatch SageMaker's single inference route to the existing operations."""
    session_id = invocation.session_id.strip()
    payload = invocation.payload

    if invocation.action == "list_repositories":
        return rag_system.list_repositories_for_session(session_id)
    if invocation.action == "get_repository":
        try:
            repo_id = int(payload.get("repo_id", 0))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid repository id") from exc
        repo = rag_system.get_repository_for_session(repo_id, session_id)
        if not repo:
            raise HTTPException(status_code=404, detail="Repository not found")
        return repo
    if invocation.action == "index_repository":
        try:
            body = RepoIndexRequest.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail="Invalid indexing payload") from exc
        return await queue_repository_index(body, background_tasks, session_id, rag_system)
    if invocation.action == "query":
        try:
            body = QueryRequest.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail="Invalid query payload") from exc
        return await query_repository(body, session_id, rag_system)

    rag_system.end_session(session_id)
    return {"success": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server_app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
        reload=False,
        workers=1,
        access_log=False,
        log_level="warning",
    )
