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
from src.rag_system import CodebaseRAGSystem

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
    history: List[MessageTurn] = Field(default_factory=list, max_length=8)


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
    application.state.app_env = settings.app_env
    application.state.inference_mode = settings.inference_mode
    application.state.proxy_shared_secret = settings.proxy_shared_secret
    startup_logger.info("Application starting")
    application.state.rag_system = CodebaseRAGSystem(settings=settings)
    application.state.ready = True
    startup_logger.info("Application ready")
    try:
        yield
    finally:
        application.state.ready = False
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
    if len(session_id) > 256:
        raise HTTPException(status_code=400, detail="Session id is too long")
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
    return rag_system.list_repositories_for_session(session_id)


@app.get("/api/repos/{repo_id}", dependencies=[Depends(require_proxy_secret)])
async def get_repository(
    repo_id: int,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    repo = rag_system.get_repository_for_session(repo_id, session_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    return repo


def _parse_rate_limit(env_name: str, default_limit: int) -> int:
    try:
        return int(os.getenv(env_name, str(default_limit)))
    except ValueError:
        return default_limit


def _enforce_rate_limit(bucket: str, session_id: str) -> None:
    if bucket == "index":
        session_limit = _parse_rate_limit("RATE_LIMIT_INDEX_PER_MINUTE", 30)
        global_limit = _parse_rate_limit("RATE_LIMIT_GLOBAL_INDEX_PER_MINUTE", 60)
    else:
        session_limit = _parse_rate_limit("RATE_LIMIT_QUERY_PER_MINUTE", 120)
        global_limit = _parse_rate_limit("RATE_LIMIT_GLOBAL_QUERY_PER_MINUTE", 300)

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
    _enforce_rate_limit("index", session_id)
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
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}", dependencies=[Depends(require_proxy_secret)])
async def get_indexing_job(
    job_id: str,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    job = rag_system.get_job_status(job_id, session_key=session_id)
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
    return rag_system.get_cache_metrics()


@app.post("/api/query", dependencies=[Depends(require_proxy_secret)])
async def query_repository(
    body: QueryRequest,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    _enforce_rate_limit("query", session_id)
    started_at = time.perf_counter()
    question = body.question.strip()
    query_logger.info("question=%s", json.dumps(question, ensure_ascii=False))
    try:
        with profile_span("api.query_handler"):
            response = rag_system.answer_question(
                repo_id=body.repo_id,
                session_key=session_id,
                question=question,
                top_k=body.top_k,
                history=body.history,
            )
        query_logger.info(
            "%s",
            fields(
                retrieved=len(response.get("sources", [])),
                latency=f"{time.perf_counter() - started_at:.2f}s",
            ),
        )
        return response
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


def _encode_sse_frame(event_type: str, payload: Dict[str, Any]) -> bytes:
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_type}\ndata: {data}\n\n".encode("utf-8")


@app.post("/api/query/stream", dependencies=[Depends(require_proxy_secret)])
async def query_repository_stream(
    request: Request,
    body: QueryRequest,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    _enforce_rate_limit("query", session_id)
    started_at = time.perf_counter()
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    query_logger.info("stream_question=%s", json.dumps(question, ensure_ascii=False))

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

    def _enqueue_blocking(item: tuple[str, Optional[Dict[str, Any]]]) -> bool:
        fut = asyncio.run_coroutine_threadsafe(event_queue.put(item), loop)
        while not cancel_event.is_set():
            try:
                fut.result(timeout=0.2)
                return True
            except concurrent.futures.TimeoutError:
                if time.monotonic() >= deadline:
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
            ):
                event_type = event.get("type", "status")
                if not _enqueue_blocking((event_type, event)):
                    break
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

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/session/end", dependencies=[Depends(require_proxy_secret)])
async def end_session(
    session_id: Optional[str] = Query(None, min_length=8, max_length=256),
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    resolved_session_id = (x_session_id or session_id or "").strip()
    if len(resolved_session_id) < 8 or len(resolved_session_id) > 256:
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
