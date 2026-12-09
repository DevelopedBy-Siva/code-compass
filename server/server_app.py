import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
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
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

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


@app.get("/api/repos")
async def list_repositories(
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    return rag_system.list_repositories_for_session(session_id)


@app.get("/api/repos/{repo_id}")
async def get_repository(
    repo_id: int,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    repo = rag_system.get_repository_for_session(repo_id, session_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    return repo


@app.post("/api/repos/index")
async def queue_repository_index(
    body: RepoIndexRequest,
    background_tasks: BackgroundTasks,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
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


@app.get("/api/jobs/{job_id}")
async def get_indexing_job(
    job_id: str,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    job = rag_system.get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Indexing job not found")
    return job


@app.get("/api/metrics/cache")
async def get_cache_metrics(
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    return rag_system.get_cache_metrics()


@app.post("/api/query")
async def query_repository(
    body: QueryRequest,
    session_id: str = Depends(require_session_id),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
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


@app.post("/api/session/end")
async def end_session(
    session_id: str = Query(..., min_length=8),
    rag_system: CodebaseRAGSystem = Depends(get_rag_system),
):
    rag_system.end_session(session_id)
    return {"success": True}


@app.post("/invocations")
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
