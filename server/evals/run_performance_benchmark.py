#!/usr/bin/env python3
"""Run opt-in local Code Compass performance benchmarks."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

SERVER_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVER_ROOT.parent
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.benchmark_utils import render_summary, summarize_latency


EVAL_SESSION_KEY = "phase1-performance-benchmark"
MEASURED_PACKAGES = (
    "boto3",
    "fastapi",
    "numpy",
    "qdrant-client",
    "torch",
    "transformers",
    "tree-sitter",
    "tree-sitter-languages",
    "uvicorn",
    "python-dotenv",
)
RELEVANT_ENVIRONMENT = (
    "EMBEDDING_MODEL_ID",
    "QWEN_EMBEDDING_BATCH_SIZE",
    "RERANKER_MODEL_ID",
    "RAG_RERANK_BATCH_SIZE",
    "RAG_SEARCH_MULTIPLIER",
    "RAG_DEEP_SEARCH_MULTIPLIER",
    "RAG_FINAL_SOURCE_LIMIT",
    "QDRANT_UPSERT_BATCH_SIZE",
    "QDRANT_TIMEOUT_SECONDS",
)


def _git_revision(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _gpu_summary() -> dict:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False}
    if result.returncode != 0:
        return {"available": False}
    devices = []
    for line in result.stdout.splitlines():
        name, total_mib, used_mib = (part.strip() for part in line.split(",", 2))
        devices.append(
            {
                "name": name,
                "memory_total_mib": int(total_mib),
                "memory_used_mib": int(used_mib),
            }
        )
    return {"available": bool(devices), "devices": devices}


def _torch_summary() -> dict:
    try:
        import torch

        return {
            "runtime_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "peak_cuda_memory_allocated_bytes": (
                torch.cuda.max_memory_allocated()
                if torch.cuda.is_available()
                else None
            ),
        }
    except Exception as exc:
        return {"runtime_import_error": type(exc).__name__}


def _environment_summary() -> dict:
    packages = {}
    for package in MEASURED_PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None

    max_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_bytes = max_rss if sys.platform == "darwin" else max_rss * 1024
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "repository_revision": _git_revision(REPOSITORY_ROOT),
        "packages": packages,
        "torch_runtime": _torch_summary(),
        "gpu": _gpu_summary(),
        "peak_process_rss_bytes": peak_rss_bytes,
    }


def _safe_configuration(rag_system) -> dict:
    settings = rag_system.settings
    embedder = rag_system.embedder
    embed_model = getattr(embedder, "model", None)
    reranker = getattr(rag_system.hybrid_search, "reranker", None)
    return {
        "qdrant_collection": rag_system.vector_store.collection_name,
        "qdrant_configured": bool(settings.qdrant_url),
        "qdrant_connected": True,
        "qdrant_upsert_batch_size": rag_system.vector_store.upsert_batch_size,
        "qdrant_timeout_seconds": rag_system.vector_store.timeout_seconds,
        "redis_configured": bool(settings.redis_url),
        "inference_mode": settings.inference_mode,
        "embedding_model": getattr(embedder, "model_name", settings.embedding_model_id),
        "embedding_model_revision": getattr(
            getattr(embed_model, "config", None),
            "_commit_hash",
            None,
        ),
        "embedding_device": getattr(embedder, "device", "remote"),
        "embedding_batch_size": getattr(
            embedder,
            "batch_size",
            getattr(embedder, "embedding_batch_size", settings.embedding_batch_size),
        ),
        "embedding_dimension": embedder.get_embedding_dim(),
        "reranker_model": rag_system.hybrid_search.reranker_model_name,
        "reranker_model_revision": getattr(
            getattr(reranker, "config", None),
            "_commit_hash",
            None,
        ),
        "reranker_device": rag_system.hybrid_search.device,
        "reranker_batch_size": rag_system.hybrid_search.rerank_batch_size,
        "bedrock_model": settings.bedrock_model_id,
        "bedrock_region": settings.aws_region,
        "environment": {
            name: os.getenv(name)
            for name in RELEVANT_ENVIRONMENT
            if os.getenv(name) is not None
        },
        "retrieval_parameters": {
            "top_k": 8,
            "search_multiplier": int(os.getenv("RAG_SEARCH_MULTIPLIER", "4")),
            "deep_search_multiplier": int(
                os.getenv("RAG_DEEP_SEARCH_MULTIPLIER", "8")
            ),
            "final_source_limit": int(os.getenv("RAG_FINAL_SOURCE_LIMIT", "8")),
        },
    }


def _load_eval_components():
    from evals.run_eval import (
        EVAL_SET_PATH,
        TOP_K,
        evaluate_case,
        load_eval_set,
        summarize_by_repository,
        validate_eval_set,
    )
    from src.rag_system import CodebaseRAGSystem

    return (
        EVAL_SET_PATH,
        TOP_K,
        evaluate_case,
        load_eval_set,
        summarize_by_repository,
        validate_eval_set,
        CodebaseRAGSystem,
    )


def _prepare_repositories(
    rag_system,
    repositories: list[dict],
    cache_state: str,
    allow_indexing: bool,
    benchmark_mode: bool,
) -> tuple[dict, list[dict]]:
    from src.performance import capture_performance

    states = {}
    setup_records = []
    for repo_number, definition in enumerate(repositories, start=1):
        started_at = time.perf_counter()
        with capture_performance(
            enabled=True,
            benchmark_mode=benchmark_mode,
        ) as profile:
            if cache_state == "cold":
                if not allow_indexing:
                    raise RuntimeError(
                        "Cold/reindex workloads require --allow-indexing because they "
                        "clone repositories and write to the configured Qdrant collection."
                    )
                repo = rag_system.create_or_reset_repository(
                    definition["github_url"],
                    EVAL_SESSION_KEY,
                    reindex=True,
                )
                rag_system.index_repository(repo.id)
                state = rag_system.get_repository_for_session(
                    repo.id,
                    EVAL_SESSION_KEY,
                )
                if not state or state["status"] != "indexed":
                    detail = (
                        state.get("error_message")
                        if state
                        else "repository disappeared"
                    )
                    raise RuntimeError(
                        f"Indexing {definition['id']} failed: {detail}"
                    )
                repo_id = repo.id
            else:
                repo_id = rag_system.restore_repository_from_cache(
                    definition["github_url"],
                    EVAL_SESSION_KEY,
                    repo_number,
                )
                if repo_id is None:
                    if not allow_indexing:
                        raise RuntimeError(
                            f"No cached index exists for {definition['id']}. "
                            "Index explicitly with --allow-indexing."
                        )
                    repo = rag_system.create_or_reset_repository(
                        definition["github_url"],
                        EVAL_SESSION_KEY,
                    )
                    rag_system.index_repository(repo.id)
                    state = rag_system.get_repository_for_session(
                        repo.id,
                        EVAL_SESSION_KEY,
                    )
                    if not state or state["status"] != "indexed":
                        detail = (
                            state.get("error_message")
                            if state
                            else "repository disappeared"
                        )
                        raise RuntimeError(
                            f"Indexing {definition['id']} failed: {detail}"
                        )
                    repo_id = repo.id

        repo = rag_system.repositories[repo_id]
        states[definition["id"]] = {
            "repo_id": repo_id,
            "repository_key": repo.repository_key,
            "source_revision": repo.source_revision,
            "branch": repo.branch,
            "cache_hit": repo.cache_hit,
            "chunk_count": repo.chunk_count,
            "file_count": repo.file_count,
        }
        setup_records.append(
            {
                "repository": definition["id"],
                "duration_ms": (time.perf_counter() - started_at) * 1000,
                "cache_state": "reindexed" if cache_state == "cold" else "cache_load",
                "source_revision": repo.source_revision,
                "profile": profile.as_dict(),
            }
        )
    return states, setup_records


def _selected_cases(eval_set: dict, repository_ids: set[str], query_id: str | None,
                    query_set: str) -> list[dict]:
    cases = []
    for repository in eval_set["repositories"]:
        if repository_ids and repository["id"].lower() not in repository_ids:
            continue
        for case in repository["cases"]:
            if query_id and case.get("id") != query_id:
                continue
            cases.append({**case, "repo": repository["id"]})
    if not cases:
        raise ValueError("No evaluation cases match the requested repository/query.")
    if query_set == "single":
        return cases[:1]
    return cases


def _run_case(rag_system, case: dict, repo_states: dict, args):
    repo_state = repo_states[case["repo"]]
    if args.mode in {"retrieval", "generation"}:
        return rag_system.answer_question(
            repo_id=repo_state["repo_id"],
            session_key=EVAL_SESSION_KEY,
            question=case["question"],
            top_k=8,
            history=case.get("turns", []),
            retrieval_only=args.mode == "retrieval",
            debug_retrieval=args.mode == "retrieval",
        )
    if args.mode == "embedding":
        rag_system.embedder.embed_batch(
            [case["question"]] * args.microbatch_size,
        )
        return {"chunks": args.microbatch_size}
    if args.mode == "reranker":
        chunks = rag_system.repo_chunks[repo_state["repo_id"]]
        candidates = chunks[: args.rerank_candidates]
        if not candidates:
            raise RuntimeError("The selected repository has no cached chunks.")
        return {
            "candidates": len(
                rag_system.hybrid_search.rerank(
                    case["question"],
                    candidates,
                    top_k=len(candidates),
                )
            )
        }
    raise ValueError(f"Unsupported measured mode: {args.mode}")


def _run_concurrency(rag_system, cases, repo_states, args, clients: int) -> dict:
    from src.performance import capture_performance

    total_cases = len(cases)
    durations = []
    errors = 0
    warmup_errors = 0
    profiles = []
    records = []
    lock = threading.Lock()
    warmup_barrier = threading.Barrier(clients + 1)

    def worker(client_id: int):
        nonlocal errors, warmup_errors
        local_records = []
        warmup_count = args.warmup * total_cases
        measured_count = args.iterations * total_cases
        loop_count = warmup_count + measured_count

        def invoke(case):
            started_at = time.perf_counter()
            with capture_performance(
                enabled=True,
                benchmark_mode=args.benchmark_cuda_timing,
            ) as profile:
                try:
                    result = _run_case(
                        rag_system,
                        case,
                        repo_states,
                        args,
                    )
                    succeeded = True
                    error_type = None
                except Exception as exc:
                    result = None
                    succeeded = False
                    error_type = type(exc).__name__
            duration_ms = (time.perf_counter() - started_at) * 1000
            return duration_ms, succeeded, error_type, profile.as_dict()

        for iteration in range(warmup_count):
            case = cases[(client_id * loop_count + iteration) % total_cases]
            _, succeeded, _, _ = invoke(case)
            if not succeeded:
                with lock:
                    warmup_errors += 1

        warmup_barrier.wait()
        for iteration in range(measured_count):
            case = cases[
                (client_id * loop_count + warmup_count + iteration) % total_cases
            ]
            duration_ms, succeeded, error_type, profile = invoke(case)
            local_records.append(
                {
                    "duration_ms": duration_ms if succeeded else None,
                    "error_type": error_type,
                    "profile": profile,
                    "case_id": case.get("id"),
                    "repo": case.get("repo"),
                }
            )
        with lock:
            for record in local_records:
                if record["duration_ms"] is None:
                    errors += 1
                else:
                    durations.append(record["duration_ms"])
                profiles.append(record["profile"])
                records.append(record)

    with ThreadPoolExecutor(max_workers=clients) as executor:
        futures = [executor.submit(worker, client) for client in range(clients)]
        warmup_barrier.wait()
        started_all = time.perf_counter()
        for future in as_completed(futures):
            future.result()
    elapsed_seconds = time.perf_counter() - started_all
    summary = summarize_latency(
        durations,
        elapsed_seconds=elapsed_seconds,
        errors=errors,
    )
    summary["clients"] = clients
    summary["warmup_error_count"] = warmup_errors
    summary["profiles"] = profiles
    summary["case_results"] = [
        {
            "case_id": record["case_id"],
            "repo": record["repo"],
            "error_type": record["error_type"],
        }
        for record in records
    ]
    return summary


def _run_mixed(rag_system, repositories, cases, repo_states, args):
    from src.performance import capture_performance

    if not args.allow_indexing:
        raise RuntimeError("Mixed indexing/query workloads require --allow-indexing.")
    index_definition = repositories[0]
    index_started = time.perf_counter()

    def index_one():
        with capture_performance(
            enabled=True,
            benchmark_mode=args.benchmark_cuda_timing,
        ) as profile:
            repository = rag_system.create_or_reset_repository(
                index_definition["github_url"],
                EVAL_SESSION_KEY,
                reindex=True,
            )
            rag_system.index_repository(repository.id)
            state = rag_system.get_repository_for_session(
                repository.id,
                EVAL_SESSION_KEY,
            )
            if not state or state["status"] != "indexed":
                detail = (
                    state.get("error_message")
                    if state
                    else "repository disappeared"
                )
                raise RuntimeError(f"Mixed workload indexing failed: {detail}")
        return {
            "repository": index_definition["id"],
            "duration_ms": (time.perf_counter() - index_started) * 1000,
            "source_revision": rag_system.repositories[repository.id].source_revision,
            "profile": profile.as_dict(),
        }

    query_cases = [
        case for case in cases if case["repo"] != index_definition["id"]
    ] or cases
    with ThreadPoolExecutor(max_workers=1) as executor:
        index_future = executor.submit(index_one)
        query_result = _run_concurrency(
            rag_system,
            query_cases,
            repo_states,
            args,
            max(args.clients),
        )
        index_result = index_future.result()
    return {"indexing": index_result, "queries": query_result}


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("retrieval", "generation", "embedding", "reranker", "indexing", "mixed"),
        default="retrieval",
    )
    parser.add_argument("--query-set", choices=("single", "120"), default="120")
    parser.add_argument("--query-id")
    parser.add_argument("--repositories", help="Comma-separated evaluation repository ids.")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--clients", default="1,2,4,8")
    parser.add_argument("--cache-state", choices=("warm", "cold"), default="warm")
    parser.add_argument("--allow-indexing", action="store_true")
    parser.add_argument("--generation-provider", choices=("mock", "bedrock"), default="mock")
    parser.add_argument("--allow-paid-bedrock", action="store_true")
    parser.add_argument("--benchmark-cuda-timing", action="store_true")
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--rerank-candidates", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("--warmup must be >= 0 and --iterations must be >= 1")
    try:
        args.clients = [int(value) for value in args.clients.split(",")]
    except ValueError:
        parser.error("--clients must be a comma-separated list of positive integers")
    if not args.clients or any(client <= 0 for client in args.clients):
        parser.error("--clients must contain positive integers")
    if args.mode in {"cold", "indexing"} and not args.allow_indexing:
        parser.error("Indexing workloads require --allow-indexing")
    if args.cache_state == "cold" and not args.allow_indexing:
        parser.error("--cache-state cold requires --allow-indexing")
    if args.mode == "generation" and args.generation_provider == "bedrock":
        if not args.allow_paid_bedrock:
            parser.error(
                "Real Bedrock generation can incur charges; add --allow-paid-bedrock "
                "only after approval."
            )
    if args.mode == "mixed" and not args.allow_indexing:
        parser.error("Mixed indexing/query workloads require --allow-indexing")
    if args.mode == "mixed" and args.cache_state == "cold":
        parser.error(
            "Mixed workloads use warm cached repositories for queries; do not combine "
            "--mode mixed with --cache-state cold."
        )
    return args


def run():
    args = _parse_args()
    from dotenv import load_dotenv

    load_dotenv(SERVER_ROOT / ".env")
    # Match the existing retrieval evaluation's isolated collection.
    os.environ["QDRANT_COLLECTION"] = os.getenv(
        "QDRANT_EVAL_COLLECTION",
        "code_compass_eval_qwen3_embedding_0_6b_last_token_cache_v2",
    )
    (
        eval_set_path,
        top_k,
        evaluate_case,
        load_eval_set,
        summarize_by_repository,
        validate_eval_set,
        CodebaseRAGSystem,
    ) = _load_eval_components()
    eval_set = load_eval_set()
    validation_errors = validate_eval_set(eval_set["repositories"])
    if validation_errors:
        raise RuntimeError("Evaluation set validation failed: " + "; ".join(validation_errors))
    repository_ids = {
        value.strip().lower()
        for value in (args.repositories or "").split(",")
        if value.strip()
    }
    repositories = [
        item
        for item in eval_set["repositories"]
        if not repository_ids or item["id"].lower() in repository_ids
    ]
    if not repositories:
        raise RuntimeError("No repositories matched --repositories.")
    if args.mode == "mixed" and len(repositories) < 2:
        raise RuntimeError(
            "Mixed indexing/query workloads require at least two repositories so "
            "queries can run against an index separate from the one being rebuilt."
        )
    cases = _selected_cases(
        eval_set,
        {item["id"].lower() for item in repositories},
        args.query_id,
        args.query_set,
    )

    rag_system = CodebaseRAGSystem()
    try:
        if args.mode == "indexing":
            args.cache_state = "cold"
        repo_states, setup_records = _prepare_repositories(
            rag_system,
            repositories,
            args.cache_state,
            args.allow_indexing,
            args.benchmark_cuda_timing,
        )
        if args.mode == "generation" and args.generation_provider == "mock":
            from src.performance import profile_span

            def mock_generation(system_prompt, user_prompt, trace=None):
                with profile_span("generation.mock_bedrock"):
                    return "The retrieved implementation provides the relevant behavior. [1]", "stop"

            rag_system._generate_markdown_response = mock_generation

        results = []
        if args.mode == "mixed":
            results.append(
                _run_mixed(
                    rag_system,
                    repositories,
                    cases,
                    repo_states,
                    args,
                )
            )
        elif args.mode == "indexing":
            results = setup_records
        else:
            for client_count in args.clients:
                results.append(
                    _run_concurrency(
                        rag_system,
                        cases,
                        repo_states,
                        args,
                        client_count,
                    )
                )

        quality_report = None
        if args.mode == "retrieval" and args.query_set == "120":
            quality_records = [
                evaluate_case(
                    rag_system,
                    repo_states[case["repo"]]["repo_id"],
                    repo_states[case["repo"]]["repository_key"],
                    case,
                    session_key=EVAL_SESSION_KEY,
                )
                for case in cases
            ]
            from evals.metrics import summarize_comparison

            comparable_records = [
                {
                    "vector_only": record["metrics"]["vector_only"],
                    "hybrid_rerank": record["metrics"]["hybrid_rerank"],
                }
                for record in quality_records
            ]
            quality_report = {
                "query_count": len(quality_records),
                "overall": summarize_comparison(comparable_records),
                "per_repository": summarize_by_repository(quality_records),
                "excluded_from_latency_measurements": True,
            }

        output = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "measurement_kind": (
                "mocked_full_generation"
                if args.mode == "generation" and args.generation_provider == "mock"
                else args.mode
            ),
            "configuration": {
                "mode": args.mode,
                "query_set": args.query_set,
                "warmup_iterations_per_case_per_client": args.warmup,
                "measured_iterations_per_case_per_client": args.iterations,
                "clients": args.clients,
                "cache_state": args.cache_state,
                "generation_provider": (
                    args.generation_provider
                    if args.mode == "generation"
                    else None
                ),
                "benchmark_cuda_timing": args.benchmark_cuda_timing,
                "top_k": top_k,
                "evaluation_set": str(eval_set_path),
                "evaluation_query_count": len(cases),
                "repository_cache_setup": setup_records,
                "repositories": repo_states,
                "models_and_runtime": _safe_configuration(rag_system),
            },
            "environment": _environment_summary(),
            "cache_metrics": rag_system.get_cache_metrics(),
            "results": results,
            "retrieval_quality": quality_report,
            "memory": {
                "peak_process_rss_bytes": (
                    int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    * (1 if sys.platform == "darwin" else 1024)
                ),
                "gpu": _gpu_summary(),
            },
        }
        output_path = args.output or (
            SERVER_ROOT
            / "evals"
            / "results"
            / f"performance_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"Benchmark JSON: {output_path}")
        for result in results:
            if "latency_ms" in result:
                print(render_summary(result))
            elif "repository" in result and "duration_ms" in result:
                print(
                    f"index repository={result['repository']} "
                    f"duration={result['duration_ms']:.1f}ms "
                    f"revision={result['source_revision'] or 'unknown'}"
                )
            elif "indexing" in result:
                indexing = result["indexing"]
                print(
                    f"mixed index repository={indexing['repository']} "
                    f"duration={indexing['duration_ms']:.1f}ms"
                )
                print(render_summary(result["queries"]))
        return output
    finally:
        rag_system.reset_session_state()
        rag_system.close()


if __name__ == "__main__":
    run()
