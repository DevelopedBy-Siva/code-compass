"""Profile application retrieval against the pinned Phase 2C corpus, read-only."""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import math
import os
import platform
import pstats
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path


SERVER_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVER_ROOT.parent
EVAL_SET_PATH = Path(__file__).with_name("sample_eval_set.json")
PHASE2C_RESULT_PATH = SERVER_ROOT / "evals/results/phase2c_retrieval_results.json"
DEFAULT_MANIFEST_PATH = SERVER_ROOT / "evals/fixtures/phase2c_corpus_manifest.json"
SESSION_KEY = "phase3a-retrieval-profile"
TOP_K = 8
DEFAULT_SAMPLE_SIZE = 12
PROFILED_SOURCE_FILES = (
    "server/src/rag_system.py",
    "server/src/hybrid_search.py",
    "server/src/vector_store.py",
    "server/src/performance.py",
    "server/evals/run_phase3a_retrieval_profile.py",
)

if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_rss_bytes() -> int:
    try:
        with open("/proc/self/statm", encoding="ascii") as statm:
            resident_pages = int(statm.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage if sys.platform == "darwin" else usage * 1024)


class _RssSampler:
    def __init__(self) -> None:
        self.baseline = _read_rss_bytes()
        self.peak = self.baseline
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, _read_rss_bytes())
            self._stop.wait(0.02)

    def __enter__(self) -> "_RssSampler":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, _read_rss_bytes())


class _GpuSampler:
    def __init__(self) -> None:
        self.command = shutil.which("nvidia-smi")
        self.samples: list[dict[str, int]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        if not self.command:
            return
        while not self._stop.is_set():
            try:
                output = subprocess.run(
                    [
                        self.command,
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=2,
                )
                if output.returncode == 0:
                    first_line = output.stdout.strip().splitlines()[0]
                    utilization, memory_mib = (
                        int(value.strip()) for value in first_line.split(",", 1)
                    )
                    self.samples.append(
                        {
                            "utilization_percent": utilization,
                            "memory_used_mib": memory_mib,
                        }
                    )
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                pass
            self._stop.wait(1.0)

    def __enter__(self) -> "_GpuSampler":
        if self.command:
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        if self.command:
            self._stop.set()
            self._thread.join()

    def as_dict(self) -> dict:
        return {
            "available": bool(self.command and self.samples),
            "scope": "host-wide; not attributable to this process",
            "sample_count": len(self.samples),
            "utilization_percent": _distribution(
                [item["utilization_percent"] for item in self.samples]
            ),
            "memory_used_mib": _distribution(
                [item["memory_used_mib"] for item in self.samples]
            ),
        }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
    return round(ordered[index], 3)


def _distribution(values: list[float]) -> dict:
    if not values:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "count": len(values),
        "min": round(min(values), 3),
        "mean": round(statistics.fmean(values), 3),
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "p99": _percentile(values, 99),
        "max": round(max(values), 3),
    }


def _safe_error(exc: Exception) -> dict:
    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    return {"type": type(exc).__name__, "status_code": status_code}


def _count_query_errors(records: list[dict]) -> int:
    return sum(bool(record.get("error")) for record in records)


def _per_query_result(result: dict) -> dict:
    return {
        "schema_version": 1,
        "status": result["status"],
        "created_at": result["created_at"],
        "evaluation_set_sha256": result["evaluation_set_sha256"],
        "qdrant_collection": result["qdrant_collection"],
        "repositories": result["repositories"],
        "configuration": result["configuration"],
        "sample_policy": result["sample_policy"],
        "per_query_stage_timings": result["queries"],
        "historical_empty_result_queries": result[
            "historical_empty_result_queries"
        ],
        "stage_percentiles": result["stage_percentiles"],
        "query_latency_ms": result["query_latency_ms"],
        "error_count": result["error_count"],
    }


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    numerator = sum(
        (a - left_mean) * (b - right_mean) for a, b in zip(left, right)
    )
    left_ss = sum((value - left_mean) ** 2 for value in left)
    right_ss = sum((value - right_mean) ** 2 for value in right)
    denominator = math.sqrt(left_ss * right_ss)
    return round(numerator / denominator, 4) if denominator else None


def _load_phase2_inputs(manifest_path: Path) -> tuple[dict, dict, dict, dict]:
    from evals.run_phase2c_retrieval_validation import (
        EVAL_SET_PATH as PINNED_EVAL_SET_PATH,
        _load_inputs,
    )

    pins, evaluation_set, repositories = _load_inputs()
    if PINNED_EVAL_SET_PATH != EVAL_SET_PATH:
        raise RuntimeError("Phase 2C and Phase 3A evaluation paths differ")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "ready"
        or manifest.get("evaluation_set_sha256") != _sha256(EVAL_SET_PATH)
        or manifest.get("query_count") != 120
    ):
        raise RuntimeError("Phase 2C corpus manifest does not match the pinned dataset")
    if set(manifest.get("repositories", {})) != set(pins["repositories"]):
        raise RuntimeError("Phase 2C corpus manifest repository set changed")
    return pins, evaluation_set, repositories, manifest


def _phase2c_records() -> tuple[list[dict], dict[str, dict]]:
    result = json.loads(PHASE2C_RESULT_PATH.read_text(encoding="utf-8"))
    if result.get("status") != "complete":
        raise RuntimeError("Phase 2C retrieval results are not complete")
    if len(result.get("per_query_results", [])) != 120:
        raise RuntimeError("Phase 2C results do not contain all 120 queries")
    by_id = {}
    for query in result["per_query_results"]:
        config_b = query.get("configurations", {}).get("B", {})
        latency = config_b.get("retrieval_latency_ms")
        if latency is None:
            raise RuntimeError("Phase 2C B latency is missing for a query")
        by_id[query["id"]] = {
            "repo": query["repo"],
            "latency_ms": float(latency),
            "ranking": query.get("configurations", {}).get("B", {}).get("ranking", []),
            "result": query.get("configurations", {}).get("B", {}),
        }
    return result["per_query_results"], by_id


def _stratified_samples(
    repositories: dict,
    phase2c_by_id: dict[str, dict],
    sample_size: int,
) -> tuple[dict[str, list[dict]], list[dict]]:
    selected: dict[str, list[dict]] = {}
    clarify_cases = []
    for repository in repositories.values():
        repo_id = repository["id"]
        ordered = []
        for case in repository["cases"]:
            previous = phase2c_by_id[case.get("id", case["question"])]
            if not previous["ranking"]:
                clarify_cases.append(
                    {
                        "repo": repo_id,
                        "case": case,
                        "phase2c_latency_ms": previous["latency_ms"],
                    }
                )
                continue
            ordered.append(
                (
                    previous["latency_ms"],
                    case,
                )
            )
        ordered.sort(key=lambda item: item[0])
        if len(ordered) < sample_size:
            raise RuntimeError(f"Too few retrieval queries in {repo_id} for sampling")
        indices = sorted(
            {
                round(index * (len(ordered) - 1) / (sample_size - 1))
                for index in range(sample_size)
            }
        )
        if len(indices) != sample_size:
            raise RuntimeError(f"Stratified sampling failed for {repo_id}")
        selected[repo_id] = [
            {
                "repo": repo_id,
                "case": ordered[index][1],
                "phase2c_latency_ms": ordered[index][0],
                "latency_stratum": index + 1,
            }
            for index in indices
        ]
    if len(clarify_cases) != 8:
        raise RuntimeError(
            f"Expected eight historical empty results; found {len(clarify_cases)}"
        )
    return selected, clarify_cases


def _rss_peak(torch) -> dict:
    available = bool(torch.cuda.is_available())
    return {
        "process_rss_bytes": _read_rss_bytes(),
        "process_peak_rss_bytes": (
            int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            * (1 if sys.platform == "darwin" else 1024)
        ),
        "gpu_peak_allocated_bytes": (
            int(torch.cuda.max_memory_allocated()) if available else None
        ),
        "gpu_peak_reserved_bytes": (
            int(torch.cuda.max_memory_reserved()) if available else None
        ),
    }


def _run_query(
    system,
    repository_id: int,
    repo_id: str,
    case: dict,
    torch,
) -> dict:
    from src.performance import capture_performance, profile_span

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rss_sampler = _RssSampler()
    started = time.perf_counter()
    cpu_started = time.process_time()
    try:
        with rss_sampler:
            with capture_performance(benchmark_mode=True) as measured:
                with profile_span("query.total"):
                    answer = system.answer_question(
                        repo_id=repository_id,
                        session_key=SESSION_KEY,
                        question=case["question"],
                        top_k=TOP_K,
                        history=case.get("turns", []),
                        retrieval_only=True,
                        debug_retrieval=False,
                    )
        wall_ms = (time.perf_counter() - started) * 1000
        cpu_ms = (time.process_time() - cpu_started) * 1000
        profile_data = measured.as_dict()
    except Exception as exc:
        return {
            "id": case.get("id", "unknown"),
            "repo": repo_id,
            "error": _safe_error(exc),
            "retrieval_latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }

    values = profile_data["values"]
    durations = profile_data["durations"]
    source_count = len(answer.get("sources", []))
    return {
        "id": case.get("id", "unknown"),
        "repo": repo_id,
        "route": values.get("query.conversation_route"),
        "source_count": source_count,
        "retrieval_latency_ms": round(wall_ms, 3),
        "process_cpu_ms": round(cpu_ms, 3),
        "process_cpu_cores_used": round(cpu_ms / wall_ms, 3) if wall_ms else None,
        "rss": {
            "baseline_bytes": rss_sampler.baseline,
            "peak_bytes": rss_sampler.peak,
            "peak_delta_bytes": max(0, rss_sampler.peak - rss_sampler.baseline),
            **_rss_peak(torch),
        },
        "gpu_memory": {
            "peak_allocated_bytes": (
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available()
                else None
            ),
            "peak_reserved_bytes": (
                int(torch.cuda.max_memory_reserved())
                if torch.cuda.is_available()
                else None
            ),
        },
        "stage_durations": durations,
        "counters": {
            key: value
            for key, value in profile_data["counters"].items()
            if isinstance(value, (int, float))
        },
        "observations": {
            key: value
            for key, value in values.items()
            if key
            in {
                "query.conversation_route",
                "embedding.input_tokens",
                "embedding.input_text_count",
                "embedding.batch_size",
                "embedding.device",
                "retrieval.candidates_dense",
                "retrieval.candidates_bm25",
                "retrieval.candidates_fused",
                "retrieval.candidates_reranked",
                "retrieval.candidates_selected",
                "retrieval.path_chunks_scanned",
                "retrieval.path_positive_candidates",
                "retrieval.path_candidates_after_deduplication",
                "retrieval.bm25_corpus_chunks_scored",
                "retrieval.bm25_index_cache_hit",
                "retrieval.bm25_candidate_count",
                "retrieval.rrf_candidate_count",
                "qdrant.query_points.returned_points",
                "qdrant.query_points.limit",
                "qdrant.query_points.with_payload",
                "qdrant.query_points.wall_ms",
                "qdrant.query_points.cpu_ms",
                "qdrant.query_points.non_cpu_wait_ms",
                "reranker.input_token_lengths",
            }
        },
    }


def _profile_cpu(system, repository_id: int, repo_id: str, case: dict) -> dict:
    started = time.perf_counter()
    cpu_started = time.process_time()
    error = None
    profile = cProfile.Profile(timer=time.process_time)
    profile.enable()
    try:
        system.answer_question(
            repo_id=repository_id,
            session_key=SESSION_KEY,
            question=case["question"],
            top_k=TOP_K,
            history=case.get("turns", []),
            retrieval_only=True,
            debug_retrieval=False,
        )
    except Exception as exc:
        error = _safe_error(exc)
    finally:
        profile.disable()
    wall_ms = (time.perf_counter() - started) * 1000
    cpu_ms = (time.process_time() - cpu_started) * 1000
    stats = pstats.Stats(profile)
    functions = []
    for (filename, line, name), (primitive, calls, total, cumulative, _) in sorted(
        stats.stats.items(),
        key=lambda item: item[1][3],
        reverse=True,
    )[:30]:
        functions.append(
            {
                "file": Path(filename).name,
                "line": line,
                "function": name,
                "primitive_calls": primitive,
                "calls": calls,
                "self_cpu_ms": round(total * 1000, 3),
                "cumulative_cpu_ms": round(cumulative * 1000, 3),
            }
        )
    return {
        "id": case.get("id", "unknown"),
        "repo": repo_id,
        "profiler_overhead_included": True,
        "wall_ms": round(wall_ms, 3),
        "process_cpu_ms": round(cpu_ms, 3),
        "error": error,
        "top_cumulative_functions": functions,
    }


def _profile_gpu(system, repository_id: int, repo_id: str, case: dict, torch) -> dict:
    if not torch.cuda.is_available():
        return {"available": False, "reason": "CUDA unavailable"}
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    started = time.perf_counter()
    error = None
    try:
        with profile(
            activities=activities,
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        ) as profiler:
            system.answer_question(
                repo_id=repository_id,
                session_key=SESSION_KEY,
                question=case["question"],
                top_k=TOP_K,
                history=case.get("turns", []),
                retrieval_only=True,
                debug_retrieval=False,
            )
            torch.cuda.synchronize()
    except Exception as exc:
        error = _safe_error(exc)
        return {
            "available": False,
            "id": case.get("id", "unknown"),
            "repo": repo_id,
            "error": error,
        }

    operations = []
    for event in profiler.key_averages():
        cpu_us = float(getattr(event, "self_cpu_time_total", 0.0))
        cuda_us = float(
            getattr(
                event,
                "self_cuda_time_total",
                getattr(event, "self_device_time_total", 0.0),
            )
        )
        operations.append(
            {
                "operator": event.key,
                "calls": int(event.count),
                "self_cpu_ms": round(cpu_us / 1000, 3),
                "self_cuda_kernel_ms": round(cuda_us / 1000, 3),
            }
        )
    operations.sort(key=lambda item: item["self_cuda_kernel_ms"], reverse=True)
    return {
        "available": True,
        "id": case.get("id", "unknown"),
        "repo": repo_id,
        "profiler_wall_ms": round((time.perf_counter() - started) * 1000, 3),
        "cuda_kernel_time_sum_ms": round(
            sum(item["self_cuda_kernel_ms"] for item in operations),
            3,
        ),
        "cuda_time_is_summed_kernel_time_not_wall_time": True,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "top_cuda_operators": operations[:30],
        "error": error,
    }


def _stage_aggregates(records: list[dict]) -> dict:
    stages = sorted(
        {
            name
            for record in records
            if "error" not in record
            for name in record.get("stage_durations", {})
        }
    )
    output = {}
    for stage in stages:
        output[stage] = {}
        for repo_id in ("documenso", "fastapi", "django", "all"):
            subset = [
                record
                for record in records
                if "error" not in record
                and (repo_id == "all" or record["repo"] == repo_id)
                and stage in record.get("stage_durations", {})
            ]
            wall = [
                record["stage_durations"][stage]["total_ms"]
                for record in subset
            ]
            cpu = [
                record["stage_durations"][stage]["cpu_total_ms"]
                for record in subset
                if "cpu_total_ms" in record["stage_durations"][stage]
            ]
            output[stage][repo_id] = {
                "wall_ms": _distribution(wall),
                "process_cpu_ms": _distribution(cpu),
                "inclusive_span": True,
            }
    return output


def _latency_scaling(
    phase2c_queries: list[dict],
    phase2c_by_id: dict[str, dict],
    manifest: dict,
) -> dict:
    by_repo = {}
    chunk_counts = []
    latencies = []
    for repo_id, repo in manifest["repositories"].items():
        records = [
            phase2c_by_id[query["id"]]
            for query in phase2c_queries
            if query["repo"] == repo_id
        ]
        values = [item["latency_ms"] for item in records if item["ranking"]]
        by_repo[repo_id] = {
            "chunk_count": repo["chunk_count"],
            "successful_query_count": len(values),
            "phase2c_B_retrieval_latency_ms": _distribution(values),
        }
        chunk_counts.extend([repo["chunk_count"]] * len(values))
        latencies.extend(values)
    return {
        "basis": "all successful Phase 2C B queries; existing measurements, not rerun",
        "pearson_chunk_count_vs_latency": _pearson(chunk_counts, latencies),
        "per_repository": by_repo,
    }


def _source_hashes() -> dict:
    return {
        relative: _sha256(REPOSITORY_ROOT / relative)
        for relative in PROFILED_SOURCE_FILES
    }


def run(args: argparse.Namespace) -> dict:
    import torch

    from evals.run_phase2c_retrieval_validation import (
        _load_runtime_settings,
        _verify_connection,
    )
    from src.rag_system import CodebaseRAGSystem

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Phase 3A profiling; CPU fallback is disabled")
    pins, _evaluation_set, repositories, manifest = _load_phase2_inputs(
        args.corpus_manifest
    )
    phase2c_queries, phase2c_by_id = _phase2c_records()
    case_by_id = {
        case.get("id", case["question"]): (repo_id, case)
        for repo_id, repository in repositories.items()
        for case in repository["cases"]
    }
    phase2c_slowest_ids = [
        query_id
        for query_id, record in sorted(
            phase2c_by_id.items(),
            key=lambda item: item[1]["latency_ms"],
            reverse=True,
        )
        if record["ranking"]
    ][:3]
    samples, clarify_cases = _stratified_samples(
        repositories,
        phase2c_by_id,
        args.sample_size,
    )
    settings, production_collection = _load_runtime_settings()
    if settings.qdrant_collection != manifest["qdrant_collection"]:
        raise RuntimeError("Runtime collection differs from pinned Phase 2C collection")
    if settings.qdrant_collection == production_collection:
        raise RuntimeError("Refusing to profile against the production collection")
    connectivity = _verify_connection(settings, allow_missing_collection=False)
    if connectivity.get("points_count") != manifest["connectivity"]["points_count"]:
        raise RuntimeError("Qdrant point count differs from the Phase 2C manifest")

    profile_settings = replace(
        settings,
        reranker_logits_mode="last_token_logits",
        rerank_batch_size=4,
    )
    profile_settings_dict = {
        "logits_mode": profile_settings.reranker_logits_mode,
        "batch_size": profile_settings.rerank_batch_size,
        "top_k": TOP_K,
        "retrieval_only": True,
        "debug_retrieval": False,
        "qdrant_write_mode": "read-only; collection writes are guarded in the vector store",
        "bedrock_requests": 0,
        "retrieval_result_cache": "disabled",
        "embedding_model": profile_settings.embedding_model_id,
        "reranker_model": profile_settings.reranker_model_id,
    }
    output = {
        "schema_version": 1,
        "status": "running",
        "created_at": _timestamp(),
        "sample_policy": {
            "successful_queries_per_repository": args.sample_size,
            "selection": "evenly spaced ranks after sorting successful Phase 2C B latency",
            "phase2c_latency_is_for_selection_only": True,
            "clarification_queries": "all eight historical empty-result cases separately rechecked",
            "warmup_queries_per_repository": 1,
            "stage_percentiles": "nearest rank; describe this stratified sample, not the full population",
        },
        "evaluation_set_sha256": _sha256(EVAL_SET_PATH),
        "corpus_manifest": str(args.corpus_manifest),
        "qdrant_collection": settings.qdrant_collection,
        "connectivity": connectivity,
        "repositories": {
            repo_id: {
                "commit": pins["repositories"][repo_id]["commit"],
                "repository_key": manifest["repositories"][repo_id]["repository_key"],
                "cache_generation": manifest["repositories"][repo_id]["cache_generation"],
                "chunk_count": manifest["repositories"][repo_id]["chunk_count"],
            }
            for repo_id in manifest["repositories"]
        },
        "configuration": profile_settings_dict,
        "historical_phase2c_scaling": _latency_scaling(
            phase2c_queries,
            phase2c_by_id,
            manifest,
        ),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_name": (
                torch.cuda.get_device_name(torch.cuda.current_device())
                if torch.cuda.is_available()
                else None
            ),
            "git_head": _git_head(),
            "source_sha256": _source_hashes(),
        },
        "queries": [],
    }

    with tempfile.TemporaryDirectory(prefix="code-compass-phase3a-") as workdir:
        system = CodebaseRAGSystem(
            repo_dir=workdir,
            settings=profile_settings,
            read_only=True,
        )
        try:
            repository_ids = {}
            for repository_number, (repo_id, pin) in enumerate(
                pins["repositories"].items(),
                start=1,
            ):
                repository_id = system.restore_repository_from_cache(
                    f'{pin["github_url"].removesuffix(".git")}/tree/{pin["commit"]}',
                    SESSION_KEY,
                    repository_number,
                )
                if repository_id is None:
                    raise RuntimeError(f"Pinned cache missing for {repo_id}")
                state = system.repositories[repository_id]
                expected = manifest["repositories"][repo_id]
                if (
                    state.source_revision != pin["commit"]
                    or state.cache_generation != expected["cache_generation"]
                    or state.repository_key != expected["repository_key"]
                    or state.chunk_count != expected["chunk_count"]
                ):
                    raise RuntimeError(f"Loaded cache changed for {repo_id}")
                repository_ids[repo_id] = repository_id

            for repo_id, selected in samples.items():
                warmup = selected[len(selected) // 2]
                warm_result = _run_query(
                    system,
                    repository_ids[repo_id],
                    repo_id,
                    warmup["case"],
                    torch,
                )
                output.setdefault("warmup_errors", []).extend(
                    [{"repo": repo_id, "error": warm_result["error"]}]
                    if "error" in warm_result
                    else []
                )

            ordered_samples = [
                samples[repo_id][index]
                for index in range(args.sample_size)
                for repo_id in ("documenso", "fastapi", "django")
            ]
            with _GpuSampler() as gpu_sampler:
                for item in ordered_samples:
                    record = _run_query(
                        system,
                        repository_ids[item["repo"]],
                        item["repo"],
                        item["case"],
                        torch,
                    )
                    record["phase2c_latency_ms_for_stratification"] = round(
                        item["phase2c_latency_ms"],
                        3,
                    )
                    record["latency_stratum"] = item["latency_stratum"]
                    output["queries"].append(record)
                output["gpu_utilization"] = gpu_sampler.as_dict()

            clarification_results = []
            for item in clarify_cases:
                record = _run_query(
                    system,
                    repository_ids[item["repo"]],
                    item["repo"],
                    item["case"],
                    torch,
                )
                clarification_results.append(
                    {
                        "id": record["id"],
                        "repo": record["repo"],
                        "phase2c_latency_ms": round(item["phase2c_latency_ms"], 3),
                        "current_latency_ms": record.get("retrieval_latency_ms"),
                        "route": record.get("route"),
                        "history_turn_count": len(item["case"].get("turns", [])),
                        "source_count": record.get("source_count"),
                        "embedding_span_present": (
                            "query.embedding" in record.get("stage_durations", {})
                        ),
                        "qdrant_query_count": record.get("counters", {}).get(
                            "qdrant.query_points.calls",
                            0,
                        ),
                        "error": record.get("error"),
                    }
                )
            output["historical_empty_result_queries"] = clarification_results

            cpu_profiles = []
            for query_id in phase2c_slowest_ids:
                repo_id, case = case_by_id[query_id]
                cpu_profile = _profile_cpu(
                    system,
                    repository_ids[repo_id],
                    repo_id,
                    case,
                )
                cpu_profile["phase2c_latency_ms"] = round(
                    phase2c_by_id[query_id]["latency_ms"],
                    3,
                )
                cpu_profiles.append(cpu_profile)
            output["cpu_profiles"] = cpu_profiles

            if phase2c_slowest_ids:
                gpu_query_id = phase2c_slowest_ids[0]
                gpu_repo_id, gpu_case = case_by_id[gpu_query_id]
                output["cuda_profile"] = _profile_gpu(
                    system,
                    repository_ids[gpu_repo_id],
                    gpu_repo_id,
                    gpu_case,
                    torch,
                )
                output["cuda_profile"]["phase2c_latency_ms"] = round(
                    phase2c_by_id[gpu_query_id]["latency_ms"],
                    3,
                )
            else:
                output["cuda_profile"] = {
                    "available": False,
                    "reason": "No successful sampled queries",
                }
        finally:
            system.reset_session_state()
            system.close()

    output["stage_percentiles"] = _stage_aggregates(output["queries"])
    output["query_latency_ms"] = {
        repo_id: _distribution(
            [
                record["retrieval_latency_ms"]
                for record in output["queries"]
                if record["repo"] == repo_id and "error" not in record
            ]
        )
        for repo_id in ("documenso", "fastapi", "django")
    }
    output["error_count"] = (
        _count_query_errors(output["queries"])
        + _count_query_errors(output["historical_empty_result_queries"])
        + len(output.get("warmup_errors", []))
    )
    output["profiler_error_count"] = sum(
        bool(record.get("error")) for record in output.get("cpu_profiles", [])
    ) + int(bool(output.get("cuda_profile", {}).get("error")))
    output["status"] = (
        "complete" if output["error_count"] == 0 else "complete_with_query_errors"
    )
    return output


def _git_head() -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=SERVER_ROOT / "evals/results/phase3a_retrieval_profile.json",
    )
    parser.add_argument(
        "--per-query-output",
        type=Path,
        default=SERVER_ROOT / "evals/results/phase3a_per_query_stage_timings.json",
    )
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    args = parser.parse_args()
    if args.sample_size < 3 or args.sample_size > 39:
        parser.error("--sample-size must be between 3 and 39")
    try:
        result = run(args)
    except Exception as exc:
        result = {
            "schema_version": 1,
            "status": "failed",
            "created_at": _timestamp(),
            "measurements_executed": False,
            "error": _safe_error(exc),
        }
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        per_query_result = {
            "schema_version": 1,
            "status": result["status"],
            "created_at": result["created_at"],
            "error": result["error"],
            "per_query_stage_timings": [],
            "error_count": 1,
        }
        args.per_query_output.parent.mkdir(parents=True, exist_ok=True)
        args.per_query_output.write_text(
            json.dumps(per_query_result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(result, indent=2))
        return 1
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    args.per_query_output.parent.mkdir(parents=True, exist_ok=True)
    args.per_query_output.write_text(
        json.dumps(_per_query_result(result), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "query_count": len(result.get("queries", [])),
                "error_count": result.get("error_count"),
                "collection": result.get("qdrant_collection"),
                "output": str(args.output) if args.output else None,
            },
            indent=2,
        )
    )
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
