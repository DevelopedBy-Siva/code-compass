"""Reproducible, benchmark-only profiling for the configured reranker."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers


SERVER_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVER_ROOT.parent
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from src.hybrid_search import HybridSearchEngine
from src.performance import capture_performance


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], percentile_value: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * percentile_value / 100
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "min": round(min(values), 3),
        "mean": round(statistics.fmean(values), 3),
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
        "p99": round(percentile(values, 99), 3),
        "max": round(max(values), 3),
    }


def peak_rss_bytes() -> int:
    # Linux reports ru_maxrss in KiB.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def synchronize_cuda(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def make_candidates(workload: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "file_path": item["file_path"],
            "signature": "",
            "content": item["content"],
        }
        for item in workload
    ]


def run_case(
    engine: HybridSearchEngine,
    query: str,
    candidates: list[dict[str, Any]],
    warmups: int,
    iterations: int,
    *,
    detailed: bool,
) -> dict[str, Any]:
    for _ in range(warmups):
        with capture_performance(enabled=detailed, benchmark_mode=detailed):
            engine.rerank(query, candidates)
        synchronize_cuda(engine.device)

    latencies: list[float] = []
    stage_samples: dict[str, list[float]] = {}
    errors: list[str] = []
    torch.cuda.reset_peak_memory_stats() if engine.device == "cuda" else None
    started_all = time.perf_counter()
    for _ in range(iterations):
        synchronize_cuda(engine.device)
        started = time.perf_counter()
        try:
            with capture_performance(
                enabled=detailed,
                benchmark_mode=detailed,
            ) as profile:
                engine.rerank(query, candidates)
            synchronize_cuda(engine.device)
            latencies.append((time.perf_counter() - started) * 1000)
            for name, summary in profile.as_dict()["durations"].items():
                stage_samples.setdefault(name, []).append(summary["total_ms"])
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    elapsed = time.perf_counter() - started_all
    cuda_allocated = (
        int(torch.cuda.max_memory_allocated()) if engine.device == "cuda" else None
    )
    cuda_reserved = (
        int(torch.cuda.max_memory_reserved()) if engine.device == "cuda" else None
    )
    return {
        "candidate_count": len(candidates),
        "warmup_iterations": warmups,
        "measured_iterations": iterations,
        "success_count": len(latencies),
        "error_count": len(errors),
        "errors": errors,
        "latency_ms": summarize(latencies) if latencies else {},
        "throughput_per_second": (
            round(len(latencies) / elapsed, 3) if elapsed else 0
        ),
        "elapsed_seconds": round(elapsed, 3),
        "stage_latency_ms": {
            name: summarize(samples) for name, samples in stage_samples.items()
        },
        "process_peak_rss_bytes": peak_rss_bytes(),
        "cuda_peak_allocated_bytes": cuda_allocated,
        "cuda_peak_reserved_bytes": cuda_reserved,
    }


def run_profiler(
    engine: HybridSearchEngine,
    query: str,
    candidates: list[dict[str, Any]],
    warmups: int,
    iterations: int,
) -> dict[str, Any]:
    for _ in range(warmups):
        with capture_performance(benchmark_mode=True):
            engine.rerank(query, candidates)
        synchronize_cuda(engine.device)

    torch.cuda.reset_peak_memory_stats() if engine.device == "cuda" else None
    activities = [torch.profiler.ProfilerActivity.CPU]
    if engine.device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    latencies: list[float] = []
    profile_samples = []
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as profiler:
        for _ in range(iterations):
            synchronize_cuda(engine.device)
            started = time.perf_counter()
            with capture_performance(
                benchmark_mode=True,
                torch_profiler_ranges=True,
            ) as profile:
                engine.rerank(query, candidates)
            synchronize_cuda(engine.device)
            latencies.append((time.perf_counter() - started) * 1000)
            profile_samples.append(profile.as_dict())
            profiler.step()

    events = profiler.key_averages(group_by_input_shape=True)
    operators = []
    for event in events:
        device_time_us = getattr(
            event,
            "self_device_time_total",
            getattr(event, "self_cuda_time_total", 0),
        )
        device_memory_bytes = getattr(
            event,
            "self_device_memory_usage",
            getattr(event, "self_cuda_memory_usage", 0),
        )
        operators.append(
            {
                "operator": event.key,
                "input_shapes": str(getattr(event, "input_shapes", "")),
                "calls": int(event.count),
                "self_cpu_time_us": float(event.self_cpu_time_total),
                "total_cpu_time_us": float(event.cpu_time_total),
                "self_cuda_time_us": float(device_time_us),
                "total_cuda_time_us": float(
                    getattr(
                        event,
                        "device_time_total",
                        getattr(event, "cuda_time_total", 0),
                    )
                ),
                "self_cpu_memory_bytes": int(event.self_cpu_memory_usage),
                "self_cuda_memory_bytes": int(device_memory_bytes),
                "device": str(getattr(event, "use_device", "")),
            }
        )

    selected = set()
    for key in ("self_cpu_time_us", "total_cpu_time_us", "self_cuda_time_us"):
        selected.update(
            id(item)
            for item in sorted(
                operators,
                key=lambda item: abs(item[key]),
                reverse=True,
            )[:60]
        )
    selected.update(
        id(item)
        for item in operators
        if item["self_cpu_memory_bytes"] or item["self_cuda_memory_bytes"]
    )
    operators = [item for item in operators if id(item) in selected]

    last_profile = profile_samples[-1] if profile_samples else {}
    profile_values = last_profile.get("values", {})
    stage_names = set()
    for sample in profile_samples:
        stage_names.update(sample.get("durations", {}))
    stage_cpu_wall = {
        name: summarize(
            [
                sample["durations"][name]["total_ms"]
                for sample in profile_samples
                if name in sample.get("durations", {})
            ]
        )
        for name in sorted(stage_names)
    }
    return {
        "warmup_iterations": warmups,
        "profiler_measured_iterations": iterations,
        "profiled_latency_ms": summarize(latencies),
        "profiled_stage_cpu_wall_ms": stage_cpu_wall,
        "logits_metadata": profile_values,
        "cuda_peak_allocated_bytes": (
            int(torch.cuda.max_memory_allocated()) if engine.device == "cuda" else None
        ),
        "cuda_peak_reserved_bytes": (
            int(torch.cuda.max_memory_reserved()) if engine.device == "cuda" else None
        ),
        "process_peak_rss_bytes": peak_rss_bytes(),
        "profiler_options": {
            "activities": [activity.name for activity in activities],
            "record_shapes": True,
            "profile_memory": True,
            "with_stack": False,
            "torch_cuda_memory_api": "self_device_memory_usage",
        },
        "operators": operators,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--profiler-iterations", type=int, default=3)
    args = parser.parse_args()
    if min(args.warmups, args.iterations, args.profiler_iterations) < 1:
        parser.error("warmups and measured iterations must be positive")

    input_payload = json.loads(args.inputs.read_text())
    query = input_payload["query"]
    engine = HybridSearchEngine(logits_mode="full_logits")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source_paths = (
        SERVER_ROOT / "src" / "hybrid_search.py",
        SERVER_ROOT / "src" / "performance.py",
        Path(__file__),
    )
    cases = {
        "short_candidates4": ("short", 4),
        "short_candidates32": ("short", 32),
        "long_candidates4": ("long", 4),
        "long_candidates32": ("long", 32),
    }
    results: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "reranker_profile_complete_qdrant_baseline_unverified",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "repository_head": subprocess.run(
                ["git", "-C", str(SERVER_ROOT), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
            "reranker_model": engine.reranker_model_name,
            "reranker_model_revision": input_payload["reranker_model_revision"],
            "reranker_device": engine.device,
            "reranker_batch_size": engine.rerank_batch_size,
            "precision": str(next(engine.reranker.parameters()).dtype),
            "inputs_sha256": input_payload["input_manifest_sha256"],
            "source_excerpt_manifest_sha256": input_payload[
                "source_excerpt_manifest_sha256"
            ],
            "source_input_file": str(
                args.inputs.resolve().relative_to(REPOSITORY_ROOT)
            ),
            "source_files_sha256": {
                str(path.relative_to(REPOSITORY_ROOT)): sha256_file(path)
                for path in source_paths
            },
            "worktree_dirty": bool(
                subprocess.run(
                    ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
            ),
        },
        "methodology": {
            "query": query,
            "comparison_warmups": args.warmups,
            "comparison_iterations": args.iterations,
            "profiler_warmups": args.warmups,
            "profiler_iterations": args.profiler_iterations,
            "latency_clock": "CPU perf_counter wall time, CUDA synchronized at boundaries",
            "nested_spans": "Stage wall times overlap; do not sum them.",
        },
        "comparisons": {},
        "pytorch_profiler_runs": {},
    }
    for label, (workload_name, count) in cases.items():
        candidates = make_candidates(input_payload["workloads"][workload_name][:count])
        case_results = {}
        for mode, detailed in (
            ("uninstrumented", False),
            ("detailed_instrumentation", True),
        ):
            case_results[mode] = run_case(
                engine,
                query,
                candidates,
                args.warmups,
                args.iterations,
                detailed=detailed,
            )
        case_results["instrumentation_overhead_p50_percent"] = round(
            (
                case_results["detailed_instrumentation"]["latency_ms"]["p50"]
                / case_results["uninstrumented"]["latency_ms"]["p50"]
                - 1
            )
            * 100,
            3,
        )
        results["comparisons"][label] = case_results

    for label in ("short_candidates4", "long_candidates32"):
        workload_name, count = cases[label]
        candidates = make_candidates(input_payload["workloads"][workload_name][:count])
        profile = run_profiler(
            engine,
            query,
            candidates,
            args.warmups,
            args.profiler_iterations,
        )
        detailed = results["comparisons"][label]["detailed_instrumentation"]
        profile["detailed_instrumentation_mean_ms"] = detailed["latency_ms"]["mean"]
        profile["profiler_overhead_vs_detailed_mean_percent"] = round(
            (
                profile["profiled_latency_ms"]["mean"]
                / detailed["latency_ms"]["mean"]
                - 1
            )
            * 100,
            3,
        )
        results["pytorch_profiler_runs"][label] = profile

    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
