"""Dependency-light helpers for repeatable performance benchmarks."""

from __future__ import annotations

from math import ceil
from statistics import mean
from typing import Iterable


def percentile(values: Iterable[float], percentile_value: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile_value must be between 0 and 100")
    index = max(0, ceil(percentile_value / 100 * len(ordered)) - 1)
    return ordered[index]


def summarize_latency(
    durations_ms: list[float],
    *,
    elapsed_seconds: float,
    errors: int = 0,
) -> dict:
    successful = [float(duration) for duration in durations_ms]
    request_count = len(successful) + errors
    return {
        "request_count": request_count,
        "success_count": len(successful),
        "error_count": errors,
        "error_rate": errors / request_count if request_count else 0.0,
        "throughput_per_second": (
            request_count / elapsed_seconds if elapsed_seconds > 0 else 0.0
        ),
        "latency_ms": {
            "min": min(successful) if successful else None,
            "mean": mean(successful) if successful else None,
            "p50": percentile(successful, 50),
            "p95": percentile(successful, 95),
            "p99": percentile(successful, 99),
            "max": max(successful) if successful else None,
        },
        "elapsed_seconds": elapsed_seconds,
    }


def render_summary(result: dict) -> str:
    latency = result["latency_ms"]
    return (
        f"requests={result['request_count']} "
        f"successes={result['success_count']} errors={result['error_count']} "
        f"throughput={result['throughput_per_second']:.3f}/s "
        f"p50={latency['p50']}ms p95={latency['p95']}ms "
        f"p99={latency['p99']}ms"
    )
