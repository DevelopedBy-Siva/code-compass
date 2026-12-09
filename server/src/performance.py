"""Opt-in, request-local performance measurements."""

from __future__ import annotations

import contextvars
import threading
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from typing import Iterator, Optional


_active_profile: contextvars.ContextVar[Optional["PerformanceProfile"]] = (
    contextvars.ContextVar("code_compass_performance_profile", default=None)
)
_NOOP_SPAN = nullcontext()


class PerformanceProfile:
    def __init__(
        self,
        *,
        benchmark_mode: bool = False,
        torch_profiler_ranges: bool = False,
    ):
        self.benchmark_mode = benchmark_mode
        self.torch_profiler_ranges = torch_profiler_ranges
        self._lock = threading.Lock()
        self._durations: dict[str, dict[str, float]] = {}
        self._counters: dict[str, float] = defaultdict(float)
        self._values: dict[str, object] = {}

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        cpu_started = time.process_time()
        try:
            yield
        finally:
            self.record_duration_ms(
                name,
                (time.perf_counter() - started) * 1000,
                cpu_duration_ms=(time.process_time() - cpu_started) * 1000,
            )

    def increment(self, name: str, amount: float = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def record_duration_ms(
        self,
        name: str,
        duration_ms: float,
        *,
        cpu_duration_ms: Optional[float] = None,
    ) -> None:
        value = float(duration_ms)
        with self._lock:
            summary = self._durations.setdefault(
                name,
                {
                    "count": 0,
                    "total_ms": 0.0,
                    "max_ms": 0.0,
                    "cpu_count": 0,
                    "cpu_total_ms": 0.0,
                    "cpu_max_ms": 0.0,
                },
            )
            summary["count"] += 1
            summary["total_ms"] += value
            summary["max_ms"] = max(summary["max_ms"], value)
            if cpu_duration_ms is not None:
                cpu_value = float(cpu_duration_ms)
                summary["cpu_count"] += 1
                summary["cpu_total_ms"] += cpu_value
                summary["cpu_max_ms"] = max(summary["cpu_max_ms"], cpu_value)

    def observe(self, name: str, value: object) -> None:
        with self._lock:
            self._values[name] = value

    def sample(self, name: str, value: float) -> None:
        with self._lock:
            samples = self._values.setdefault(name, [])
            if isinstance(samples, list):
                samples.append(value)

    def as_dict(self) -> dict:
        with self._lock:
            durations_snapshot = {
                name: dict(summary) for name, summary in self._durations.items()
            }
            counters_snapshot = dict(self._counters)
            values_snapshot = dict(self._values)
        durations = {}
        for name, summary in durations_snapshot.items():
            duration = {
                "count": int(summary["count"]),
                "total_ms": round(summary["total_ms"], 3),
                "mean_ms": round(summary["total_ms"] / summary["count"], 3),
                "max_ms": round(summary["max_ms"], 3),
            }
            if summary["cpu_count"]:
                duration["cpu_total_ms"] = round(summary["cpu_total_ms"], 3)
                duration["cpu_mean_ms"] = round(
                    summary["cpu_total_ms"] / summary["cpu_count"],
                    3,
                )
                duration["cpu_max_ms"] = round(summary["cpu_max_ms"], 3)
            durations[name] = duration
        return {
            "benchmark_mode": self.benchmark_mode,
            "durations": durations,
            "counters": counters_snapshot,
            "values": values_snapshot,
        }


@contextmanager
def capture_performance(
    *,
    enabled: bool = True,
    benchmark_mode: bool = False,
    torch_profiler_ranges: bool = False,
) -> Iterator[PerformanceProfile]:
    """Set a profile for the current thread/task and restore prior context."""
    profile = PerformanceProfile(
        benchmark_mode=benchmark_mode,
        torch_profiler_ranges=torch_profiler_ranges,
    )
    token = _active_profile.set(profile if enabled else None)
    try:
        yield profile
    finally:
        _active_profile.reset(token)


def current_profile() -> Optional[PerformanceProfile]:
    return _active_profile.get()


def profile_span(name: str):
    profile = current_profile()
    return profile.span(name) if profile is not None else _NOOP_SPAN


def benchmark_capture_active() -> bool:
    profile = current_profile()
    return profile is not None and profile.benchmark_mode


def benchmark_span(name: str):
    """Record a detailed span only during an explicit benchmark capture."""
    profile = current_profile()
    if profile is None or not profile.benchmark_mode:
        return _NOOP_SPAN
    if profile.torch_profiler_ranges:
        return _benchmark_record_function_span(profile, name)
    return profile.span(name)


@contextmanager
def _benchmark_record_function_span(
    profile: PerformanceProfile,
    name: str,
) -> Iterator[None]:
    import torch

    with torch.profiler.record_function(name):
        with profile.span(name):
            yield


def benchmark_observe(name: str, value: object) -> None:
    profile = current_profile()
    if profile is not None and profile.benchmark_mode:
        profile.observe(name, value)


def profile_increment(name: str, amount: float = 1) -> None:
    profile = current_profile()
    if profile is not None:
        profile.increment(name, amount)


def profile_duration_ms(name: str, duration_ms: float) -> None:
    profile = current_profile()
    if profile is not None:
        profile.record_duration_ms(name, duration_ms)


def profile_observe(name: str, value: object) -> None:
    profile = current_profile()
    if profile is not None:
        profile.observe(name, value)


def profile_sample(name: str, value: float) -> None:
    profile = current_profile()
    if profile is not None:
        profile.sample(name, value)


def synchronize_cuda_for_benchmark(device: str) -> None:
    """Synchronize only for explicitly marked benchmark measurements."""
    profile = current_profile()
    if profile is None or not profile.benchmark_mode or device != "cuda":
        return
    import torch

    torch.cuda.synchronize()
