import importlib.util
import sys
import unittest
from pathlib import Path


SERVER_ROOT = Path(__file__).resolve().parents[1]
PERFORMANCE_PATH = SERVER_ROOT / "src" / "performance.py"
SPEC = importlib.util.spec_from_file_location(
    "code_compass_performance_test_module",
    PERFORMANCE_PATH,
)
performance = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = performance
SPEC.loader.exec_module(performance)


class PerformanceRecorderTests(unittest.TestCase):
    def test_records_aggregated_spans_counters_and_observations(self):
        with performance.capture_performance() as profile:
            with performance.profile_span("stage"):
                pass
            performance.profile_duration_ms("stage", 4)
            performance.profile_increment("calls")
            performance.profile_observe("device", "cpu")
            performance.profile_sample("lengths", 12)

        payload = profile.as_dict()
        self.assertEqual(payload["durations"]["stage"]["count"], 2)
        self.assertGreaterEqual(payload["durations"]["stage"]["total_ms"], 4)
        self.assertIn("cpu_total_ms", payload["durations"]["stage"])
        self.assertGreaterEqual(payload["durations"]["stage"]["cpu_total_ms"], 0)
        self.assertEqual(payload["counters"]["calls"], 1)
        self.assertEqual(payload["values"]["device"], "cpu")
        self.assertEqual(payload["values"]["lengths"], [12])

    def test_disabled_capture_does_not_activate_a_profile(self):
        with performance.capture_performance(enabled=False) as profile:
            performance.profile_increment("ignored")
            self.assertIsNone(performance.current_profile())
        self.assertEqual(profile.as_dict()["counters"], {})

    def test_nested_capture_restores_outer_profile(self):
        with performance.capture_performance() as outer:
            performance.profile_increment("outer_before")
            with performance.capture_performance() as inner:
                performance.profile_increment("inner")
            performance.profile_increment("outer_after")

        self.assertEqual(outer.as_dict()["counters"], {
            "outer_before": 1,
            "outer_after": 1,
        })
        self.assertEqual(inner.as_dict()["counters"], {"inner": 1})

    def test_benchmark_spans_only_record_during_benchmark_capture(self):
        with performance.capture_performance() as production_profile:
            with performance.benchmark_span("detailed_stage"):
                pass

        with performance.capture_performance(benchmark_mode=True) as benchmark_profile:
            with performance.benchmark_span("detailed_stage"):
                performance.benchmark_observe("shape", [2, 1, 4])

        self.assertNotIn(
            "detailed_stage",
            production_profile.as_dict()["durations"],
        )
        self.assertEqual(
            benchmark_profile.as_dict()["durations"]["detailed_stage"]["count"],
            1,
        )
        self.assertEqual(
            benchmark_profile.as_dict()["values"]["shape"],
            [2, 1, 4],
        )

    def test_torch_profiler_ranges_are_opt_in(self):
        with performance.capture_performance(
            benchmark_mode=True,
            torch_profiler_ranges=True,
        ) as profile:
            with performance.benchmark_span("annotated_stage"):
                pass

        self.assertIn("annotated_stage", profile.as_dict()["durations"])


if __name__ == "__main__":
    unittest.main()
