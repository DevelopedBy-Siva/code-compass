import sys
import unittest
from pathlib import Path


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.benchmark_utils import percentile, render_summary, summarize_latency


class BenchmarkUtilityTests(unittest.TestCase):
    def test_percentiles_use_nearest_rank_and_handle_empty_data(self):
        samples = [10, 20, 30, 40]
        self.assertEqual(percentile(samples, 50), 20)
        self.assertEqual(percentile(samples, 95), 40)
        self.assertIsNone(percentile([], 99))

    def test_latency_summary_includes_errors_throughput_and_percentiles(self):
        summary = summarize_latency(
            [10, 20, 30, 40],
            elapsed_seconds=2,
            errors=1,
        )
        self.assertEqual(summary["request_count"], 5)
        self.assertEqual(summary["error_count"], 1)
        self.assertEqual(summary["error_rate"], 0.2)
        self.assertEqual(summary["throughput_per_second"], 2.5)
        self.assertEqual(summary["latency_ms"]["p50"], 20)
        self.assertEqual(summary["latency_ms"]["p95"], 40)
        self.assertIn("p99=40.0ms", render_summary(summary))

    def test_percentile_rejects_out_of_range_values(self):
        with self.assertRaises(ValueError):
            percentile([1], 101)


if __name__ == "__main__":
    unittest.main()
