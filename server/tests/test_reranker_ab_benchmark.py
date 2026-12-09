import sys
import unittest
from pathlib import Path


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.run_reranker_ab_benchmark import (
    average_ranks,
    compare_outputs,
    compare_benchmarks,
    spearman_rank_correlation,
)


class RerankerABBenchmarkTests(unittest.TestCase):
    def test_average_ranks_preserve_ties(self):
        self.assertEqual(average_ranks([0.9, 0.8, 0.8, 0.1]), [1.0, 2.5, 2.5, 4.0])
        self.assertEqual(spearman_rank_correlation([1, 2, 3], [1, 2, 3]), 1.0)

    def test_comparison_reports_score_and_top_k_parity(self):
        candidates = [{"benchmark_index": i} for i in range(3)]
        baseline = {
            "raw_yes_no_logits": [[0.1, 2.0], [0.2, 1.0], [0.3, 0.5]],
            "scores": [0.9, 0.7, 0.5],
            "logits_shapes": [[3, 12, 100]],
            "logits_bytes_by_batch": [7200],
            "input_token_lengths": [12, 10, 8],
        }
        optimized = {
            "raw_yes_no_logits": [[0.1, 2.0], [0.2, 1.0], [0.3, 0.5]],
            "scores": [0.9, 0.7, 0.5],
            "logits_shapes": [[3, 1, 100]],
            "logits_bytes_by_batch": [600],
            "input_token_lengths": [12, 10, 8],
        }

        result = compare_outputs(candidates, baseline, optimized)

        self.assertTrue(result["raw_yes_no_logits"]["all_within_tolerance"])
        self.assertTrue(result["relevance_scores"]["all_within_tolerance"])
        self.assertTrue(result["ranking"]["exact_order_agreement"])
        self.assertTrue(result["ranking"]["top_k"]["1"]["ordered_agreement"])
        self.assertEqual(result["ranking"]["top_k"]["8"]["effective_k"], 3)
        self.assertEqual(result["ranking"]["spearman_rank_correlation"], 1.0)

    def test_comparison_reports_near_tie_order_flips(self):
        candidates = [{"benchmark_index": i} for i in range(3)]
        baseline = {
            "raw_yes_no_logits": [[0.0, 0.0]] * 3,
            "scores": [0.50000, 0.50005, 0.2],
            "logits_shapes": [[3, 1, 4]],
            "logits_bytes_by_batch": [24],
            "input_token_lengths": [10, 10, 10],
        }
        optimized = {
            "raw_yes_no_logits": [[0.0, 0.0]] * 3,
            "scores": [0.50006, 0.50001, 0.2],
            "logits_shapes": [[3, 1, 4]],
            "logits_bytes_by_batch": [24],
            "input_token_lengths": [10, 10, 10],
        }

        result = compare_outputs(candidates, baseline, optimized)

        self.assertFalse(result["ranking"]["exact_order_agreement"])
        self.assertEqual(result["ranking"]["near_tie_pair_count"], 1)
        self.assertEqual(result["ranking"]["near_tie_order_flips"], 1)
        self.assertTrue(result["relevance_scores"]["all_within_tolerance"])

    def test_benchmark_comparison_handles_failed_measurements(self):
        baseline = {"measurements": {"long": {"96": {
            "latency_ms": {},
            "error_rate": 1.0,
            "cuda_peak_allocated_bytes": None,
            "cuda_peak_reserved_bytes": None,
        }}}}
        optimized = {"measurements": {"long": {"96": {
            "latency_ms": {"p50": 10.0, "p95": 12.0, "p99": 13.0},
            "error_rate": 0.0,
            "throughput_candidates_per_second": 9.6,
            "cuda_peak_allocated_bytes": 100,
            "cuda_peak_reserved_bytes": 200,
        }}}}

        result = compare_benchmarks(baseline, optimized)

        self.assertIsNone(result["long"]["96"]["p50_speedup"])
        self.assertEqual(result["long"]["96"]["baseline_error_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
