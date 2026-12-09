import sys
import unittest
from pathlib import Path


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.run_reranker_phase2b import (
    compare_scores,
    padding_statistics,
)


class RerankerPhase2BBenchmarkTests(unittest.TestCase):
    def test_strict_score_tolerance_reports_failure_without_loosening(self):
        result = compare_scores([0.5, 0.9], [0.501, 0.9])

        self.assertEqual(result["score_atol"], 0.0001)
        self.assertAlmostEqual(result["max_abs_difference"], 0.001)
        self.assertFalse(result["all_within_tolerance"])
        self.assertTrue(result["exact_order_agreement"])

    def test_score_comparison_detects_top_k_order_change(self):
        result = compare_scores([0.9, 0.8, 0.7], [0.8, 0.9, 0.7])

        self.assertFalse(result["exact_order_agreement"])
        self.assertFalse(result["top_k"]["1"]["ordered_agreement"])
        self.assertEqual(result["top_k"]["1"]["set_overlap"], 0.0)
        self.assertEqual(result["top_k"]["5"]["set_overlap"], 1.0)

    def test_padding_efficiency_counts_real_and_padded_slots(self):
        result = padding_statistics([5, 4], [8, 6])

        self.assertEqual(result["active_tokens"], 9)
        self.assertEqual(result["padded_token_slots"], 5)
        self.assertEqual(result["total_token_slots"], 14)
        self.assertAlmostEqual(result["efficiency"], 9 / 14)

    def test_padding_statistics_rejects_mismatched_batch_counts(self):
        with self.assertRaisesRegex(ValueError, "Each batch"):
            padding_statistics([5], [8, 6])


if __name__ == "__main__":
    unittest.main()
