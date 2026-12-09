import sys
import unittest
from pathlib import Path


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.run_phase2c_retrieval_validation import _compare_case


class Phase2CRetrievalComparisonTests(unittest.TestCase):
    def test_numerical_score_difference_is_not_itself_a_quality_regression(self):
        baseline = {
            "ranking": ["src/a.py", "src/b.py"],
            "metrics": {
                "hit_at_1": 1,
                "hit_at_5": 1,
                "hit_at_8": 1,
                "first_relevant_rank": 1,
            },
            "selected_evidence": [
                {
                    "file_path": "src/a.py",
                    "line_start": 1,
                    "line_end": 8,
                    "symbol_name": "answer",
                }
            ],
            "confidence": "high",
            "candidate_scores": {"a": 0.8, "b": 0.2},
            "candidate_counts": {"reranked": 2},
        }
        optimized = {
            **baseline,
            "candidate_scores": {"a": 0.801, "b": 0.201},
        }

        comparison = _compare_case(baseline, optimized)

        self.assertFalse(
            comparison["numerical_parity"]["all_shared_scores_within_tolerance"]
        )
        self.assertEqual(
            comparison["ground_truth_hit_changes"]["hit_at_1"],
            "unchanged",
        )
        self.assertTrue(
            comparison["selected_evidence"]["same_ordered_lines"]
        )


if __name__ == "__main__":
    unittest.main()
