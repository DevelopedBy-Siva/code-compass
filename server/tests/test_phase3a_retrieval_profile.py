import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals import run_phase3a_retrieval_profile


class Phase3ARetrievalProfileTests(unittest.TestCase):
    def test_error_count_ignores_empty_error_fields(self):
        records = [
            {"error": None},
            {},
            {"error": {"type": "RuntimeError"}},
        ]

        self.assertEqual(
            run_phase3a_retrieval_profile._count_query_errors(records),
            1,
        )

    def test_profile_failure_is_written_without_masking_original_error(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "profile.json"
            query_output_path = Path(directory) / "queries.json"
            arguments = [
                "run_phase3a_retrieval_profile.py",
                "--output",
                str(output_path),
                "--per-query-output",
                str(query_output_path),
            ]

            with patch.object(sys, "argv", arguments), patch.object(
                run_phase3a_retrieval_profile,
                "run",
                side_effect=RuntimeError("profile setup failed"),
            ):
                exit_code = run_phase3a_retrieval_profile.main()

            self.assertEqual(exit_code, 1)
            result = json.loads(output_path.read_text(encoding="utf-8"))
            per_query_result = json.loads(
                query_output_path.read_text(encoding="utf-8")
            )
            self.assertEqual(result["status"], "failed")
            self.assertEqual(
                result["error"],
                {"type": "RuntimeError", "status_code": None},
            )
            self.assertEqual(per_query_result["status"], "failed")
            self.assertEqual(per_query_result["error_count"], 1)
            self.assertEqual(per_query_result["per_query_stage_timings"], [])

    def test_successful_profile_writes_per_query_output(self):
        result = {
            "schema_version": 1,
            "status": "complete",
            "created_at": "2026-12-08T00:00:00+00:00",
            "evaluation_set_sha256": "pinned-hash",
            "qdrant_collection": "evaluation-collection",
            "repositories": {},
            "configuration": {},
            "sample_policy": {},
            "queries": [{"id": "sample-query"}],
            "historical_empty_result_queries": [],
            "stage_percentiles": {},
            "query_latency_ms": {},
            "error_count": 0,
        }
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "profile.json"
            query_output_path = Path(directory) / "queries.json"
            arguments = [
                "run_phase3a_retrieval_profile.py",
                "--output",
                str(output_path),
                "--per-query-output",
                str(query_output_path),
            ]

            with patch.object(sys, "argv", arguments), patch.object(
                run_phase3a_retrieval_profile,
                "run",
                return_value=result,
            ):
                exit_code = run_phase3a_retrieval_profile.main()

            self.assertEqual(exit_code, 0)
            per_query_result = json.loads(
                query_output_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                per_query_result["per_query_stage_timings"],
                [{"id": "sample-query"}],
            )


if __name__ == "__main__":
    unittest.main()
