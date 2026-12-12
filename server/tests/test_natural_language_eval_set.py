import json
import re
import sys
import unittest
from pathlib import Path

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.metrics import answer_quality_signals, matches_expected
from evals.run_eval import validate_eval_set


EVAL_PATH = SERVER_ROOT / "evals" / "natural_language_answer_quality.json"
INDEPENDENT_HOLDOUT_PATH = (
    SERVER_ROOT / "evals" / "natural_language_answer_quality_independent_holdout_v2.json"
)
FRESH_HOLDOUT_PATH = (
    SERVER_ROOT / "evals" / "natural_language_answer_quality_independent_holdout_v3.json"
)


class NaturalLanguageEvalSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluation = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    def test_dataset_has_40_cases_and_held_out_split(self):
        repositories = self.evaluation["repositories"]
        cases = [case for repository in repositories for case in repository["cases"]]

        self.assertEqual(len(cases), 40)
        self.assertEqual(sum(case["split"] == "development" for case in cases), 32)
        self.assertEqual(sum(case["split"] == "held_out" for case in cases), 8)
        self.assertEqual(
            {repository["id"] for repository in repositories},
            {"httpx", "itsdangerous", "fastapi", "django"},
        )
        self.assertEqual(
            {repository["id"]: len(repository["cases"]) for repository in repositories},
            {"httpx": 10, "itsdangerous": 10, "fastapi": 10, "django": 10},
        )
        self.assertEqual(self.evaluation["rubric_version"], "answer-quality-v1")
        self.assertEqual(self.evaluation["held_out_exposure"]["status"], "exposed")
        self.assertEqual(
            set(self.evaluation["held_out_exposure"]["exposed_case_ids"]),
            {
                case["id"]
                for repository in repositories
                for case in repository["cases"]
                if case["split"] == "held_out"
            },
        )

    def test_cases_define_expected_facts_and_source_evidence(self):
        for repository in self.evaluation["repositories"]:
            with self.subTest(repository=repository["id"]):
                self.assertRegex(repository["commit"], re.compile(r"^[0-9a-f]{40}$"))
                self.assertIn(repository["commit"], repository["github_url"])
                for case in repository["cases"]:
                    self.assertTrue(case["ground_truth"].strip())
                    self.assertTrue(case["expected_depth"])
                    self.assertTrue(case["presentation_expectation"])
                    self.assertIn("known_incorrect_interpretations", case)
                    if case.get("expected_route", "retrieve") == "clarify":
                        self.assertEqual(case["expected_sources"], [])
                        self.assertEqual(case["expected_facts"], [])
                        continue
                    self.assertTrue(case["expected_sources"])
                    self.assertGreaterEqual(len(case["expected_facts"]), 1)
                    self.assertTrue(
                        all(
                            fact["fact"].strip()
                            and fact["evidence_paths"]
                            and all(
                                matches_expected(path, case["expected_sources"])
                                for path in fact["evidence_paths"]
                            )
                            for fact in case["expected_facts"]
                        )
                    )

    def test_dataset_covers_reliability_question_types(self):
        categories = {
            case["category"]
            for repository in self.evaluation["repositories"]
            for case in repository["cases"]
        }
        self.assertTrue(
            {
                "overview",
                "sync-async",
                "helper-conditions",
                "default-values",
                "exceptions",
                "multi-turn",
                "ambiguous-reference",
            }.issubset(categories)
        )

    def test_rubric_dataset_passes_evaluator_validation(self):
        self.assertEqual(
            validate_eval_set(self.evaluation["repositories"]),
            [],
        )

    def test_legacy_retrieval_dataset_remains_valid_without_answer_facts(self):
        legacy = json.loads(
            (SERVER_ROOT / "evals" / "sample_eval_set.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(validate_eval_set(legacy["repositories"]), [])

    def test_v2_holdout_is_marked_exposed_and_separate_from_original_split(self):
        holdout = json.loads(INDEPENDENT_HOLDOUT_PATH.read_text(encoding="utf-8"))
        cases = [case for repo in holdout["repositories"] for case in repo["cases"]]
        original_ids = {
            case["id"]
            for repo in self.evaluation["repositories"]
            for case in repo["cases"]
        }

        self.assertEqual(holdout["status"], "exposed_evaluated")
        self.assertEqual(holdout["exposure"]["status"], "exposed")
        self.assertEqual(holdout["case_count"], 10)
        self.assertEqual(len(cases), 10)
        self.assertEqual(
            {repo["id"]: len(repo["cases"]) for repo in holdout["repositories"]},
            {"httpx": 3, "itsdangerous": 2, "fastapi": 2, "django": 3},
        )
        self.assertFalse(original_ids & {case["id"] for case in cases})
        self.assertEqual(validate_eval_set(holdout["repositories"]), [])

    def test_fresh_v3_holdout_is_separate_from_original_and_exposed_v2(self):
        holdout = json.loads(FRESH_HOLDOUT_PATH.read_text(encoding="utf-8"))
        cases = [case for repo in holdout["repositories"] for case in repo["cases"]]
        original_ids = {
            case["id"]
            for repo in self.evaluation["repositories"]
            for case in repo["cases"]
        }
        v2 = json.loads(INDEPENDENT_HOLDOUT_PATH.read_text(encoding="utf-8"))
        v2_ids = {
            case["id"]
            for repo in v2["repositories"]
            for case in repo["cases"]
        }

        self.assertEqual(holdout["status"], "baseline_answers_captured_no_judge_scores")
        self.assertEqual(holdout["exposure"]["status"], "answers_captured")
        self.assertEqual(holdout["case_count"], 8)
        self.assertEqual(len(cases), 8)
        self.assertEqual(
            {repo["id"]: len(repo["cases"]) for repo in holdout["repositories"]},
            {"httpx": 4, "itsdangerous": 4},
        )
        self.assertFalse(original_ids & {case["id"] for case in cases})
        self.assertFalse(v2_ids & {case["id"] for case in cases})
        self.assertEqual(validate_eval_set(holdout["repositories"]), [])

    def test_answer_signals_report_unnecessary_clarification_and_citation_path(self):
        case = {
            "expected_route": "retrieve",
            "expected_sources": ["httpx/_client.py"],
            "must_include_any": ["HTTPTransport"],
        }
        result = {
            "answer": "This uses HTTPTransport.",
            "citations": [{"file_path": "httpx/_client.py"}],
            "conversation_trace": {"conversation_route": "clarify"},
            "final_retrieval_hit": 1,
        }

        signals = answer_quality_signals(case, result, None)

        self.assertEqual(signals["unnecessary_clarification"], 1)
        self.assertEqual(signals["citation_evidence_path_match_rate"], 1.0)
        self.assertEqual(signals["route_correct"], 0)


if __name__ == "__main__":
    unittest.main()
