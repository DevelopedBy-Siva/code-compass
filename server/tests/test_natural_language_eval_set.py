import json
import sys
import unittest
from pathlib import Path

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.metrics import answer_quality_signals


EVAL_PATH = SERVER_ROOT / "evals" / "natural_language_answer_quality.json"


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

    def test_cases_define_expected_facts_and_source_evidence(self):
        for repository in self.evaluation["repositories"]:
            with self.subTest(repository=repository["id"]):
                self.assertIn("/tree/", repository["github_url"])
                for case in repository["cases"]:
                    self.assertTrue(case["ground_truth"].strip())
                    self.assertTrue(case["expected_sources"])
                    self.assertTrue(case["expected_facts"])
                    self.assertTrue(
                        all(
                            fact["fact"].strip() and fact["evidence_paths"]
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
