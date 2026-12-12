import json
import unittest

from evals.answer_quality_judge import (
    DEFAULT_MODEL,
    _extract_output_text,
    _parse_judgement,
    build_judge_input,
    judge_answer,
    summarize_judgements,
)


class FakeBedrock:
    def __init__(self, text):
        self.text = text
        self.request = None

    def converse(self, **kwargs):
        self.request = kwargs
        return {
            "output": {"message": {"content": [{"text": self.text}]}},
            "usage": {"inputTokens": 400, "outputTokens": 80},
        }


def judgement(case, *, ambiguous=False):
    return {
        "case_type": "ambiguous" if ambiguous else "answerable",
        "scores": {
            "correctness": None if ambiguous else 1,
            "faithfulness": None if ambiguous else 1,
            "completeness": None if ambiguous else 1,
            "relevance": None if ambiguous else 1,
            "citation_accuracy": None if ambiguous else 1,
            "conversation_chaining": (
                None if ambiguous else
                1 if case.get("turns") or case.get("conversation_requirement") else None
            ),
            "coherence_naturalness": None if ambiguous else 1,
        },
        "fact_coverage": [] if ambiguous else [
            {"fact_index": i, "score": 1, "explanation": "covered"}
            for i, _ in enumerate(case.get("expected_facts", []))
        ],
        "explanations": {name: "evaluated" for name in (
            "correctness", "faithfulness", "completeness", "relevance",
            "citation_accuracy", "conversation_chaining", "coherence_naturalness",
        )},
        "clarification": {
            "appropriate": True if ambiguous else None,
            "score": 1 if ambiguous else None,
            "explanation": "clarified" if ambiguous else "not applicable",
        },
    }


class AnswerQualityJudgeTests(unittest.TestCase):
    def setUp(self):
        self.case = {
            "question": "What does send do?",
            "turns": [{"role": "user", "content": "Keep it brief."}],
            "expected_route": "retrieve",
            "expected_facts": [{"fact": "It reads non-streamed responses.", "evidence": [
                {"path": "httpx/_client.py", "line_ranges": [{"start": 910, "end": 915}]}
            ]}],
            "ground_truth": "Canonical prose is deliberately not sent.",
        }
        self.record = {
            "actual_generation_context": "if not stream: response.read()",
            "answer": "It reads the response unless streaming.",
            "citations": [{"path": "httpx/_client.py", "start_line": 910}],
        }

    def test_input_contains_evidence_but_not_canonical_ground_truth(self):
        value = build_judge_input(self.case, self.record)
        self.assertIn("source_evidence", value["essential_facts"][0])
        self.assertNotIn("ground_truth", value)
        self.assertNotIn(self.case["ground_truth"], json.dumps(value))
        self.assertEqual(value["conversation_history"], self.case["turns"])

    def test_context_is_mandatory(self):
        with self.assertRaisesRegex(ValueError, "actual_generation_context"):
            build_judge_input(self.case, {"answer": "It reads."})

    def test_missing_context_allows_other_metrics_but_marks_faithfulness_unavailable(self):
        input_value = build_judge_input(
            self.case, {"answer": "It reads."}, allow_missing_context=True
        )
        self.assertNotIn("actual_generation_context", input_value)
        self.assertIn("unavailable", input_value["faithfulness_status"])
        result_body = judgement(self.case)
        result_body["scores"]["faithfulness"] = None
        result_body["explanations"]["faithfulness"] = "Unavailable: exact generation context was not returned."
        fake = FakeBedrock(json.dumps(result_body))
        result = judge_answer(
            self.case,
            {"answer": "It reads."},
            client=fake,
            score_faithfulness=False,
        )
        self.assertEqual(result["scores"]["correctness"], 1)
        self.assertIsNone(result["scores"]["faithfulness"])
        self.assertIsNone(summarize_judgements([result])["scores"]["faithfulness"])
        sent = json.loads(fake.request["messages"][0]["content"][0]["text"])
        self.assertNotIn("actual_generation_context", sent)

    def test_bedrock_structured_judgement(self):
        fake = FakeBedrock(json.dumps(judgement(self.case)))
        result = judge_answer(self.case, self.record, client=fake)
        self.assertEqual(DEFAULT_MODEL, "us.openai.gpt-5.6-terra")
        self.assertEqual(result["judge"]["provider"], "amazon-bedrock")
        self.assertEqual(result["judge"]["input_tokens"], 400)
        self.assertEqual(result["judge"]["estimated_cost_usd"], 0.001936)
        sent = json.loads(fake.request["messages"][0]["content"][0]["text"])
        self.assertNotIn("ground_truth", sent)
        self.assertEqual(fake.request["modelId"], DEFAULT_MODEL)
        self.assertEqual(fake.request["outputConfig"]["textFormat"]["type"], "json_schema")

    def test_completeness_is_mean_fact_coverage(self):
        body = judgement(self.case)
        body["scores"]["completeness"] = 0.25
        fake = FakeBedrock(json.dumps(body))
        result = judge_answer(self.case, self.record, client=fake)
        self.assertEqual(result["scores"]["completeness"], 1.0)
        self.assertEqual(result["judge"]["raw_model_completeness"], 0.25)

    def test_ambiguous_cases_are_summarized_separately(self):
        case = {**self.case, "expected_route": "clarify"}
        fake = FakeBedrock(json.dumps(judgement(case, ambiguous=True)))
        result = judge_answer(case, self.record, client=fake)
        summary = summarize_judgements([result])
        self.assertEqual(summary["answerable_case_count"], 0)
        self.assertEqual(summary["ambiguous_clarification_score"], 1)
        self.assertEqual(summary["appropriate_clarification_rate"], 1)

    def test_extracts_bedrock_message_text(self):
        value = {"output": {"message": {"content": [{"text": "{}"}]}}}
        self.assertEqual(_extract_output_text(value), "{}")

    def test_parses_schema_object_after_markdown_or_reasoning_noise(self):
        expected = judgement(self.case)
        text = "<reasoning>thinking</reasoning>**{broken\n" + json.dumps(expected) + "**"
        self.assertEqual(_parse_judgement(text), expected)


if __name__ == "__main__":
    unittest.main()
