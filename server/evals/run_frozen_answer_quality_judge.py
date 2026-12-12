"""Judge the frozen deployed answer subset without regenerating answers."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SERVER_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVER_ROOT.parent
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.answer_quality_judge import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_REGION,
    _SCHEMA,
    _SYSTEM_PROMPT,
    build_judge_input,
    judge_answer,
    summarize_judgements,
)


RAW_PATH = SERVER_ROOT / "evals/results/answer_quality_frozen_baseline_20261212_raw.json"
DEV_PATH = SERVER_ROOT / "evals/natural_language_answer_quality.json"
HOLDOUT_PATH = SERVER_ROOT / "evals/natural_language_answer_quality_independent_holdout_v3.json"
OUTPUT_PATH = Path(os.getenv(
    "CODEBASE_RAG_JUDGE_OUTPUT",
    str(SERVER_ROOT / "evals/results/answer_quality_frozen_baseline_20261212_judgements.json"),
)).resolve()


def _load_cases() -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for path in (DEV_PATH, HOLDOUT_PATH):
        dataset = json.loads(path.read_text(encoding="utf-8"))
        for repository in dataset["repositories"]:
            for case in repository["cases"]:
                value = {**case, "repo": repository["id"], "commit": repository["commit"]}
                if value["id"] in cases:
                    raise ValueError(f"Duplicate dataset case id: {value['id']}")
                cases[value["id"]] = value
    return cases


def _validate_frozen_input(raw: dict[str, Any], cases: dict[str, dict[str, Any]]) -> None:
    if raw.get("deployment", {}).get("task_definition") != "code-compass-prod-api:10":
        raise ValueError("Frozen artifact is not the requested task-definition-10 capture")
    records = raw.get("records", [])
    ids = [record.get("id") for record in records]
    if len(records) != 24 or len(set(ids)) != 24:
        raise ValueError(f"Expected 24 unique frozen records; found {len(records)}")
    if set(ids) - set(cases):
        raise ValueError("Frozen records contain cases absent from the versioned datasets")
    if any(not isinstance(record.get("answer"), str) or not record["answer"].strip() for record in records):
        raise ValueError("A frozen record is missing its generated answer")
    if any(record.get("actual_generation_context") for record in records):
        raise ValueError("Use this no-context judge runner only when context is unavailable")


def _aggregate(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record[key])].append(record["judgement"])
    return {name: summarize_judgements(items) for name, items in sorted(groups.items())}


def run() -> dict[str, Any]:
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    cases = _load_cases()
    _validate_frozen_input(raw, cases)
    prompt_hash = hashlib.sha256(
        (_SYSTEM_PROMPT + "\n" + json.dumps(_SCHEMA, sort_keys=True)).encode()
    ).hexdigest()
    prompt_path = SERVER_ROOT / "evals/results/answer_quality_frozen_baseline_20261212_judge_prompt.txt"
    prompt_path.write_text(
        _SYSTEM_PROMPT + "\n\nJSON Schema:\n" + json.dumps(_SCHEMA, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    frozen_hash = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()
    if OUTPUT_PATH.exists():
        report = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        if report.get("frozen_answer_sha256") != frozen_hash or report.get("judge", {}).get("prompt_sha256") != prompt_hash:
            raise ValueError("Existing partial judge run belongs to different frozen inputs or prompt")
        report["status"] = "running"
        report.pop("failure", None)
    else:
        report = {
        "schema_version": 1,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "frozen_answer_artifact": str(RAW_PATH.relative_to(REPO_ROOT)),
        "frozen_answer_sha256": frozen_hash,
        "dataset_versions": raw.get("dataset_versions"),
        "deployment": raw.get("deployment"),
        "scope": "24 frozen deployed answers only: development and fresh held-out v3; not the full 58-case dataset",
        "judge": {
            "provider": "Amazon Bedrock",
            "model": os.getenv("CODEBASE_RAG_JUDGE_MODEL", DEFAULT_MODEL),
            "region": os.getenv("CODEBASE_RAG_JUDGE_REGION", DEFAULT_REGION),
            "model_parameters": {
                "max_tokens": 3000,
                "reasoning_effort": "low",
                "structured_output": "Bedrock Converse JSON Schema",
                "invalid_output_retries": 1,
                "completeness_postprocessing": "mean of per-fact 0/0.5/1 coverage scores",
            },
            "boto3_version": __import__("boto3").__version__,
            "faithfulness": "unavailable: exact generation context is absent; not inferred from snippets or citations",
            "prompt_sha256": prompt_hash,
            "prompt_file": str(prompt_path.relative_to(REPO_ROOT)),
            "rubric_version": "answer-quality-v1",
            "ground_truth_exposure": "Expected facts and evidence were sent only to the judge after the deployed answers were frozen.",
        },
            "records": [],
        }

    existing = {record.get("id"): record for record in report["records"]}
    for frozen in raw["records"]:
        if frozen["id"] in existing:
            continue
        case = cases[frozen["id"]]
        judge_record = {
            "answer": frozen["answer"],
            "citations": frozen.get("citations", []),
            "actual_generation_context": None,
        }
        existing[frozen["id"]] = {
            "id": frozen["id"],
            "split": frozen["split"],
            "repository": frozen["repo"],
            "category": frozen["category"],
            "question": case["question"],
            "judge_input": build_judge_input(case, judge_record, allow_missing_context=True),
            "judgement": None,
        }
    report["records"] = [existing[record["id"]] for record in raw["records"]]
    OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    completed_ids = {record.get("id") for record in report["records"] if record.get("judgement")}

    if len(completed_ids) < len(raw["records"]):
        import boto3

        model = report["judge"]["model"]
        availability_model = "openai.gpt-5.6-terra" if model == DEFAULT_MODEL else model
        try:
            access = boto3.client("bedrock", region_name=report["judge"]["region"]).get_foundation_model_availability(
                modelId=availability_model
            )
            report["judge"]["model_access_status"] = access
        except Exception as exc:
            report["status"] = "blocked_model_access_preflight"
            report["failure"] = {"error_type": type(exc).__name__, "message": str(exc)[:1000]}
            OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps({"status": report["status"], "failure": report["failure"]}), flush=True)
            return report
        agreement_status = access.get("agreementAvailability", {}).get("status")
        if agreement_status is not None and agreement_status != "AVAILABLE":
            report["status"] = "blocked_model_agreement_not_available"
            report["failure"] = {
                "error_type": "ModelAgreementUnavailable",
                "message": f"Bedrock reports agreementAvailability={agreement_status} for {availability_model}; no judge invocation was sent.",
            }
            OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps({"status": report["status"], "model_access_status": access}), flush=True)
            return report

    for index, frozen in enumerate(raw["records"], start=1):
        if frozen["id"] in completed_ids:
            continue
        case = cases[frozen["id"]]
        judge_record = {
            "answer": frozen["answer"],
            "citations": frozen.get("citations", []),
            "actual_generation_context": None,
        }
        item = existing[frozen["id"]]
        try:
            judgement = judge_answer(
                case,
                judge_record,
                model=report["judge"]["model"],
                region=report["judge"]["region"],
                score_faithfulness=False,
            )
        except Exception as exc:
            report["status"] = "blocked"
            report["failure"] = {
                "case_id": frozen["id"],
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            }
            OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            raise
        item["judgement"] = judgement
        completed_ids.add(frozen["id"])
        report["status"] = "running"
        OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({
            "progress": index,
            "total": len(raw["records"]),
            "id": frozen["id"],
            "scores": judgement["scores"],
            "judge_input_tokens": judgement["judge"]["input_tokens"],
            "judge_output_tokens": judgement["judge"]["output_tokens"],
            "estimated_cost_usd": judgement["judge"]["estimated_cost_usd"],
        }), flush=True)

    report["status"] = "complete"
    report["aggregate"] = summarize_judgements([r["judgement"] for r in report["records"]])
    report["per_repository"] = _aggregate(report["records"], "repository")
    report["per_category"] = _aggregate(report["records"], "category")
    report["per_split"] = _aggregate(report["records"], "split")
    report["usage"] = {
        "input_tokens": sum(r["judgement"]["judge"]["input_tokens"] or 0 for r in report["records"]),
        "output_tokens": sum(r["judgement"]["judge"]["output_tokens"] or 0 for r in report["records"]),
        "estimated_cost_usd": round(sum(r["judgement"]["judge"]["estimated_cost_usd"] or 0 for r in report["records"]), 6),
        "mean_latency_ms": round(sum(r["judgement"]["judge"]["latency_ms"] for r in report["records"]) / len(report["records"]), 1),
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT_PATH), "aggregate": report["aggregate"], "usage": report["usage"]}, indent=2))
    return report


if __name__ == "__main__":
    run()
