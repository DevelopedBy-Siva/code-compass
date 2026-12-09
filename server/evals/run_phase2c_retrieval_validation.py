"""Prepare a pinned Phase 2C corpus or compare application retrieval variants."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import statistics
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SERVER_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVER_ROOT.parent
PINS_PATH = Path(__file__).with_name("phase2c_corpus_pins.json")
EVAL_SET_PATH = Path(__file__).with_name("sample_eval_set.json")
DEFAULT_COLLECTION = "code_compass_eval_qwen3_embedding_0_6b_last_token_cache_v2"
DEFAULT_PRODUCTION_COLLECTION = "code_compass_qwen3_embedding_0_6b_last_token_cache_v2"
SESSION_KEY = "phase2c-retrieval-validation"
TOP_K = 8
SCORE_ATOL = 0.0001
CONFIGURATIONS = (
    {"id": "A", "logits_mode": "full_logits", "batch_size": 4},
    {"id": "B", "logits_mode": "last_token_logits", "batch_size": 4},
    {"id": "C", "logits_mode": "last_token_logits", "batch_size": 8},
    {"id": "D", "logits_mode": "last_token_logits", "batch_size": 16},
)
ACCEPTANCE_CRITERIA = {
    "defined_before_comparison": True,
    "strict_score_tolerance": {
        "absolute": SCORE_ATOL,
        "relative": 0.0,
        "purpose": "numerical parity only; not a standalone retrieval-quality gate",
    },
    "quality": {
        "hit_at_1_minimum_delta_overall": 0.0,
        "hit_at_1_minimum_delta_per_repository": 0.0,
        "hit_at_5_minimum_delta_overall": -1 / 120,
        "hit_at_8_minimum_delta_overall": -1 / 120,
        "hit_at_5_minimum_delta_per_repository": -1 / 40,
        "hit_at_8_minimum_delta_per_repository": -1 / 40,
        "mrr_at_8_minimum_delta_overall": -0.01,
        "mrr_at_8_minimum_delta_per_repository": -0.025,
        "changed_or_lost_evidence": "manual review required before approval",
        "any_lost_ground_truth_hit": "investigate the query and evidence before approval",
    },
    "operational": {
        "maximum_error_rate": 0.0,
        "production_gpu_memory_headroom_fraction": 0.20,
        "production_gpu_validation_required": True,
        "latency_improvement_to_claim": 0.05,
    },
}

if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _error_summary(exc: Exception) -> dict[str, Any]:
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    result = {"type": type(exc).__name__, "status_code": status_code}
    if isinstance(exc, AttributeError):
        result["attribute"] = getattr(exc, "name", None)
        result["object_type"] = type(getattr(exc, "obj", None)).__name__
    return result


def _load_inputs() -> tuple[dict, dict, dict]:
    pins = json.loads(PINS_PATH.read_text(encoding="utf-8"))
    evaluation_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    if _sha256(EVAL_SET_PATH) != pins["evaluation_set_sha256"]:
        raise RuntimeError("The evaluation set differs from its pinned SHA-256")
    repositories = {repo["id"]: repo for repo in evaluation_set["repositories"]}
    pinned_ids = set(pins["repositories"])
    if set(repositories) != pinned_ids:
        raise RuntimeError("Pinned repositories do not match the evaluation dataset")
    if sum(len(repo["cases"]) for repo in repositories.values()) != 120:
        raise RuntimeError("The pinned evaluation set must contain 120 queries")
    expected_counts = {"documenso": 40, "fastapi": 40, "django": 40}
    if {key: len(value["cases"]) for key, value in repositories.items()} != expected_counts:
        raise RuntimeError("Expected 40 queries per pinned repository")
    for repo_id, pin in pins["repositories"].items():
        if len(pin["commit"]) != 40 or any(
            character not in "0123456789abcdef" for character in pin["commit"].lower()
        ):
            raise RuntimeError(f"Invalid immutable commit pin for {repo_id}")
        if repositories[repo_id]["github_url"].removesuffix(".git") != pin[
            "github_url"
        ].removesuffix(".git"):
            raise RuntimeError(f"Repository URL mismatch for {repo_id}")
    return pins, evaluation_set, repositories


def _pinned_url(pin: dict) -> str:
    return f'{pin["github_url"].removesuffix(".git")}/tree/{pin["commit"]}'


def _load_runtime_settings():
    from dotenv import load_dotenv

    load_dotenv(SERVER_ROOT / ".env")

    from src.config import Settings

    production_collection = os.getenv(
        "QDRANT_COLLECTION", DEFAULT_PRODUCTION_COLLECTION
    ).strip()
    evaluation_collection = os.getenv(
        "QDRANT_EVAL_COLLECTION", DEFAULT_COLLECTION
    ).strip()
    if not evaluation_collection:
        raise RuntimeError("QDRANT_EVAL_COLLECTION must not be empty")
    if evaluation_collection == production_collection:
        raise RuntimeError("Evaluation collection must differ from production")

    os.environ["QDRANT_COLLECTION"] = evaluation_collection
    settings = Settings.from_env(require_external_services=False)
    if not settings.qdrant_url or not settings.qdrant_api_key:
        raise RuntimeError("Qdrant URL and direct API key are required")
    return settings, production_collection


def _qdrant_client(settings):
    from qdrant_client import QdrantClient

    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=settings.qdrant_timeout_seconds,
    )


def _verify_connection(settings, *, allow_missing_collection: bool) -> dict:
    client = _qdrant_client(settings)
    try:
        collections = client.get_collections()
        names = {item.name for item in collections.collections}
        exists = settings.qdrant_collection in names
        if not exists and not allow_missing_collection:
            raise RuntimeError("Designated evaluation collection does not exist")
        info = (
            client.get_collection(collection_name=settings.qdrant_collection)
            if exists
            else None
        )
        return {
            "authenticated_connectivity": True,
            "collection_exists": exists,
            "collection_status": (
                str(getattr(info.status, "value", info.status)) if info else None
            ),
            "points_count": getattr(info, "points_count", None) if info else None,
        }
    finally:
        client.close()


def _validate_source_paths(fetcher, repository: dict, pin: dict) -> dict:
    clone = fetcher.clone_repository(_pinned_url(pin))
    root = Path(clone["local_path"]).resolve()
    if clone.get("source_revision", "").lower() != pin["commit"].lower():
        raise RuntimeError("Fetched source revision did not match the pinned commit")
    expected = sorted(
        {path for case in repository["cases"] for path in case["expected_sources"]}
    )
    missing = []
    for relative_path in expected:
        target = (root / relative_path).resolve()
        if not target.is_relative_to(root) or not target.exists():
            missing.append(relative_path)
    fetcher.cleanup_repository(str(root))
    if missing:
        raise RuntimeError(f"Expected paths missing at pinned revision: {len(missing)}")
    return {
        "source_revision": clone["source_revision"],
        "expected_path_count": len(expected),
        "missing_path_count": 0,
    }


def prepare_corpus(args: argparse.Namespace) -> dict:
    if not args.authorize_eval_collection_write:
        raise PermissionError(
            "Corpus indexing requires --authorize-eval-collection-write"
        )
    pins, evaluation_set, repositories = _load_inputs()
    settings, _ = _load_runtime_settings()
    _verify_connection(settings, allow_missing_collection=True)

    from src.repo_fetcher import RepoFetcher
    from src.rag_system import CodebaseRAGSystem

    indexed = {}
    embedding_dimension = None
    with tempfile.TemporaryDirectory(prefix="code-compass-phase2c-") as workdir:
        fetcher = RepoFetcher(base_dir=workdir)
        path_validation = {
            repo_id: _validate_source_paths(fetcher, repositories[repo_id], pin)
            for repo_id, pin in pins["repositories"].items()
        }
        system = CodebaseRAGSystem(repo_dir=workdir, settings=settings)
        try:
            embedding_dimension = system.embedder.get_embedding_dim()
            for repo_number, repo_id in enumerate(pins["repositories"], start=1):
                repository = repositories[repo_id]
                pin = pins["repositories"][repo_id]
                repo = system.create_or_reset_repository(
                    _pinned_url(pin),
                    SESSION_KEY,
                    reindex=True,
                )
                system.index_repository(repo.id)
                state = system.repositories[repo.id]
                if state.status != "indexed":
                    raise RuntimeError(f"Indexing did not complete for {repo_id}")
                if state.source_revision != pin["commit"]:
                    raise RuntimeError(f"Indexed source revision mismatch for {repo_id}")
                indexed[repo_id] = {
                    "github_url": pin["github_url"],
                    "commit": pin["commit"],
                    "repository_key": state.repository_key,
                    "cache_generation": state.cache_generation,
                    "chunk_count": state.chunk_count,
                    "file_count": state.file_count,
                    "source_revision": state.source_revision,
                    "path_validation": path_validation[repo_id],
                    "repository_order": repo_number,
                }
        finally:
            system.reset_session_state()
            system.close()

    manifest = {
        "schema_version": 1,
        "status": "ready",
        "created_at": _timestamp(),
        "evaluation_set": str(EVAL_SET_PATH.relative_to(REPOSITORY_ROOT)),
        "evaluation_set_sha256": _sha256(EVAL_SET_PATH),
        "query_count": 120,
        "qdrant_collection": settings.qdrant_collection,
        "embedding_model": settings.embedding_model_id,
        "embedding_dimension": embedding_dimension,
        "connectivity": _verify_connection(
            settings,
            allow_missing_collection=False,
        ),
        "repositories": indexed,
    }
    _write_json(args.corpus_manifest, manifest)
    return {
        "status": "ready",
        "corpus_manifest": str(args.corpus_manifest),
        "query_count": 120,
        "repositories": indexed,
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
    return ordered[index]


def _distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "mean": statistics.fmean(values),
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "p99": _percentile(values, 99),
        "max": max(values),
    }


def _gpu_summary(torch) -> dict:
    if not torch.cuda.is_available():
        return {
            "available": False,
            "device": None,
            "peak_allocated_bytes": None,
            "peak_reserved_bytes": None,
        }
    return {
        "available": True,
        "device": torch.cuda.get_device_name(torch.cuda.current_device()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def _resource_summary() -> dict:
    max_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "peak_process_rss_bytes": max_rss if sys.platform == "darwin" else max_rss * 1024
    }


def _load_cached_repositories(system, pins: dict, manifest: dict) -> dict:
    loaded = {}
    for repo_number, (repo_id, pin) in enumerate(pins["repositories"].items(), start=1):
        repository_id = system.restore_repository_from_cache(
            _pinned_url(pin),
            SESSION_KEY,
            repo_number,
        )
        if repository_id is None:
            raise RuntimeError(f"Pinned repository cache is missing for {repo_id}")
        state = system.repositories[repository_id]
        expected = manifest["repositories"][repo_id]
        if (
            state.source_revision != pin["commit"]
            or state.cache_generation != expected["cache_generation"]
            or state.repository_key != expected["repository_key"]
        ):
            raise RuntimeError(f"Indexed corpus changed for {repo_id}")
        loaded[repo_id] = repository_id
    return loaded


def _evaluate_query(system, repository_id: int, case: dict, torch) -> dict:
    from evals.metrics import score_ranking
    from src.performance import capture_performance

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        with capture_performance(benchmark_mode=True) as profile:
            result = system.answer_question(
                repo_id=repository_id,
                session_key=SESSION_KEY,
                question=case["question"],
                top_k=TOP_K,
                history=case.get("turns", []),
                retrieval_only=True,
                debug_retrieval=True,
            )
        retrieval_latency = (time.perf_counter() - started) * 1000
    except Exception as exc:
        return {
            "id": case.get("id", case["question"]),
            "error": _error_summary(exc),
            "retrieval_latency_ms": (time.perf_counter() - started) * 1000,
        }

    profile_data = profile.as_dict()
    values = profile_data["values"]
    durations = profile_data["durations"]
    sources = result.get("sources", [])[:TOP_K]
    paths = [source.get("file_path", "") for source in sources]
    retrieval_debug = result.get("retrieval_debug", [])
    candidate_scores = {
        item["id"]: float(item["rerank_score"])
        for item in retrieval_debug
        if item.get("id") is not None and item.get("rerank_score") is not None
    }
    stage_counts = {
        "semantic": len({item.get("semantic_rank") for item in retrieval_debug if item.get("semantic_rank") is not None}),
        "bm25": len({item.get("bm25_rank") for item in retrieval_debug if item.get("bm25_rank") is not None}),
        "fused": len({item.get("fused_rank") for item in retrieval_debug if item.get("fused_rank") is not None}),
        "reranked": len(candidate_scores),
        "selected": len(sources),
        "reranker_inputs": int(profile_data["counters"].get("reranker.input_candidates", 0)),
    }
    rerank_ms = durations.get("reranker.total_wall", {}).get("total_ms", 0.0)
    selected = [
        {
            "file_path": source.get("file_path"),
            "line_start": source.get("line_start"),
            "line_end": source.get("line_end"),
            "symbol_name": source.get("symbol_name"),
            "rerank_score": source.get("rerank_score"),
            "semantic_score": source.get("semantic_score"),
            "final_score": source.get("final_score"),
        }
        for source in sources
    ]
    return {
        "id": case.get("id", case["question"]),
        "ranking": paths,
        "metrics": score_ranking(case["expected_sources"], paths),
        "selected_evidence": selected,
        "confidence": system._estimate_confidence(sources),
        "rerank_threshold_flags": {
            threshold: sum(score >= threshold for score in candidate_scores.values())
            for threshold in (0.05, 0.2)
        },
        "candidate_counts": stage_counts,
        "reranker_candidate_input_tokens": values.get("reranker.input_token_lengths", []),
        "reranker_latency_ms": rerank_ms,
        "reranker_candidates_per_second": (
            stage_counts["reranker_inputs"] / (rerank_ms / 1000)
            if rerank_ms > 0
            else None
        ),
        "retrieval_latency_ms": retrieval_latency,
        "gpu_memory": _gpu_summary(torch),
        "candidate_scores": candidate_scores,
        "retrieval_debug": retrieval_debug,
    }


def _evidence_key(source: dict) -> tuple:
    return (
        source.get("file_path"),
        source.get("line_start"),
        source.get("line_end"),
        source.get("symbol_name"),
    )


def _compare_case(baseline: dict, candidate: dict) -> dict:
    base_rank = baseline.get("ranking", [])
    candidate_rank = candidate.get("ranking", [])
    base_metrics = baseline.get("metrics", {})
    candidate_metrics = candidate.get("metrics", {})
    rank_entries = []
    all_paths = list(dict.fromkeys(base_rank + candidate_rank))
    for path in all_paths:
        base_position = base_rank.index(path) + 1 if path in base_rank else None
        candidate_position = (
            candidate_rank.index(path) + 1 if path in candidate_rank else None
        )
        if base_position != candidate_position:
            rank_entries.append(
                {
                    "file_path": path,
                    "baseline_rank": base_position,
                    "candidate_rank": candidate_position,
                    "rank_delta": (
                        candidate_position - base_position
                        if base_position is not None and candidate_position is not None
                        else None
                    ),
                }
            )
    base_evidence = baseline.get("selected_evidence", [])
    candidate_evidence = candidate.get("selected_evidence", [])
    base_keys = [_evidence_key(source) for source in base_evidence]
    candidate_keys = [_evidence_key(source) for source in candidate_evidence]
    base_key_set, candidate_key_set = set(base_keys), set(candidate_keys)
    union = base_key_set | candidate_key_set
    shared_scores = set(baseline.get("candidate_scores", {})) & set(
        candidate.get("candidate_scores", {})
    )
    baseline_candidate_ids = set(baseline.get("candidate_scores", {}))
    candidate_candidate_ids = set(candidate.get("candidate_scores", {}))
    score_differences = [
        abs(
            baseline["candidate_scores"][candidate_id]
            - candidate["candidate_scores"][candidate_id]
        )
        for candidate_id in shared_scores
    ]
    threshold_changes = {}
    for threshold in (0.05, 0.2):
        changed_ids = [
            candidate_id
            for candidate_id in shared_scores
            if (baseline["candidate_scores"][candidate_id] >= threshold)
            != (candidate["candidate_scores"][candidate_id] >= threshold)
        ]
        threshold_changes[str(threshold)] = changed_ids
    gains_losses = {}
    for metric in ("hit_at_1", "hit_at_5", "hit_at_8"):
        before = base_metrics.get(metric)
        after = candidate_metrics.get(metric)
        gains_losses[metric] = (
            "gain" if before == 0 and after == 1
            else "loss" if before == 1 and after == 0
            else "unchanged"
        )
    return {
        "ranking_differences": rank_entries,
        "ground_truth_hit_changes": gains_losses,
        "first_relevant_rank": {
            "baseline": base_metrics.get("first_relevant_rank"),
            "candidate": candidate_metrics.get("first_relevant_rank"),
        },
        "mrr_at_8_delta": (
            candidate_metrics["mrr_at_8"] - base_metrics["mrr_at_8"]
            if "mrr_at_8" in base_metrics and "mrr_at_8" in candidate_metrics
            else None
        ),
        "selected_evidence": {
            "baseline": base_evidence,
            "candidate": candidate_evidence,
            "exact_line_set_jaccard": (
                len(base_key_set & candidate_key_set) / len(union) if union else 1.0
            ),
            "same_ordered_lines": base_keys == candidate_keys,
        },
        "confidence": {
            "baseline": baseline.get("confidence"),
            "candidate": candidate.get("confidence"),
            "changed": baseline.get("confidence") != candidate.get("confidence"),
        },
        "rerank_threshold_crossings": threshold_changes,
        "numerical_parity": {
            "shared_candidate_count": len(shared_scores),
            "score_atol": SCORE_ATOL,
            "max_abs_score_difference": max(score_differences, default=0.0),
            "all_shared_scores_within_tolerance": all(
                difference <= SCORE_ATOL for difference in score_differences
            ),
        },
        "candidate_counts_identical": baseline.get("candidate_counts")
        == candidate.get("candidate_counts"),
        "candidate_set_identical": baseline_candidate_ids == candidate_candidate_ids,
        "candidate_set_difference": {
            "missing_from_candidate_count": len(
                baseline_candidate_ids - candidate_candidate_ids
            ),
            "new_in_candidate_count": len(
                candidate_candidate_ids - baseline_candidate_ids
            ),
        },
    }


def _summarize(records: list[dict]) -> dict:
    from evals.metrics import summarize_rankings

    successes = [record for record in records if "error" not in record]
    return {
        "query_count": len(records),
        "success_count": len(successes),
        "error_count": len(records) - len(successes),
        "error_rate": (len(records) - len(successes)) / len(records) if records else 0.0,
        "quality": summarize_rankings(
            [{"configuration": record["metrics"]} for record in successes],
            "configuration",
        ),
        "retrieval_latency_ms": _distribution(
            [record["retrieval_latency_ms"] for record in successes]
        ),
        "reranker_latency_ms": _distribution(
            [record["reranker_latency_ms"] for record in successes]
        ),
        "reranker_input_tokens": _distribution(
            [
                token_count
                for record in successes
                for token_count in record["reranker_candidate_input_tokens"]
            ]
        ),
        "candidate_counts": {
            stage: _distribution(
                [record["candidate_counts"][stage] for record in successes]
            )
            for stage in (
                "semantic",
                "bm25",
                "fused",
                "reranked",
                "selected",
                "reranker_inputs",
            )
        },
        "reranker_throughput_candidates_per_second": (
            sum(record["candidate_counts"]["reranker_inputs"] for record in successes)
            / (
                sum(record["reranker_latency_ms"] for record in successes) / 1000
            )
            if sum(record["reranker_latency_ms"] for record in successes) > 0
            else None
        ),
        "peak_gpu_memory_allocated_bytes": max(
            (
                record["gpu_memory"]["peak_allocated_bytes"]
                for record in successes
                if record["gpu_memory"]["peak_allocated_bytes"] is not None
            ),
            default=None,
        ),
        "peak_gpu_memory_reserved_bytes": max(
            (
                record["gpu_memory"]["peak_reserved_bytes"]
                for record in successes
                if record["gpu_memory"]["peak_reserved_bytes"] is not None
            ),
            default=None,
        ),
    }


def _quality_screen(config_a: dict, config_candidate: dict, per_repo: dict) -> dict:
    baseline = config_a["aggregate"]["quality"]
    candidate = config_candidate["aggregate"]["quality"]
    overall = {}
    for metric, minimum_delta in (
        ("hit_at_1", ACCEPTANCE_CRITERIA["quality"]["hit_at_1_minimum_delta_overall"]),
        ("hit_at_5", ACCEPTANCE_CRITERIA["quality"]["hit_at_5_minimum_delta_overall"]),
        ("hit_at_8", ACCEPTANCE_CRITERIA["quality"]["hit_at_8_minimum_delta_overall"]),
        ("mrr_at_8", ACCEPTANCE_CRITERIA["quality"]["mrr_at_8_minimum_delta_overall"]),
    ):
        delta = candidate.get(metric, 0.0) - baseline.get(metric, 0.0)
        overall[metric] = {
            "delta": delta,
            "minimum_delta": minimum_delta,
            "passes": delta >= minimum_delta,
        }
    repo_results = {}
    for repo_id, values in per_repo.items():
        base_repo = values["A"]["quality"]
        candidate_repo = values[config_candidate["id"]]["quality"]
        repo_results[repo_id] = {}
        for metric, minimum_delta in (
            ("hit_at_1", ACCEPTANCE_CRITERIA["quality"]["hit_at_1_minimum_delta_per_repository"]),
            ("hit_at_5", ACCEPTANCE_CRITERIA["quality"]["hit_at_5_minimum_delta_per_repository"]),
            ("hit_at_8", ACCEPTANCE_CRITERIA["quality"]["hit_at_8_minimum_delta_per_repository"]),
            ("mrr_at_8", ACCEPTANCE_CRITERIA["quality"]["mrr_at_8_minimum_delta_per_repository"]),
        ):
            delta = candidate_repo.get(metric, 0.0) - base_repo.get(metric, 0.0)
            repo_results[repo_id][metric] = {
                "delta": delta,
                "minimum_delta": minimum_delta,
                "passes": delta >= minimum_delta,
            }
    passes = all(item["passes"] for item in overall.values()) and all(
        item["passes"]
        for repo_metrics in repo_results.values()
        for item in repo_metrics.values()
    )
    return {
        "automated_noninferiority_pass": passes,
        "overall": overall,
        "per_repository": repo_results,
        "evidence_review_required": True,
    }


def _summarize_functional_changes(per_query: list[dict], config_id: str) -> dict:
    comparisons = [query["comparisons_vs_A"][config_id] for query in per_query]
    query_ids = [query["id"] for query in per_query]
    ground_truth = {}
    for metric in ("hit_at_1", "hit_at_5", "hit_at_8"):
        gains = [
            query_id
            for query_id, comparison in zip(query_ids, comparisons)
            if comparison["ground_truth_hit_changes"][metric] == "gain"
        ]
        losses = [
            query_id
            for query_id, comparison in zip(query_ids, comparisons)
            if comparison["ground_truth_hit_changes"][metric] == "loss"
        ]
        ground_truth[metric] = {
            "gains": len(gains),
            "losses": len(losses),
            "gain_query_ids": gains,
            "loss_query_ids": losses,
        }

    evidence_agreement = [
        item["selected_evidence"]["exact_line_set_jaccard"]
        for item in comparisons
    ]
    changed_evidence = [
        query_id
        for query_id, comparison in zip(query_ids, comparisons)
        if comparison["selected_evidence"]["exact_line_set_jaccard"] < 1.0
    ]
    confidence_changes = [
        query_id
        for query_id, comparison in zip(query_ids, comparisons)
        if comparison["confidence"]["changed"]
    ]
    threshold_changes = {
        threshold: [
            query_id
            for query_id, comparison in zip(query_ids, comparisons)
            if comparison["rerank_threshold_crossings"][threshold]
        ]
        for threshold in ("0.05", "0.2")
    }
    parity_cases = [item["numerical_parity"] for item in comparisons]
    return {
        "ground_truth_hit_gains_and_losses": ground_truth,
        "selected_evidence": {
            "mean_exact_line_set_jaccard": (
                statistics.fmean(evidence_agreement) if evidence_agreement else None
            ),
            "same_ordered_lines_query_count": sum(
                item["selected_evidence"]["same_ordered_lines"]
                for item in comparisons
            ),
            "changed_evidence_query_ids": changed_evidence,
        },
        "confidence_changed_query_ids": confidence_changes,
        "threshold_crossing_query_ids": threshold_changes,
        "candidate_count_changed_query_count": sum(
            not item["candidate_counts_identical"] for item in comparisons
        ),
        "candidate_set_changed_query_count": sum(
            not item["candidate_set_identical"] for item in comparisons
        ),
        "strict_numerical_parity": {
            "score_atol": SCORE_ATOL,
            "shared_candidate_count": sum(
                item["shared_candidate_count"] for item in parity_cases
            ),
            "max_abs_score_difference": max(
                (item["max_abs_score_difference"] for item in parity_cases),
                default=0.0,
            ),
            "queries_with_out_of_tolerance_scores": sum(
                not item["all_shared_scores_within_tolerance"]
                for item in parity_cases
            ),
        },
    }


def run_evaluation(args: argparse.Namespace) -> dict:
    import torch

    from src.rag_system import CodebaseRAGSystem

    pins, evaluation_set, repositories = _load_inputs()
    settings, _ = _load_runtime_settings()
    connectivity = _verify_connection(settings, allow_missing_collection=False)
    manifest = json.loads(args.corpus_manifest.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "ready"
        or manifest.get("evaluation_set_sha256") != _sha256(EVAL_SET_PATH)
        or manifest.get("qdrant_collection") != settings.qdrant_collection
    ):
        raise RuntimeError("Corpus manifest does not match the current pinned evaluation")

    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "created_at": _timestamp(),
        "measurements_executed": True,
        "acceptance_criteria": ACCEPTANCE_CRITERIA,
        "strict_numerical_parity_is_separate_from_functional_quality": True,
        "cache_policy": {
            "common_full_corpus_warmup_queries": 0,
            "per_configuration_warmup_queries_per_repository": args.warmup_queries,
            "measured_queries_per_configuration": 120,
            "same_qdrant_cache_generation_required": True,
            "retrieval_results_cached_between_queries": False,
            "qdrant_server_cache": "warm state; not flushed by this runner",
        },
        "evaluation_set_sha256": _sha256(EVAL_SET_PATH),
        "corpus_manifest": str(args.corpus_manifest),
        "qdrant_collection": settings.qdrant_collection,
        "connectivity": connectivity,
        "configurations": {},
        "overall": {},
        "per_repository": {},
        "per_query_results": [],
    }
    all_records = {config["id"]: {} for config in CONFIGURATIONS}
    gpu_environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": (
            torch.cuda.get_device_name(torch.cuda.current_device())
            if torch.cuda.is_available()
            else None
        ),
    }

    with tempfile.TemporaryDirectory(prefix="code-compass-phase2c-run-") as workdir:
        cache_warm_settings = replace(
            settings,
            reranker_logits_mode="full_logits",
            rerank_batch_size=4,
        )
        cache_warm_system = CodebaseRAGSystem(
            repo_dir=workdir,
            settings=cache_warm_settings,
        )
        cache_warm_count = 0
        try:
            warm_repository_ids = _load_cached_repositories(
                cache_warm_system, pins, manifest
            )
            for repo_id, repository in repositories.items():
                for case in repository["cases"]:
                    _evaluate_query(
                        cache_warm_system,
                        warm_repository_ids[repo_id],
                        case,
                        torch,
                    )
                    cache_warm_count += 1
            result["cache_policy"]["common_full_corpus_warmup_queries"] = (
                cache_warm_count
            )
        finally:
            cache_warm_system.reset_session_state()
            cache_warm_system.close()

        for config in CONFIGURATIONS:
            variant_settings = replace(
                settings,
                reranker_logits_mode=config["logits_mode"],
                rerank_batch_size=config["batch_size"],
            )
            system = CodebaseRAGSystem(repo_dir=workdir, settings=variant_settings)
            try:
                repository_ids = _load_cached_repositories(
                    system, pins, manifest
                )
                for repo_id, repository in repositories.items():
                    warmup_cases = repository["cases"][: args.warmup_queries]
                    for case in warmup_cases:
                        _evaluate_query(
                            system,
                            repository_ids[repo_id],
                            case,
                            torch,
                        )
                for repo_id, repository in repositories.items():
                    for case in repository["cases"]:
                        record = _evaluate_query(
                            system,
                            repository_ids[repo_id],
                            case,
                            torch,
                        )
                        record["repo"] = repo_id
                        all_records[config["id"]][record["id"]] = record
            finally:
                system.reset_session_state()
                system.close()

    summaries = {}
    for config in CONFIGURATIONS:
        records = [
            all_records[config["id"]][case.get("id", case["question"])]
            for repo in evaluation_set["repositories"]
            for case in repo["cases"]
        ]
        by_repo = {
            repo["id"]: _summarize(
                [
                    all_records[config["id"]][case.get("id", case["question"])]
                    for case in repo["cases"]
                ]
            )
            for repo in evaluation_set["repositories"]
        }
        summaries[config["id"]] = {
            **config,
            "aggregate": _summarize(records),
            "per_repository": by_repo,
            "queries": records,
        }

    per_query = []
    per_repo_results = {}
    for repo in evaluation_set["repositories"]:
        repo_id = repo["id"]
        per_repo_results[repo_id] = {
            config["id"]: summaries[config["id"]]["per_repository"][repo_id]
            for config in CONFIGURATIONS
        }
        for case in repo["cases"]:
            case_id = case.get("id", case["question"])
            baseline = all_records["A"][case_id]
            comparisons = {}
            for config in CONFIGURATIONS[1:]:
                candidate = all_records[config["id"]][case_id]
                comparisons[config["id"]] = _compare_case(baseline, candidate)
            per_query.append(
                {
                    "id": case_id,
                    "repo": repo_id,
                    "question": case["question"],
                    "expected_sources": case["expected_sources"],
                    "configurations": {
                        config["id"]: all_records[config["id"]][case_id]
                        for config in CONFIGURATIONS
                    },
                    "comparisons_vs_A": comparisons,
                }
            )

    for config in CONFIGURATIONS:
        summaries[config["id"]].pop("queries")
        if config["id"] != "A":
            summaries[config["id"]]["functional_comparison_vs_A"] = (
                _summarize_functional_changes(per_query, config["id"])
            )
            for repo in evaluation_set["repositories"]:
                repo_queries = [
                    query for query in per_query if query["repo"] == repo["id"]
                ]
                per_repo_results[repo["id"]][config["id"]][
                    "functional_comparison_vs_A"
                ] = _summarize_functional_changes(repo_queries, config["id"])
    result["configurations"] = summaries
    result["overall"] = {
        config["id"]: summaries[config["id"]]["aggregate"]
        for config in CONFIGURATIONS
    }
    result["per_repository"] = per_repo_results
    result["per_query_results"] = per_query
    result["environment"] = {**gpu_environment, **_resource_summary()}
    for config in CONFIGURATIONS[1:]:
        operational_pass = (
            summaries[config["id"]]["aggregate"]["error_rate"]
            <= ACCEPTANCE_CRITERIA["operational"]["maximum_error_rate"]
        )
        result["configurations"][config["id"]]["quality_acceptance_screen"] = (
            _quality_screen(
                summaries["A"],
                summaries[config["id"]],
                per_repo_results,
            )
        )
        screen = result["configurations"][config["id"]][
            "quality_acceptance_screen"
        ]
        screen["zero_error_rate_pass"] = operational_pass
        screen["automated_noninferiority_pass"] = (
            screen["automated_noninferiority_pass"] and operational_pass
        )
        relevant = [
            query["comparisons_vs_A"][config["id"]]
            for query in per_query
        ]
        result["configurations"][config["id"]]["numerical_parity"] = {
            "score_atol": SCORE_ATOL,
            "compared_query_count": len(relevant),
            "queries_with_out_of_tolerance_scores": sum(
                not item["numerical_parity"]["all_shared_scores_within_tolerance"]
                for item in relevant
            ),
            "queries_with_candidate_count_changes": sum(
                not item["candidate_counts_identical"] for item in relevant
            ),
            "queries_with_candidate_set_changes": sum(
                not item["candidate_set_identical"] for item in relevant
            ),
            "strict_parity_is_not_a_functional_quality_verdict": True,
        }
    result["status"] = (
        "complete"
        if all(
            summary["aggregate"]["error_count"] == 0
            for summary in summaries.values()
        )
        else "complete_with_query_errors"
    )
    result["measurements_executed"] = True
    _write_json(args.output, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-corpus", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument(
        "--authorize-eval-collection-write",
        action="store_true",
        help="Authorize pinned-corpus indexing in QDRANT_EVAL_COLLECTION",
    )
    parser.add_argument(
        "--corpus-manifest",
        type=Path,
        default=SERVER_ROOT / "evals/fixtures/phase2c_corpus_manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SERVER_ROOT / "evals/results/phase2c_retrieval_results.json",
    )
    parser.add_argument("--warmup-queries", type=int, default=3)
    args = parser.parse_args()
    if args.warmup_queries < 0:
        parser.error("--warmup-queries must be non-negative")
    if args.run and args.authorize_eval_collection_write:
        parser.error("--authorize-eval-collection-write applies only to --prepare-corpus")

    try:
        result = prepare_corpus(args) if args.prepare_corpus else run_evaluation(args)
    except Exception as exc:
        result = {
            "schema_version": 1,
            "status": "failed",
            "created_at": _timestamp(),
            "measurements_executed": False,
            "error": _error_summary(exc),
        }
        if args.run:
            _write_json(args.output, result)
        print(json.dumps(result, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
