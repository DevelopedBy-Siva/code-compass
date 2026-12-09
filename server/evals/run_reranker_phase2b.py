"""Numerical validation and reranker batch-size benchmarking for Phase 2B."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers
import torch.nn.functional as F


SERVER_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVER_ROOT.parent
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.run_reranker_ab_benchmark import build_pools, candidates_for
from src.embeddings import EmbeddingGenerator
from src.hybrid_search import HybridSearchEngine, RERANK_MAX_LENGTH
from src.rag_system import CodebaseRAGSystem


DEFAULT_BATCH_SIZES = (1, 2, 4, 8, 16, 32)
DEFAULT_COUNTS = (32, 64, 96)
DEFAULT_WORKLOADS = ("short", "medium", "long", "mixed")
NUMERICAL_LENGTHS = (2048, 4096, 6144, 8192)
NUMERICAL_QUERIES = (
    "How are evaluation results measured and summarized?",
    "How does the repository index code and create chunks?",
    "Where is the reranker model initialized and scored?",
    "How are retrieved code chunks prioritized as answer evidence?",
)
SCORE_ATOL = 0.0001
NEAR_TIE_SCORE_DELTA = 0.0001
RERANK_SCORE_THRESHOLDS = (0.05, 0.2)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_output(*arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def percentile(values: list[float], value: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * value / 100
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "min": round(min(values), 3),
        "mean": round(statistics.fmean(values), 3),
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
        "p99": round(percentile(values, 99), 3),
        "max": round(max(values), 3),
    }


def compare_scores(
    baseline: list[float],
    candidate: list[float],
    *,
    atol: float = SCORE_ATOL,
) -> dict[str, Any]:
    if len(baseline) != len(candidate):
        raise ValueError("Score vectors have different lengths")
    differences = [
        abs(left - right) for left, right in zip(baseline, candidate)
    ]
    base_order = sorted(
        range(len(baseline)), key=lambda index: (-baseline[index], index)
    )
    candidate_order = sorted(
        range(len(candidate)), key=lambda index: (-candidate[index], index)
    )
    denominator = len(baseline)
    return {
        "candidate_count": denominator,
        "score_atol": atol,
        "max_abs_difference": max(differences, default=0.0),
        "mean_abs_difference": (
            statistics.fmean(differences) if differences else 0.0
        ),
        "within_tolerance_count": sum(diff <= atol for diff in differences),
        "all_within_tolerance": all(diff <= atol for diff in differences),
        "exact_order_agreement": base_order == candidate_order,
        "top_k": {
            str(k): {
                "effective_k": min(k, denominator),
                "ordered_agreement": base_order[:k] == candidate_order[:k],
                "set_overlap": (
                    len(set(base_order[:k]) & set(candidate_order[:k]))
                    / min(k, denominator)
                    if denominator
                    else 1.0
                ),
            }
            for k in (1, 5, 8)
        },
        "baseline_order": base_order,
        "candidate_order": candidate_order,
    }


def rank_correlation(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: (-values[i], i))
        result = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            rank = ((start + 1) + end) / 2
            for pos in range(start, end):
                result[order[pos]] = rank
            start = end
        return result

    left_ranks, right_ranks = ranks(left), ranks(right)
    left_mean = statistics.fmean(left_ranks)
    right_mean = statistics.fmean(right_ranks)
    covariance = sum(
        (a - left_mean) * (b - right_mean)
        for a, b in zip(left_ranks, right_ranks)
    )
    left_variance = sum((a - left_mean) ** 2 for a in left_ranks)
    right_variance = sum((b - right_mean) ** 2 for b in right_ranks)
    denominator = math.sqrt(left_variance * right_variance)
    return 1.0 if denominator == 0 else covariance / denominator


def padding_statistics(active_lengths: list[int], padded_widths: list[int]) -> dict:
    if len(active_lengths) != len(padded_widths):
        raise ValueError("Each batch must have active and allocated token counts")
    active = sum(active_lengths)
    allocated = sum(padded_widths)
    return {
        "active_tokens": active,
        "padded_token_slots": allocated - active,
        "total_token_slots": allocated,
        "efficiency": active / allocated if allocated else 1.0,
        "batch_count": len(active_lengths),
    }


def _rerank_documents(engine: HybridSearchEngine, candidates: list[dict]) -> list[str]:
    return [
        f'{item["file_path"]}\n{item.get("signature") or ""}\n{item["content"]}'
        for item in candidates
    ]


def _expanded_content(
    engine: HybridSearchEngine,
    query: str,
    source: dict,
    target_tokens: int,
) -> str:
    base = source["content"].strip()
    if not base:
        raise ValueError("Numerical input excerpts must not be empty")
    content = base
    while len(
        engine.reranker_tokenizer.encode(
            engine._format_rerank_pair(query, f'{source["file_path"]}\n{content}'),
            add_special_tokens=False,
        )
    ) < target_tokens:
        content = f"{content}\n{base}"
    return content


def prepare_target_batch(
    engine: HybridSearchEngine,
    query: str,
    candidates: list[dict],
    target_length: int,
) -> tuple[dict[str, torch.Tensor], dict]:
    content_limit = (
        target_length
        - len(engine._prefix_token_ids)
        - len(engine._suffix_token_ids)
    )
    pairs = [
        engine._format_rerank_pair(
            query,
            f'{item["file_path"]}\n{item.get("signature") or ""}\n{item["content"]}',
        )
        for item in candidates
    ]
    encoded = engine.reranker_tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=content_limit,
        add_special_tokens=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    if encoded["input_ids"].shape[1] != content_limit:
        raise RuntimeError("The longest numerical example did not reach its target")

    batch_size, content_width = encoded["input_ids"].shape
    prefix = torch.tensor(engine._prefix_token_ids, dtype=torch.long)
    suffix = torch.tensor(engine._suffix_token_ids, dtype=torch.long)
    sequence_width = len(prefix) + content_width + len(suffix)
    if sequence_width != target_length:
        raise RuntimeError("Numerical sequence width differs from target length")
    input_ids = torch.full(
        (batch_size, sequence_width),
        engine.reranker_tokenizer.pad_token_id,
        dtype=torch.long,
    )
    attention_mask = torch.zeros_like(input_ids)
    for row in range(batch_size):
        content = encoded["input_ids"][row][
            encoded["attention_mask"][row].bool()
        ]
        sequence = torch.cat((prefix, content, suffix))
        offset = sequence_width - len(sequence)
        input_ids[row, offset:] = sequence
        attention_mask[row, offset:] = 1

    suffix_ids = torch.tensor(
        engine._suffix_token_ids,
        device=input_ids.device,
        dtype=input_ids.dtype,
    )
    if not torch.all(input_ids[:, -len(suffix_ids) :] == suffix_ids):
        raise RuntimeError("Numerical input prompt suffix was not preserved")
    if not torch.all(attention_mask[:, -len(suffix_ids) :] == 1):
        raise RuntimeError("Numerical input attention mask omits the prompt suffix")
    if not torch.any(attention_mask[:, 0] == 0):
        raise RuntimeError("Numerical batch did not include left padding")

    input_lengths = [int(value) for value in attention_mask.sum(dim=1).tolist()]
    inputs = {
        "input_ids": input_ids.to(engine.device),
        "attention_mask": attention_mask.to(engine.device),
    }
    return inputs, {
        "target_sequence_length": target_length,
        "actual_sequence_width": sequence_width,
        "input_token_lengths": input_lengths,
        "padding_tokens": int(input_ids.numel() - attention_mask.sum().item()),
        "source_paths": [item["file_path"] for item in candidates],
        "left_padding_present": True,
        "suffix_and_mask_valid": True,
    }


def _run_with_head_input(
    engine: HybridSearchEngine,
    inputs: dict[str, torch.Tensor],
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    captured = []

    def capture(_module, args):
        captured.append(args[0].detach().clone())

    handle = engine.reranker.lm_head.register_forward_pre_hook(capture)
    previous_mode = engine.reranker_logits_mode
    try:
        engine.reranker_logits_mode = mode
        with torch.inference_mode():
            output = engine._forward_reranker(inputs)
        hidden_at_head = captured[0]
        final_logits = output[:, -1:, :]
        label_logits = torch.stack(
            [
                final_logits[:, 0, engine._no_token_id],
                final_logits[:, 0, engine._yes_token_id],
            ],
            dim=1,
        ).float()
        return hidden_at_head, label_logits.detach().cpu()
    finally:
        engine.reranker_logits_mode = previous_mode
        handle.remove()


def _label_logits_from_projection(engine, projected: torch.Tensor) -> torch.Tensor:
    final = projected[:, -1, :]
    labels = torch.stack(
        [final[:, engine._no_token_id], final[:, engine._yes_token_id]],
        dim=1,
    )
    return labels.float().detach().cpu()


def _difference(left: torch.Tensor, right: torch.Tensor) -> dict:
    diff = (left.float() - right.float()).abs()
    return {
        "max_abs_difference": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_abs_difference": float(diff.mean().item()) if diff.numel() else 0.0,
        "exact": bool(torch.equal(left, right)),
    }


def _scores(label_logits: torch.Tensor) -> list[float]:
    return torch.softmax(label_logits.float(), dim=1)[:, 1].tolist()


def _downstream_decisions(
    question: str,
    candidates: list[dict],
    scores: list[float],
) -> dict:
    rag = object.__new__(CodebaseRAGSystem)
    prepared = []
    for candidate, score in zip(candidates, scores):
        item = dict(candidate)
        item.update(
            {
                "id": str(candidate["benchmark_index"]),
                "rerank_score": score,
                "semantic_score": 0.3,
                "rrf_score": 1.0 / (60 + candidate["benchmark_index"] + 1),
                "path_score": 0.0,
                "symbol_type": "function",
            }
        )
        prepared.append(item)
    prioritized = rag._prioritize_results(
        question,
        question,
        prepared,
        top_k=len(prepared),
    )
    answer_ranked = rag._rank_sources_for_answer(question, prioritized)
    selected = rag._select_answer_sources(
        question,
        prioritized,
        top_k=min(4, len(prioritized)),
    )
    return {
        "prioritized_ids": [item["id"] for item in prioritized],
        "final_scores_by_id": {
            item["id"]: float(item["final_score"]) for item in prioritized
        },
        "answer_ranked_ids": [item["id"] for item in answer_ranked],
        "answer_rank_scores_by_id": {
            item["id"]: float(item["answer_rank_score"]) for item in answer_ranked
        },
        "selected_ids": [item["id"] for item in selected],
        "confidence": rag._estimate_confidence(selected),
        "threshold_decisions": {
            str(threshold): [
                int(candidate["benchmark_index"])
                for candidate, score in zip(candidates, scores)
                if score >= threshold
            ]
            for threshold in RERANK_SCORE_THRESHOLDS
        },
    }


def _decision_threshold_changes(
    baseline: list[float], candidate: list[float]
) -> dict[str, int]:
    return {
        str(threshold): sum(
            (left >= threshold) != (right >= threshold)
            for left, right in zip(baseline, candidate)
        )
        for threshold in RERANK_SCORE_THRESHOLDS
    }


def make_numerical_candidates(
    engine: HybridSearchEngine,
    pools: dict[str, list[dict]],
    query: str,
    query_index: int,
    target_length: int,
) -> list[dict]:
    ordered_sources = pools["short"] + pools["medium"] + pools["long"]
    distinct = []
    paths = set()
    for offset in range(len(ordered_sources)):
        source = ordered_sources[(query_index * 7 + offset) % len(ordered_sources)]
        if source["file_path"] in paths:
            continue
        paths.add(source["file_path"])
        distinct.append(source)
        if len(distinct) == 4:
            break
    if len(distinct) != 4:
        raise RuntimeError("Could not select four distinct source excerpts")

    target_content_length = (
        target_length
        - len(engine._prefix_token_ids)
        - len(engine._suffix_token_ids)
    )
    fractions = (1.0, 0.72, 0.43, 0.08)
    candidates = []
    for index, (source, fraction) in enumerate(zip(distinct, fractions)):
        body_target = max(1, int(target_content_length * fraction))
        content = _expanded_content(engine, query, source, body_target)
        candidates.append(
            {
                "benchmark_index": index,
                "file_path": source["file_path"],
                "signature": source.get("signature") or "",
                "content": content,
                "source_excerpt_sha256": source["sha256"],
            }
        )
    return candidates


def replay_phase2a_truncated_case(engine, pools, input_payload) -> dict:
    query = input_payload["query"]
    source = pools["long"][0]
    candidate = {
        "benchmark_index": 0,
        "file_path": source["file_path"],
        "signature": "",
        "content": source["content"] * 12,
        "source_excerpt_sha256": source["sha256"],
    }
    inputs = engine._prepare_rerank_inputs(
        query,
        _rerank_documents(engine, [candidate]),
    )
    input_length = int(inputs["attention_mask"].sum(dim=1)[0].item())
    if input_length != RERANK_MAX_LENGTH:
        raise RuntimeError("Historical Phase 2A replay did not reach 8192 tokens")
    full_hidden, actual_full_labels = _run_with_head_input(
        engine,
        inputs,
        "full_logits",
    )
    optimized_hidden, actual_optimized_labels = _run_with_head_input(
        engine,
        inputs,
        "last_token_logits",
    )
    with torch.inference_mode():
        full_projection = engine.reranker.lm_head(full_hidden)
        same_hidden_full = _label_logits_from_projection(engine, full_projection)
        del full_projection
        final_hidden = full_hidden[:, -1:, :]
        last_projection = engine.reranker.lm_head(final_hidden)
        same_hidden_last = _label_logits_from_projection(engine, last_projection)
        del last_projection
    phase2a = json.loads(
        (SERVER_ROOT / "evals/fixtures/phase2a_parity_reference.json").read_text()
    )["truncated_single"]
    return {
        "case_type": "replay of preserved Phase 2A single-candidate truncated input",
        "query": query,
        "source_path": candidate["file_path"],
        "source_excerpt_sha256": source["sha256"],
        "sequence_length": input_length,
        "full_hidden_shape_at_lm_head": [int(v) for v in full_hidden.shape],
        "optimized_hidden_shape_at_lm_head": [
            int(v) for v in optimized_hidden.shape
        ],
        "final_hidden_state_difference": _difference(
            full_hidden[:, -1:, :],
            optimized_hidden[:, -1:, :],
        ),
        "same_hidden_state_projection": {
            "raw_yes_no_logits": _difference(same_hidden_full, same_hidden_last),
            "score_comparison": compare_scores(
                _scores(same_hidden_full),
                _scores(same_hidden_last),
            ),
        },
        "independent_forward_passes": {
            "raw_yes_no_logits": _difference(
                actual_full_labels,
                actual_optimized_labels,
            ),
            "full_scores": _scores(actual_full_labels),
            "last_token_scores": _scores(actual_optimized_labels),
            "score_comparison": compare_scores(
                _scores(actual_full_labels),
                _scores(actual_optimized_labels),
            ),
        },
        "preserved_phase2a_result": {
            "score_max_abs_difference": phase2a["relevance_scores"][
                "max_abs_difference"
            ],
            "strict_score_tolerance": phase2a["relevance_scores"]["atol"],
            "strict_tolerance_passed": phase2a["relevance_scores"][
                "all_within_tolerance"
            ],
            "raw_logit_max_abs_difference": phase2a["raw_yes_no_logits"][
                "max_abs_difference"
            ],
        },
    }


def run_numerical_validation(engine, pools, input_payload) -> dict:
    cases = []
    for target_length in NUMERICAL_LENGTHS:
        for query_index, query in enumerate(NUMERICAL_QUERIES):
            candidates = make_numerical_candidates(
                engine,
                pools,
                query,
                query_index,
                target_length,
            )
            inputs, input_metadata = prepare_target_batch(
                engine,
                query,
                candidates,
                target_length,
            )
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            full_hidden, actual_full_labels = _run_with_head_input(
                engine,
                inputs,
                "full_logits",
            )
            optimized_hidden, actual_optimized_labels = _run_with_head_input(
                engine,
                inputs,
                "last_token_logits",
            )
            final_full_hidden = full_hidden[:, -1:, :]
            hidden_difference = _difference(
                final_full_hidden,
                optimized_hidden[:, -1:, :],
            )

            with torch.inference_mode():
                full_projection = engine.reranker.lm_head(full_hidden)
                same_hidden_full_labels = _label_logits_from_projection(
                    engine,
                    full_projection,
                )
                del full_projection
                last_projection = engine.reranker.lm_head(final_full_hidden)
                same_hidden_last_labels = _label_logits_from_projection(
                    engine,
                    last_projection,
                )
                del last_projection

            same_hidden_logits_difference = _difference(
                same_hidden_full_labels,
                same_hidden_last_labels,
            )
            actual_logits_difference = _difference(
                actual_full_labels,
                actual_optimized_labels,
            )
            same_hidden_score_difference = _difference(
                torch.tensor(_scores(same_hidden_full_labels)),
                torch.tensor(_scores(same_hidden_last_labels)),
            )
            actual_full_scores = _scores(actual_full_labels)
            actual_optimized_scores = _scores(actual_optimized_labels)
            full_decisions = _downstream_decisions(
                query,
                candidates,
                actual_full_scores,
            )
            optimized_decisions = _downstream_decisions(
                query,
                candidates,
                actual_optimized_scores,
            )
            cases.append(
                {
                    "query": query,
                    "target_length": target_length,
                    "input": input_metadata,
                    "hidden_state_at_lm_head": hidden_difference,
                    "same_hidden_state_projection": {
                        "raw_yes_no_logits": same_hidden_logits_difference,
                        "relevance_scores": same_hidden_score_difference,
                        "full_logits_shape": [
                            len(candidates),
                            target_length,
                            int(engine.reranker.config.vocab_size),
                        ],
                        "last_token_logits_shape": [
                            len(candidates),
                            1,
                            int(engine.reranker.config.vocab_size),
                        ],
                    },
                    "independent_forward_passes": {
                        "raw_yes_no_logits": actual_logits_difference,
                        "full_scores": actual_full_scores,
                        "last_token_scores": actual_optimized_scores,
                        "score_comparison": compare_scores(
                            actual_full_scores,
                            actual_optimized_scores,
                        ),
                        "rerank_threshold_changes": _decision_threshold_changes(
                            actual_full_scores,
                            actual_optimized_scores,
                        ),
                        "downstream_decisions": {
                            "full_logits": full_decisions,
                            "last_token_logits": optimized_decisions,
                            "prioritized_order_agreement": (
                                full_decisions["prioritized_ids"]
                                == optimized_decisions["prioritized_ids"]
                            ),
                            "selected_sources_agreement": (
                                full_decisions["selected_ids"]
                                == optimized_decisions["selected_ids"]
                            ),
                            "confidence_agreement": (
                                full_decisions["confidence"]
                                == optimized_decisions["confidence"]
                            ),
                        },
                    },
                    "cuda_peak_allocated_bytes": int(
                        torch.cuda.max_memory_allocated()
                    ),
                    "cuda_peak_reserved_bytes": int(
                        torch.cuda.max_memory_reserved()
                    ),
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }
            )
            del full_hidden, optimized_hidden, inputs
            torch.cuda.empty_cache()

    historical_case = replay_phase2a_truncated_case(engine, pools, input_payload)
    return {
        "status": "complete",
        "queries": list(NUMERICAL_QUERIES),
        "target_lengths": list(NUMERICAL_LENGTHS),
        "score_atol": SCORE_ATOL,
        "rerank_score_thresholds": list(RERANK_SCORE_THRESHOLDS),
        "downstream_logic": {
            "confidence": "high if at least 3 sources and top rerank_score >= 0.2 or semantic_score >= 0.75; medium if top rerank_score >= 0.05 or semantic_score >= 0.45; else low",
            "prioritization": "rerank min-max contributes 0.50; RRF 0.20; path 0.12; canonical-path 0.10; intent 0.08",
            "selection": "rank-based source selection with max two sources per file; no absolute relevance-score cutoff",
            "semantic_score_in_this_probe": "fixed synthetic 0.3 to isolate reranker score contribution; not a Qdrant retrieval evaluation",
        },
        "cases": cases,
        "phase2a_truncated_single_replay": historical_case,
    }


def count_padding(engine, query, candidates, batch_size) -> dict:
    active_lengths = []
    widths = []
    for start in range(0, len(candidates), batch_size):
        docs = _rerank_documents(engine, candidates[start : start + batch_size])
        inputs = engine._prepare_rerank_inputs(query, docs)
        active_lengths.append(int(inputs["attention_mask"].sum(dim=1).sum().item()))
        widths.append(int(inputs["input_ids"].shape[0] * inputs["input_ids"].shape[1]))
        del inputs
    stats = padding_statistics(active_lengths, widths)
    return {
        "active_input_tokens": stats["active_tokens"],
        "padded_token_slots": stats["padded_token_slots"],
        "total_token_slots": stats["total_token_slots"],
        "padding_efficiency": stats["efficiency"],
        "batch_widths": widths,
    }


def scores_by_index(ranked: list[dict]) -> list[float]:
    scores = [0.0] * len(ranked)
    for item in ranked:
        scores[int(item["benchmark_index"])] = float(item["rerank_score"])
    return scores


def run_measurement(
    engine,
    query,
    candidates,
    batch_size,
    warmups,
    iterations,
) -> dict:
    engine.rerank_batch_size = batch_size
    padding = count_padding(engine, query, candidates, batch_size)
    errors = []
    attempted = 0
    try:
        torch.cuda.empty_cache()
        for _ in range(warmups):
            engine.rerank(query, candidates)
            torch.cuda.synchronize()
    except Exception as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
        return {
            "batch_size": batch_size,
            "warmup_iterations": warmups,
            "measured_iterations": iterations,
            "attempted_iterations": 0,
            "success_count": 0,
            "error_count": 1,
            "error_rate": 1.0,
            "error_types": [type(exc).__name__],
            "out_of_memory": isinstance(exc, torch.cuda.OutOfMemoryError),
            "latency_ms": {},
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "padding": padding,
        }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    latencies = []
    elapsed_start = time.perf_counter()
    final_scores = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        started = time.perf_counter()
        attempted += 1
        try:
            ranked = engine.rerank(query, candidates)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - started) * 1000)
            final_scores = scores_by_index(ranked)
        except Exception as exc:
            errors.append(type(exc).__name__)
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
                break
    elapsed = time.perf_counter() - elapsed_start
    return {
        "batch_size": batch_size,
        "warmup_iterations": warmups,
        "measured_iterations": iterations,
        "attempted_iterations": attempted,
        "success_count": len(latencies),
        "error_count": len(errors),
        "error_rate": len(errors) / attempted if attempted else 0.0,
        "error_types": errors,
        "out_of_memory": "OutOfMemoryError" in errors,
        "latency_ms": summarize(latencies),
        "latency_samples_ms": [round(value, 3) for value in latencies],
        "throughput_candidates_per_second": (
            round(len(latencies) * len(candidates) / elapsed, 3)
            if elapsed > 0
            else None
        ),
        "elapsed_seconds": round(elapsed, 3),
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        "padding": padding,
        "scores_by_candidate_index": final_scores,
    }


def decision_signature(query: str, candidates: list[dict], scores: list[float]) -> dict:
    decision = _downstream_decisions(query, candidates, scores)
    return {
        "prioritized_ids": decision["prioritized_ids"],
        "selected_ids": decision["selected_ids"],
        "confidence": decision["confidence"],
    }


def _candidate_pool_signature(candidates: list[dict]) -> list[dict]:
    return [
        {
            "benchmark_index": int(item["benchmark_index"]),
            "file_path": item["file_path"],
            "source_sha256": item.get("sha256"),
        }
        for item in candidates
    ]


def run_grid(
    engine,
    pools,
    batch_sizes,
    counts,
    workloads,
    warmups,
    iterations,
) -> dict:
    results = {}
    candidates_by_case = {}
    for batch_size in sorted(batch_sizes):
        for count in sorted(counts):
            for workload in workloads:
                query = "How are evaluation results measured and summarized?"
                candidates = candidates_for(
                    pools[workload],
                    count,
                    workload_name=workload,
                )
                key = f"{workload}/{count}"
                candidates_by_case[key] = candidates
                case = results.setdefault(
                    key,
                    {
                        "workload": workload,
                        "candidate_count": count,
                        "query": query,
                        "source_candidates": _candidate_pool_signature(candidates),
                        "batch_sizes": {},
                    },
                )
                measured = run_measurement(
                    engine,
                    query,
                    candidates,
                    batch_size,
                    warmups,
                    iterations,
                )
                case["batch_sizes"][str(batch_size)] = measured

    for key, case in results.items():
        measurements = case["batch_sizes"]
        reference_size = "4" if "4" in measurements else next(iter(measurements))
        reference = measurements[reference_size]
        reference_scores = reference.get("scores_by_candidate_index", [])
        if len(reference_scores) != case["candidate_count"]:
            case["comparison_reference_batch_size"] = None
            continue
        case["comparison_reference_batch_size"] = int(reference_size)
        reference_candidates = candidates_by_case[key]
        reference_decisions = decision_signature(
            case["query"],
            reference_candidates,
            reference_scores,
        )
        for size, measured in measurements.items():
            scores = measured.get("scores_by_candidate_index", [])
            if len(scores) != case["candidate_count"]:
                measured["comparison_to_reference"] = None
                continue
            comparison = compare_scores(reference_scores, scores)
            comparison["spearman_rank_correlation"] = rank_correlation(
                reference_scores,
                scores,
            )
            current_decisions = decision_signature(
                case["query"],
                reference_candidates,
                scores,
            )
            comparison["rerank_score_threshold_changes"] = (
                _decision_threshold_changes(reference_scores, scores)
            )
            comparison["downstream_decisions"] = {
                "prioritized_order_agreement": (
                    current_decisions["prioritized_ids"]
                    == reference_decisions["prioritized_ids"]
                ),
                "selected_sources_agreement": (
                    current_decisions["selected_ids"]
                    == reference_decisions["selected_ids"]
                ),
                "confidence_agreement": (
                    current_decisions["confidence"]
                    == reference_decisions["confidence"]
                ),
            }
            measured["comparison_to_reference"] = comparison

    near_pairs = []
    for key, case in results.items():
        measurements = case["batch_sizes"]
        reference_size = case.get("comparison_reference_batch_size")
        if reference_size is None:
            continue
        scores = measurements[str(reference_size)].get(
            "scores_by_candidate_index", []
        )
        candidates = candidates_by_case[key]
        for left in range(len(scores)):
            for right in range(left + 1, len(scores)):
                if candidates[left]["file_path"] == candidates[right]["file_path"]:
                    continue
                delta = abs(scores[left] - scores[right])
                if 0 < delta <= NEAR_TIE_SCORE_DELTA:
                    near_pairs.append(
                        {
                            "case": key,
                            "left_index": left,
                            "right_index": right,
                            "left_path": candidates[left]["file_path"],
                            "right_path": candidates[right]["file_path"],
                            "left_score": scores[left],
                            "right_score": scores[right],
                            "score_delta": delta,
                        }
                    )
    near_pairs.sort(key=lambda pair: pair["score_delta"])
    near_tie = None
    if near_pairs:
        near_tie = near_pairs[0]
        case = results[near_tie["case"]]
        reference_size = str(case["comparison_reference_batch_size"])
        reference_scores = case["batch_sizes"][reference_size][
            "scores_by_candidate_index"
        ]
        near_tie["batch_size_order_flips"] = {}
        for size, measurement in case["batch_sizes"].items():
            scores = measurement.get("scores_by_candidate_index", [])
            if len(scores) != case["candidate_count"]:
                continue
            left, right = near_tie["left_index"], near_tie["right_index"]
            ref_order = reference_scores[left] > reference_scores[right]
            candidate_order = scores[left] > scores[right]
            near_tie["batch_size_order_flips"][size] = ref_order != candidate_order

    return {
        "candidate_counts": list(counts),
        "workloads": list(workloads),
        "batch_sizes": sorted(batch_sizes),
        "warmup_iterations": warmups,
        "measured_iterations": iterations,
        "ordering": "batch size ascending, candidate count ascending, then short/medium/long/mixed",
        "cases": results,
        "closest_distinct_source_near_tie": near_tie,
        "near_tie_score_delta": NEAR_TIE_SCORE_DELTA,
        "near_tie_pairs_within_tolerance": len(near_pairs),
    }


def model_parameter_bytes(model) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())


def load_models() -> tuple[EmbeddingGenerator, HybridSearchEngine, dict]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before_free, total = torch.cuda.mem_get_info()
    embedder = EmbeddingGenerator()
    engine = HybridSearchEngine(logits_mode="last_token_logits")
    with torch.inference_mode():
        embedder.embed_batch(
            [
                "class Example:\n    def run(self):\n        return True"
            ] * embedder.batch_size
        )
    torch.cuda.synchronize()
    after_free, _ = torch.cuda.mem_get_info()
    baseline = {
        "gpu_total_bytes": int(total),
        "free_before_models_bytes": int(before_free),
        "free_after_both_models_and_embedding_warmup_bytes": int(after_free),
        "resident_allocated_bytes": int(torch.cuda.memory_allocated()),
        "resident_reserved_bytes": int(torch.cuda.memory_reserved()),
        "embedding_model_parameter_bytes": model_parameter_bytes(embedder.model),
        "reranker_model_parameter_bytes": model_parameter_bytes(engine.reranker),
        "embedding_batch_size": embedder.batch_size,
        "embedding_precision": str(next(embedder.model.parameters()).dtype),
        "reranker_precision": str(next(engine.reranker.parameters()).dtype),
    }
    return embedder, engine, baseline


def run_concurrent_probe(embedder, engine, pools, batch_size: int) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    engine.rerank_batch_size = batch_size
    candidates = candidates_for(pools["long"], 32, workload_name="long")
    query = "How are evaluation results measured and summarized?"
    embed_texts = [item["content"] for item in pools["short"][: embedder.batch_size]]
    for _ in range(2):
        embedder.embed_batch(embed_texts)
        engine.rerank(query, candidates)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    latencies = []
    errors = []
    for _ in range(10):
        started = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                embedding_future = executor.submit(embedder.embed_batch, embed_texts)
                rerank_future = executor.submit(engine.rerank, query, candidates)
                embedding_future.result()
                rerank_future.result()
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - started) * 1000)
        except Exception as exc:
            errors.append(type(exc).__name__)
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
                break
    return {
        "scope": "one embedding batch concurrent with one 32-candidate long rerank; not a multi-client service load test",
        "reranker_batch_size": batch_size,
        "warmups_per_path": 2,
        "measured_pairs": 10,
        "successful_pairs": len(latencies),
        "error_types": errors,
        "out_of_memory": "OutOfMemoryError" in errors,
        "pair_latency_ms": summarize(latencies),
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
    }


def environment_metadata(input_path: Path, engine, embedder) -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "gpu_total_bytes": int(torch.cuda.get_device_properties(0).total_memory),
        "embedding_model": embedder.model_name,
        "embedding_model_revision": input_path_payload_model_revision(input_path, "embedding_model_revision"),
        "embedding_model_config_revision": getattr(embedder.model.config, "_commit_hash", None),
        "reranker_model": engine.reranker_model_name,
        "reranker_model_revision": input_path_payload_model_revision(
            input_path,
            "reranker_model_revision",
        ),
        "reranker_model_config_revision": getattr(engine.reranker.config, "_commit_hash", None),
        "reranker_mode": engine.reranker_logits_mode,
        "reranker_batch_size_default": engine.rerank_batch_size,
        "sequence_limit": RERANK_MAX_LENGTH,
        "repository_head": git_output("rev-parse", "HEAD"),
        "worktree_status_sha256": hashlib.sha256(
            git_output("status", "--porcelain").encode()
        ).hexdigest(),
        "input_manifest_sha256": sha256_file(input_path),
        "source_hashes": {
            relative: sha256_file(REPOSITORY_ROOT / relative)
            for relative in (
                "server/src/config.py",
                "server/src/embeddings.py",
                "server/src/hybrid_search.py",
                "server/src/rag_system.py",
                "server/evals/run_reranker_phase2b.py",
                "server/evals/run_reranker_ab_benchmark.py",
                "server/tests/test_retrieval_quality.py",
                "server/tests/test_reranker_phase2b.py",
                "server/evals/fixtures/phase1_reranker_profile_inputs.json",
                "server/evals/fixtures/phase2a_parity_reference.json",
            )
        },
    }


def input_path_payload_model_revision(path: Path, key: str) -> str | None:
    try:
        input_payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if key == "embedding_model_revision":
        return input_payload.get(key)
    return input_payload.get(key)


def run_stage(args) -> dict:
    input_path = args.inputs.resolve()
    input_payload = json.loads(input_path.read_text())
    embedder, engine, resident_memory = load_models()
    pools = build_pools(engine, input_payload)
    result = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "stage": args.stage,
        "environment": environment_metadata(input_path, engine, embedder),
        "resident_memory_with_both_models": resident_memory,
        "production_hardware_note": {
            "target": "NVIDIA A10G, nominal 24 GiB VRAM",
            "measured_on": "NVIDIA A100-SXM4-80GB",
            "a10g_latency_or_capacity_claim": False,
            "headroom_policy": "Report measured co-resident A100 allocator peaks against nominal 24 GiB for planning only; validate selected settings on A10G with embedding and reranker models resident before deployment.",
        },
    }
    if args.stage == "discovery":
        result["numerical_validation"] = run_numerical_validation(
            engine,
            pools,
            input_payload,
        )
        torch.cuda.empty_cache()
        result["batch_sweep"] = run_grid(
            engine,
            pools,
            args.batch_sizes,
            args.candidate_counts,
            args.workloads,
            args.warmups,
            args.iterations,
        )
        if args.concurrent_probe:
            result["concurrent_probe"] = run_concurrent_probe(
                embedder,
                engine,
                pools,
                args.concurrent_batch_size,
            )
    else:
        if args.discovery_input is None:
            raise ValueError("--discovery-input is required in finalist stage")
        discovery = json.loads(args.discovery_input.read_text())
        result = {
            "schema_version": discovery["schema_version"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "complete",
            "environment": environment_metadata(input_path, engine, embedder),
            "resident_memory_with_both_models": resident_memory,
            "production_hardware_note": discovery["production_hardware_note"],
            "numerical_validation": discovery["numerical_validation"],
            "discovery": discovery["batch_sweep"],
            "finalists": run_grid(
                engine,
                pools,
                args.batch_sizes,
                args.candidate_counts,
                args.workloads,
                args.warmups,
                args.iterations,
            ),
            "concurrent_probe": run_concurrent_probe(
                embedder,
                engine,
                pools,
                args.concurrent_batch_size,
            ),
        }
    return result


def parse_ints(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers") from exc
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("All values must be positive")
    return values


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=Path("server/evals/fixtures/phase1_reranker_profile_inputs.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("discovery", "finalists"), default="discovery")
    parser.add_argument("--discovery-input", type=Path)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--batch-sizes", type=parse_ints, default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--candidate-counts", type=parse_ints, default=DEFAULT_COUNTS)
    parser.add_argument("--workloads", default=",".join(DEFAULT_WORKLOADS))
    parser.add_argument("--concurrent-probe", action="store_true")
    parser.add_argument("--concurrent-batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.warmups < 0 or args.iterations < 1:
        raise SystemExit("Warmups must be non-negative and iterations positive")
    args.workloads = tuple(item for item in args.workloads.split(",") if item)
    if not args.workloads or any(item not in DEFAULT_WORKLOADS for item in args.workloads):
        raise SystemExit("Unknown workload; use short,medium,long,mixed")
    result = run_stage(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved Phase 2B results: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
