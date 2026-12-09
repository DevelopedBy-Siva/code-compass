"""Compare full-sequence and last-token-only Qwen3 reranker inference."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers


SERVER_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVER_ROOT.parent
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.profile_reranker import run_profiler, summarize
from src.hybrid_search import HybridSearchEngine, RERANK_MAX_LENGTH


RAW_LOGITS_ATOL = 0.02
RAW_LOGITS_RTOL = 0.001
SCORE_ATOL = 0.0001
SCORE_RTOL = 0.0
NEAR_TIE_SCORE_DELTA = 0.0001
DEFAULT_COUNTS = (4, 32, 64, 96)
DEFAULT_WORKLOADS = ("short", "medium", "long", "mixed")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_output(*arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def installed_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_pools(engine: HybridSearchEngine, input_payload: dict) -> dict[str, list[dict]]:
    short = input_payload["workloads"]["short"]
    long = input_payload["workloads"]["long"]
    tokenizer = engine.reranker_tokenizer
    medium = []
    for item in long:
        token_ids = tokenizer.encode(item["content"], add_special_tokens=False)[:512]
        medium.append(
            {
                **item,
                "content": tokenizer.decode(token_ids, skip_special_tokens=True),
            }
        )
    pools = {"short": short, "medium": medium, "long": long}
    mixed = []
    for index in range(max(len(short), len(medium), len(long)) * 3):
        workload_name = ("short", "medium", "long")[index % 3]
        pool = pools[workload_name]
        mixed.append(pool[(index // 3) % len(pool)])
    pools["mixed"] = mixed
    return pools


def candidates_for(
    pool: list[dict],
    count: int,
    *,
    workload_name: str,
) -> list[dict]:
    candidates = []
    for index in range(count):
        source = pool[index % len(pool)]
        candidates.append(
            {
                "benchmark_index": index,
                "workload": workload_name,
                "file_path": source["file_path"],
                "signature": "",
                "content": source["content"],
            }
        )
    return candidates


def _rerank_documents(engine: HybridSearchEngine, candidates: list[dict]) -> list[str]:
    return [
        f'{item["file_path"]}\n{item.get("signature") or ""}\n{item["content"]}'
        for item in candidates
    ]


def collect_mode_output(
    engine: HybridSearchEngine,
    query: str,
    candidates: list[dict],
    mode: str,
) -> dict[str, Any]:
    previous_mode = engine.reranker_logits_mode
    engine.reranker_logits_mode = mode
    raw_logits: list[list[float]] = []
    scores: list[float] = []
    shapes: list[list[int]] = []
    output_bytes: list[int] = []
    input_lengths: list[int] = []
    documents = _rerank_documents(engine, candidates)
    try:
        with torch.inference_mode():
            for start in range(0, len(documents), engine.rerank_batch_size):
                inputs = engine._prepare_rerank_inputs(
                    query,
                    documents[start : start + engine.rerank_batch_size],
                )
                input_lengths.extend(
                    int(length)
                    for length in inputs["attention_mask"].sum(dim=1).cpu().tolist()
                )
                output = engine._forward_reranker(inputs)
                shapes.append([int(size) for size in output.shape])
                output_bytes.append(int(output.numel() * output.element_size()))
                final_logits = output[:, -1, :]
                label_logits = torch.stack(
                    [
                        final_logits[:, engine._no_token_id],
                        final_logits[:, engine._yes_token_id],
                    ],
                    dim=1,
                )
                raw_logits.extend(label_logits.float().cpu().tolist())
                batch_scores = torch.softmax(label_logits.float(), dim=1)[:, 1]
                scores.extend(float(value) for value in batch_scores.cpu().tolist())
    finally:
        engine.reranker_logits_mode = previous_mode
    return {
        "raw_yes_no_logits": raw_logits,
        "scores": scores,
        "logits_shapes": shapes,
        "logits_bytes_by_batch": output_bytes,
        "input_token_lengths": input_lengths,
    }


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: (-values[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    return ranks


def spearman_rank_correlation(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    left_ranks = average_ranks(left)
    right_ranks = average_ranks(right)
    left_mean = sum(left_ranks) / len(left_ranks)
    right_mean = sum(right_ranks) / len(right_ranks)
    covariance = sum(
        (left_rank - left_mean) * (right_rank - right_mean)
        for left_rank, right_rank in zip(left_ranks, right_ranks)
    )
    left_variance = sum((rank - left_mean) ** 2 for rank in left_ranks)
    right_variance = sum((rank - right_mean) ** 2 for rank in right_ranks)
    denominator = math.sqrt(left_variance * right_variance)
    return 1.0 if denominator == 0 else covariance / denominator


def compare_outputs(
    candidates: list[dict],
    baseline: dict[str, Any],
    optimized: dict[str, Any],
) -> dict[str, Any]:
    base_logits = baseline["raw_yes_no_logits"]
    opt_logits = optimized["raw_yes_no_logits"]
    base_scores = baseline["scores"]
    opt_scores = optimized["scores"]
    if len(base_logits) != len(opt_logits) or len(base_scores) != len(opt_scores):
        raise RuntimeError("Baseline and optimized outputs have different lengths")

    raw_diffs = [
        abs(base_value - opt_value)
        for base_row, opt_row in zip(base_logits, opt_logits)
        for base_value, opt_value in zip(base_row, opt_row)
    ]
    score_diffs = [
        abs(base_value - opt_value)
        for base_value, opt_value in zip(base_scores, opt_scores)
    ]
    base_logit_values = [value for row in base_logits for value in row]
    raw_close = [
        difference <= RAW_LOGITS_ATOL + RAW_LOGITS_RTOL * abs(base_value)
        for difference, base_value in zip(raw_diffs, base_logit_values)
    ]
    score_close = [
        difference <= SCORE_ATOL + SCORE_RTOL * abs(base_value)
        for difference, base_value in zip(score_diffs, base_scores)
    ]

    base_order = sorted(
        range(len(base_scores)),
        key=lambda index: (-base_scores[index], index),
    )
    opt_order = sorted(
        range(len(opt_scores)),
        key=lambda index: (-opt_scores[index], index),
    )
    base_ranks = {index: rank for rank, index in enumerate(base_order)}
    opt_ranks = {index: rank for rank, index in enumerate(opt_order)}
    near_ties = 0
    near_tie_flips = 0
    for left in range(len(base_scores)):
        for right in range(left + 1, len(base_scores)):
            if abs(base_scores[left] - base_scores[right]) <= NEAR_TIE_SCORE_DELTA:
                near_ties += 1
                if (base_ranks[left] < base_ranks[right]) != (
                    opt_ranks[left] < opt_ranks[right]
                ):
                    near_tie_flips += 1

    top_k = {}
    for requested_k in (1, 5, 8):
        effective_k = min(requested_k, len(candidates))
        base_top = base_order[:effective_k]
        opt_top = opt_order[:effective_k]
        top_k[str(requested_k)] = {
            "effective_k": effective_k,
            "ordered_agreement": base_top == opt_top,
            "set_overlap": (
                len(set(base_top) & set(opt_top)) / effective_k if effective_k else 1.0
            ),
        }

    return {
        "candidate_count": len(candidates),
        "raw_yes_no_logits": {
            "baseline": base_logits,
            "last_token_logits": opt_logits,
            "max_abs_difference": max(raw_diffs, default=0.0),
            "mean_abs_difference": (
                sum(raw_diffs) / len(raw_diffs) if raw_diffs else 0.0
            ),
            "atol": RAW_LOGITS_ATOL,
            "rtol": RAW_LOGITS_RTOL,
            "within_tolerance_count": sum(raw_close),
            "value_count": len(raw_close),
            "all_within_tolerance": all(raw_close),
        },
        "relevance_scores": {
            "baseline": base_scores,
            "last_token_logits": opt_scores,
            "max_abs_difference": max(score_diffs, default=0.0),
            "mean_abs_difference": (
                sum(score_diffs) / len(score_diffs) if score_diffs else 0.0
            ),
            "atol": SCORE_ATOL,
            "rtol": SCORE_RTOL,
            "within_tolerance_count": sum(score_close),
            "value_count": len(score_close),
            "all_within_tolerance": all(score_close),
        },
        "ranking": {
            "exact_order_agreement": base_order == opt_order,
            "spearman_rank_correlation": spearman_rank_correlation(
                base_scores,
                opt_scores,
            ),
            "top_k": top_k,
            "near_tie_score_delta": NEAR_TIE_SCORE_DELTA,
            "near_tie_pair_count": near_ties,
            "near_tie_order_flips": near_tie_flips,
            "baseline_order": base_order,
            "last_token_logits_order": opt_order,
        },
        "logits_output_shapes": {
            "full_logits": baseline["logits_shapes"],
            "last_token_logits": optimized["logits_shapes"],
        },
        "logits_output_bytes_by_batch": {
            "full_logits": baseline["logits_bytes_by_batch"],
            "last_token_logits": optimized["logits_bytes_by_batch"],
        },
        "input_token_lengths": baseline["input_token_lengths"],
    }


def validate_model(engine: HybridSearchEngine, query: str, pools: dict) -> dict:
    model = engine.reranker
    forward_signature = inspect.signature(model.forward)
    if "logits_to_keep" not in forward_signature.parameters:
        raise RuntimeError("Loaded model forward does not accept logits_to_keep")
    forward_source = inspect.getsource(type(model).forward)
    expected_projection = "self.lm_head(hidden_states[:, slice_indices, :])"
    if expected_projection not in forward_source:
        raise RuntimeError(
            "Loaded model source does not apply logits_to_keep before lm_head"
        )

    prompt_candidates = candidates_for(pools["mixed"], 4, workload_name="mixed")
    document_texts = _rerank_documents(engine, prompt_candidates)
    inputs = engine._prepare_rerank_inputs(query, document_texts)
    suffix = torch.tensor(engine._suffix_token_ids, device=inputs["input_ids"].device)
    suffix_ok = bool(torch.all(inputs["input_ids"][:, -len(suffix) :] == suffix).item())
    mask_suffix_ok = bool(
        torch.all(inputs["attention_mask"][:, -len(suffix) :] == 1).item()
    )
    padding_side = engine.reranker_tokenizer.padding_side
    has_left_padding = bool((inputs["attention_mask"][:, 0] == 0).any().item())
    if padding_side != "left" or not suffix_ok or not mask_suffix_ok or not has_left_padding:
        raise RuntimeError("Reranker padding, mask, or suffix validation failed")

    previous_mode = engine.reranker_logits_mode
    try:
        with torch.inference_mode():
            engine.reranker_logits_mode = "full_logits"
            full_output = engine._forward_reranker(inputs)
            engine.reranker_logits_mode = "last_token_logits"
            optimized_output = engine._forward_reranker(inputs)
    finally:
        engine.reranker_logits_mode = previous_mode
    expected_shape = (
        inputs["input_ids"].shape[0],
        inputs["input_ids"].shape[1],
        model.config.vocab_size,
    )
    if tuple(full_output.shape) != expected_shape:
        raise RuntimeError("Full-logit output shape does not match the input sequence")
    if tuple(optimized_output.shape) != (
        expected_shape[0],
        1,
        expected_shape[2],
    ):
        raise RuntimeError("logits_to_keep=1 did not return one sequence position")
    yes_token = engine._yes_token_id
    no_token = engine._no_token_id
    decoded_labels = {
        "yes": engine.reranker_tokenizer.decode([yes_token]),
        "no": engine.reranker_tokenizer.decode([no_token]),
    }
    if decoded_labels != {"yes": "yes", "no": "no"}:
        raise RuntimeError("Reranker yes/no token IDs do not decode as expected")
    torch.cuda.synchronize() if engine.device == "cuda" else None
    return {
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "model_dtype": str(next(model.parameters()).dtype),
        "device": engine.device,
        "logits_to_keep_supported": True,
        "projection_sliced_before_lm_head": True,
        "forward_signature_has_logits_to_keep": True,
        "implementation_source_sha256": hashlib.sha256(
            forward_source.encode()
        ).hexdigest(),
        "padding_side": padding_side,
        "pad_token_id": int(engine.reranker_tokenizer.pad_token_id),
        "left_padding_present": has_left_padding,
        "suffix_token_count": len(engine._suffix_token_ids),
        "suffix_preserved_in_all_rows": suffix_ok,
        "attention_mask_includes_suffix": mask_suffix_ok,
        "yes_token_id": yes_token,
        "no_token_id": no_token,
        "decoded_label_tokens": decoded_labels,
        "full_logits_shape": [int(size) for size in full_output.shape],
        "last_token_logits_shape": [int(size) for size in optimized_output.shape],
        "full_logits_bytes": int(full_output.numel() * full_output.element_size()),
        "last_token_logits_bytes": int(
            optimized_output.numel() * optimized_output.element_size()
        ),
    }


def parity_cases(engine: HybridSearchEngine, pools: dict) -> dict[str, list[dict]]:
    cases = {}
    for workload_name in DEFAULT_WORKLOADS:
        for count in DEFAULT_COUNTS:
            label = f"{workload_name}_{count}"
            cases[label] = candidates_for(
                pools[workload_name],
                count,
                workload_name=workload_name,
            )

    long_source = pools["long"][0]
    truncated = {
        "benchmark_index": 0,
        "workload": "truncated",
        "file_path": long_source["file_path"],
        "signature": "",
        "content": long_source["content"] * 12,
    }
    cases["truncated_single"] = [truncated]
    cases["unevenly_padded_5"] = candidates_for(
        [
            pools["short"][0],
            pools["long"][0],
            pools["medium"][1],
            pools["short"][2],
            pools["long"][3],
        ],
        5,
        workload_name="unevenly_padded",
    )
    return cases


def run_parity(engine: HybridSearchEngine, query: str, pools: dict) -> dict:
    results = {}
    for label, candidates in parity_cases(engine, pools).items():
        baseline = collect_mode_output(engine, query, candidates, "full_logits")
        optimized = collect_mode_output(engine, query, candidates, "last_token_logits")
        results[label] = compare_outputs(candidates, baseline, optimized)
        if label == "truncated_single":
            if max(baseline["input_token_lengths"]) != RERANK_MAX_LENGTH:
                raise RuntimeError("Truncated input did not reach the sequence limit")
            results[label]["truncation_limit_verified"] = True
        if label == "unevenly_padded_5":
            results[label]["uneven_final_batch_verified"] = len(candidates) % (
                engine.rerank_batch_size
            ) != 0
    return results


def measure_case(
    engine: HybridSearchEngine,
    query: str,
    candidates: list[dict],
    warmups: int,
    iterations: int,
) -> dict[str, Any]:
    errors = []
    try:
        torch.cuda.empty_cache() if engine.device == "cuda" else None
        for _ in range(warmups):
            engine.rerank(query, candidates)
            if engine.device == "cuda":
                torch.cuda.synchronize()
    except Exception as exc:
        return {
            "warmup_iterations": warmups,
            "measured_iterations": iterations,
            "attempted_iterations": 0,
            "success_count": 0,
            "error_count": 1,
            "error_rate": 1.0,
            "errors": [{"type": type(exc).__name__}],
            "latency_ms": {},
            "cuda_peak_allocated_bytes": (
                int(torch.cuda.max_memory_allocated())
                if engine.device == "cuda"
                else None
            ),
            "cuda_peak_reserved_bytes": (
                int(torch.cuda.max_memory_reserved())
                if engine.device == "cuda"
                else None
            ),
        }

    if engine.device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    latencies = []
    elapsed_start = time.perf_counter()
    attempted_iterations = 0
    for _ in range(iterations):
        if engine.device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        attempted_iterations += 1
        try:
            engine.rerank(query, candidates)
            if engine.device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - started) * 1000)
        except Exception as exc:
            errors.append({"type": type(exc).__name__})
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                if engine.device == "cuda":
                    torch.cuda.empty_cache()
                break
    elapsed = time.perf_counter() - elapsed_start
    peak_allocated = (
        int(torch.cuda.max_memory_allocated()) if engine.device == "cuda" else None
    )
    peak_reserved = (
        int(torch.cuda.max_memory_reserved()) if engine.device == "cuda" else None
    )
    return {
        "warmup_iterations": warmups,
        "measured_iterations": iterations,
        "attempted_iterations": attempted_iterations,
        "success_count": len(latencies),
        "error_count": len(errors),
        "error_rate": len(errors) / attempted_iterations,
        "errors": errors,
        "latency_ms": summarize(latencies) if latencies else {},
        "throughput_candidates_per_second": (
            round(len(latencies) * len(candidates) / elapsed, 3)
            if elapsed > 0
            else None
        ),
        "elapsed_seconds": round(elapsed, 3),
        "cuda_peak_allocated_bytes": peak_allocated,
        "cuda_peak_reserved_bytes": peak_reserved,
    }


def run_worker(args) -> dict[str, Any]:
    input_path = args.inputs.resolve()
    input_payload = json.loads(input_path.read_text())
    engine = HybridSearchEngine(logits_mode=args.worker_mode)
    pools = build_pools(engine, input_payload)
    query = input_payload["query"]
    counts = tuple(int(value) for value in args.candidate_counts.split(","))
    workload_names = tuple(value for value in args.workloads.split(",") if value)
    if not counts or any(count <= 0 for count in counts):
        raise ValueError("Candidate counts must be positive integers")
    if not workload_names or any(name not in pools for name in workload_names):
        raise ValueError("Unknown workload category")

    result: dict[str, Any] = {
        "mode": args.worker_mode,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "dependencies": {
                name: installed_version(name)
                for name in (
                    "accelerate",
                    "safetensors",
                    "tokenizers",
                )
            },
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "model_class": f"{type(engine.reranker).__module__}.{type(engine.reranker).__name__}",
            "reranker_model": engine.reranker_model_name,
            "reranker_model_revision": input_payload["reranker_model_revision"],
            "precision": str(next(engine.reranker.parameters()).dtype),
            "batch_size": engine.rerank_batch_size,
            "sequence_limit": RERANK_MAX_LENGTH,
            "repository_revision": input_payload["repository_revision"],
            "input_manifest_sha256": input_payload["input_manifest_sha256"],
            "source_hashes": {
                path: sha256_file(REPOSITORY_ROOT / path)
                for path in (
                    "server/src/config.py",
                    "server/src/hybrid_search.py",
                    "server/src/rag_system.py",
                    "server/evals/run_reranker_ab_benchmark.py",
                    "server/tests/test_retrieval_quality.py",
                    "server/tests/test_reranker_ab_benchmark.py",
                    "server/evals/fixtures/phase1_reranker_profile_inputs.json",
                )
            },
            "repository_head": git_output("rev-parse", "HEAD"),
            "worktree_status_sha256": hashlib.sha256(
                git_output("status", "--porcelain").encode()
            ).hexdigest(),
        },
        "methodology": {
            "query": query,
            "warmup_iterations": args.warmups,
            "measured_iterations": args.iterations,
            "input_reuse": "Phase 1 excerpts; medium derived by 512-token excerpt truncation; requested counts above 32 cycle the preserved pool",
            "timing": "per-request CPU wall time with CUDA synchronization at request boundaries",
            "memory": "CUDA peak statistics reset per workload after warmup and empty_cache",
        },
        "model_validation": validate_model(engine, query, pools),
        "parity": (
            run_parity(engine, query, pools)
            if args.worker_mode == "full_logits" and not args.skip_parity
            else None
        ),
        "measurements": {},
        "operator_profiles": {},
    }

    for workload_name in workload_names:
        result["measurements"][workload_name] = {}
        for count in counts:
            candidates = candidates_for(
                pools[workload_name],
                count,
                workload_name=workload_name,
            )
            result["measurements"][workload_name][str(count)] = measure_case(
                engine,
                query,
                candidates,
                args.warmups,
                args.iterations,
            )

    for workload_name, count in (("short", 4), ("long", 32)):
        if workload_name not in workload_names or count not in counts:
            continue
        candidates = candidates_for(
            pools[workload_name],
            count,
            workload_name=workload_name,
        )
        profile = run_profiler(
            engine,
            query,
            candidates,
            warmups=args.profiler_warmups,
            iterations=args.profiler_iterations,
        )
        ordinary = result["measurements"][workload_name][str(count)]
        profile["ordinary_latency_mean_ms"] = ordinary["latency_ms"].get("mean")
        profile["profiler_overhead_percent"] = (
            round(
                (
                    profile["profiled_latency_ms"]["mean"]
                    / ordinary["latency_ms"]["mean"]
                    - 1
                )
                * 100,
                3,
            )
            if ordinary["latency_ms"]
            else None
        )
        result["operator_profiles"][f"{workload_name}_{count}"] = profile

    return result


def compare_benchmarks(
    baseline: dict[str, Any],
    optimized: dict[str, Any],
) -> dict[str, Any]:
    comparisons = {}
    for workload_name, workload_results in baseline["measurements"].items():
        comparisons[workload_name] = {}
        for count, base in workload_results.items():
            opt = optimized["measurements"][workload_name][count]
            base_latency = base.get("latency_ms", {})
            opt_latency = opt.get("latency_ms", {})
            base_p50 = base_latency.get("p50")
            opt_p50 = opt_latency.get("p50")
            base_throughput = base.get("throughput_candidates_per_second")
            opt_throughput = opt.get("throughput_candidates_per_second")
            comparisons[workload_name][count] = {
                "p50_speedup": (
                    base_p50 / opt_p50
                    if base_p50 is not None and opt_p50
                    else None
                ),
                "p50_latency_reduction_percent": (
                    100 * (base_p50 - opt_p50) / base_p50
                    if base_p50 is not None and opt_p50 is not None and base_p50
                    else None
                ),
                "p95_latency_reduction_ms": (
                    base_latency["p95"] - opt_latency["p95"]
                    if "p95" in base_latency and "p95" in opt_latency
                    else None
                ),
                "p99_latency_reduction_ms": (
                    base_latency["p99"] - opt_latency["p99"]
                    if "p99" in base_latency and "p99" in opt_latency
                    else None
                ),
                "candidate_throughput_speedup": (
                    opt_throughput / base_throughput
                    if base_throughput and opt_throughput
                    else None
                ),
                "allocated_memory_reduction_bytes": (
                    base["cuda_peak_allocated_bytes"]
                    - opt["cuda_peak_allocated_bytes"]
                    if base["cuda_peak_allocated_bytes"] is not None
                    and opt["cuda_peak_allocated_bytes"] is not None
                    else None
                ),
                "reserved_memory_reduction_bytes": (
                    base["cuda_peak_reserved_bytes"]
                    - opt["cuda_peak_reserved_bytes"]
                    if base["cuda_peak_reserved_bytes"] is not None
                    and opt["cuda_peak_reserved_bytes"] is not None
                    else None
                ),
                "baseline_error_rate": base.get("error_rate"),
                "optimized_error_rate": opt.get("error_rate"),
            }
    return comparisons


def run_orchestrator(args) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="code-compass-reranker-ab-") as directory:
        temp_dir = Path(directory)
        workers = {}
        for mode in ("full_logits", "last_token_logits"):
            output_path = temp_dir / f"{mode}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker-mode",
                mode,
                "--worker-output",
                str(output_path),
                "--inputs",
                str(args.inputs.resolve()),
                "--warmups",
                str(args.warmups),
                "--iterations",
                str(args.iterations),
                "--profiler-warmups",
                str(args.profiler_warmups),
                "--profiler-iterations",
                str(args.profiler_iterations),
                "--candidate-counts",
                args.candidate_counts,
                "--workloads",
                args.workloads,
            ]
            if args.skip_parity:
                command.append("--skip-parity")
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )
            if not output_path.exists():
                raise RuntimeError(
                    f"{mode} benchmark worker failed (exit {completed.returncode})"
                )
            workers[mode] = json.loads(output_path.read_text())
            if completed.returncode != 0 or workers[mode].get("worker_error"):
                raise RuntimeError(
                    f"{mode} benchmark worker failed: "
                    f"{workers[mode].get('worker_error', 'unknown error')}"
                )

    baseline = workers["full_logits"]
    optimized = workers["last_token_logits"]
    parity = baseline["parity"]
    has_measurement_errors = any(
        measurement.get("error_count", 0)
        for mode_results in (baseline["measurements"], optimized["measurements"])
        for workload_results in mode_results.values()
        for measurement in workload_results.values()
    )
    result = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "partial" if has_measurement_errors else "complete",
        "scope": "isolated reranker A/B only; no application-level latency claim",
        "tolerances": {
            "raw_logits_atol": RAW_LOGITS_ATOL,
            "raw_logits_rtol": RAW_LOGITS_RTOL,
            "scores_atol": SCORE_ATOL,
            "scores_rtol": SCORE_RTOL,
            "near_tie_score_delta": NEAR_TIE_SCORE_DELTA,
        },
        "environment": baseline["environment"],
        "methodology": baseline["methodology"],
        "model_validation": baseline["model_validation"],
        "measurements": {
            "full_logits": baseline["measurements"],
            "last_token_logits": optimized["measurements"],
        },
        "comparison": compare_benchmarks(baseline, optimized),
        "numerical_parity": parity,
        "operator_profiles": {
            "full_logits": baseline["operator_profiles"],
            "last_token_logits": optimized["operator_profiles"],
        },
    }
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=Path("server/evals/fixtures/phase1_reranker_profile_inputs.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("server/evals/results/phase2a_reranker_benchmark.json"),
    )
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--profiler-warmups", type=int, default=2)
    parser.add_argument("--profiler-iterations", type=int, default=3)
    parser.add_argument(
        "--candidate-counts",
        default=",".join(str(count) for count in DEFAULT_COUNTS),
    )
    parser.add_argument("--workloads", default=",".join(DEFAULT_WORKLOADS))
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--worker-mode", choices=("full_logits", "last_token_logits"))
    parser.add_argument("--worker-output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.warmups < 0 or args.iterations < 1:
        raise SystemExit("Warmups must be non-negative and iterations must be positive")
    if args.profiler_warmups < 0 or args.profiler_iterations < 1:
        raise SystemExit("Profiler iterations must be positive")

    if args.worker_mode:
        if args.worker_output is None:
            raise SystemExit("--worker-output is required for worker mode")
        try:
            result = run_worker(args)
            args.worker_output.parent.mkdir(parents=True, exist_ok=True)
            args.worker_output.write_text(json.dumps(result, indent=2) + "\n")
            return 0
        except Exception as exc:
            failure = {"status": "failed", "worker_error": type(exc).__name__}
            args.worker_output.parent.mkdir(parents=True, exist_ok=True)
            args.worker_output.write_text(json.dumps(failure, indent=2) + "\n")
            return 1

    result = run_orchestrator(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved benchmark JSON: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
