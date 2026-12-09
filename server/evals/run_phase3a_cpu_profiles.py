"""Collect CPU-time cProfile summaries for Phase 2C's slowest queries."""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path


SERVER_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVER_ROOT.parent
DEFAULT_MANIFEST = SERVER_ROOT / "evals/fixtures/phase2c_corpus_manifest.json"
DEFAULT_OUTPUT = SERVER_ROOT / "evals/results/phase3a_cpu_profiles.json"

if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))


def main() -> int:
    import argparse
    import hashlib
    import torch

    from evals.run_phase2c_retrieval_validation import (
        _load_runtime_settings,
        _verify_connection,
    )
    from evals.run_phase3a_retrieval_profile import (
        SESSION_KEY as PROFILE_SESSION_KEY,
        _load_phase2_inputs,
        _phase2c_records,
        _profile_cpu,
        _source_hashes,
    )
    from src.rag_system import CodebaseRAGSystem

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required; CPU fallback is disabled")

    pins, _, repositories, manifest = _load_phase2_inputs(args.corpus_manifest)
    _, previous = _phase2c_records()
    cases = {
        case.get("id", case["question"]): (repo_id, case)
        for repo_id, repository in repositories.items()
        for case in repository["cases"]
    }
    slowest_ids = [
        query_id
        for query_id, record in sorted(
            previous.items(),
            key=lambda item: item[1]["latency_ms"],
            reverse=True,
        )
        if record["ranking"]
    ][:3]
    settings, production_collection = _load_runtime_settings()
    if (
        settings.qdrant_collection != manifest["qdrant_collection"]
        or settings.qdrant_collection == production_collection
    ):
        parser.error("Runtime collection does not match the isolated pinned collection")
    connectivity = _verify_connection(settings, allow_missing_collection=False)
    if connectivity.get("points_count") != manifest["connectivity"]["points_count"]:
        parser.error("Qdrant point count differs from the Phase 2C manifest")

    settings = replace(
        settings,
        reranker_logits_mode="last_token_logits",
        rerank_batch_size=4,
    )
    results = {
        "schema_version": 1,
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "profile": "cProfile with time.process_time timer; profiler runs separate from latency sampling",
        "evaluation_set_sha256": hashlib.sha256(
            (SERVER_ROOT / "evals/sample_eval_set.json").read_bytes()
        ).hexdigest(),
        "qdrant_collection": settings.qdrant_collection,
        "connectivity": connectivity,
        "repositories": {
            repo_id: {
                "commit": pins["repositories"][repo_id]["commit"],
                "cache_generation": manifest["repositories"][repo_id]["cache_generation"],
                "chunk_count": manifest["repositories"][repo_id]["chunk_count"],
            }
            for repo_id in manifest["repositories"]
        },
        "source_sha256": _source_hashes(),
        "cpu_profile_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "queries": [],
    }
    with tempfile.TemporaryDirectory(
        prefix="code-compass-phase3a-cprofile-"
    ) as workdir:
        system = CodebaseRAGSystem(
            repo_dir=workdir,
            settings=settings,
            read_only=True,
        )
        try:
            repository_ids = {}
            for number, (repo_id, pin) in enumerate(
                pins["repositories"].items(),
                start=1,
            ):
                repository_id = system.restore_repository_from_cache(
                    f'{pin["github_url"].removesuffix(".git")}/tree/{pin["commit"]}',
                    PROFILE_SESSION_KEY,
                    number,
                )
                if repository_id is None:
                    raise RuntimeError(f"Pinned cache missing for {repo_id}")
                state = system.repositories[repository_id]
                expected = manifest["repositories"][repo_id]
                if (
                    state.source_revision != pin["commit"]
                    or state.cache_generation != expected["cache_generation"]
                    or state.repository_key != expected["repository_key"]
                ):
                    raise RuntimeError(f"Loaded cache changed for {repo_id}")
                repository_ids[repo_id] = repository_id

            for query_id in slowest_ids:
                repo_id, case = cases[query_id]
                system.answer_question(
                    repo_id=repository_ids[repo_id],
                    session_key=PROFILE_SESSION_KEY,
                    question=case["question"],
                    top_k=8,
                    history=case.get("turns", []),
                    retrieval_only=True,
                    debug_retrieval=False,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            for query_id in slowest_ids:
                repo_id, case = cases[query_id]
                record = _profile_cpu(
                    system,
                    repository_ids[repo_id],
                    repo_id,
                    case,
                )
                record["phase2c_latency_ms"] = round(
                    previous[query_id]["latency_ms"],
                    3,
                )
                results["queries"].append(record)
            results["status"] = (
                "complete"
                if all(record["error"] is None for record in results["queries"])
                else "complete_with_profile_errors"
            )
        finally:
            system.reset_session_state()
            system.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": results["status"],
                "profiled_query_count": len(results["queries"]),
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0 if results["status"] == "complete" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        from evals.run_phase3a_retrieval_profile import _safe_error

        print(
            json.dumps(
                {"status": "failed", "error": _safe_error(exc)},
                indent=2,
            )
        )
        raise SystemExit(1) from None
