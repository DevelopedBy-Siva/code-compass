"""Profile existing cold hydration and benchmark safe S3 artifact serialization formats."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import resource
import sys
import tempfile
import time
import tracemalloc
import zipfile
import zlib
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4

import numpy as np
from qdrant_client import QdrantClient, models

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from src.code_parser import CodeParser
from src.hybrid_search import FastBM25Index, HybridSearchEngine, tokenize
from src.rag_system import CodebaseRAGSystem, _FilePathEntry, _RepoPathIndex
from src.vector_store import QdrantVectorStore


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_val = usage if sys.platform == "darwin" else usage * 1024
    return round(bytes_val / (1024 * 1024), 2)


def _generate_synthetic_chunks(
    *,
    repo_name: str,
    file_count: int,
    chunk_count: int,
    repository_key: str,
    generation: str,
    commit_sha: str,
) -> List[dict]:
    """Generate deterministic code/doc chunks matching real repo scale and token diversity."""
    chunks: List[dict] = []
    langs = ["python", "typescript", "markdown", "json"]
    dirs = [
        "src/core",
        "src/api/routes",
        "src/auth",
        "src/db/models",
        "docs/en/docs",
        "tests/unit",
        "packages/lib",
    ]
    for idx in range(chunk_count):
        file_idx = idx % max(1, file_count)
        dir_path = dirs[file_idx % len(dirs)]
        lang = langs[file_idx % len(langs)]
        ext = {"python": "py", "typescript": "ts", "markdown": "md", "json": "json"}[lang]
        file_path = f"{dir_path}/module_{file_idx:04d}.{ext}"
        sym = f"handle_operation_{idx % 400}_{file_idx % 50}"
        sig = f"def {sym}(request, ctx_{idx % 17}):" if lang == "python" else f"export function {sym}(req)"
        # ~450-750 bytes content similar to Tree-sitter AST chunks
        body_lines = [
            f"    # {repo_name} implementation block {idx} in {file_path}",
            f"    token_val = validate_session_token_{idx % 31}(request.headers)",
            f"    if not token_val:",
            f"        raise ValueError('invalid session state {idx % 19}')",
            f"    result = execute_pipeline_step_{idx % 73}(ctx_{idx % 17}, token_val)",
            f"    return {{'status': 'ok', 'step': {idx}, 'module': 'mod_{file_idx}'}}",
        ]
        content = f"{sig}\n" + "\n".join(body_lines)
        searchable_text = f"{file_path}\n{sym}\n{sig}\n{content}"
        c_hash = hashlib.sha256(searchable_text.encode("utf-8")).hexdigest()
        f_hash = hashlib.sha256(file_path.encode("utf-8")).hexdigest()
        chunks.append(
            {
                "id": str(uuid4()),
                "repository_key": repository_key,
                "cache_generation": generation,
                "cache_ready": True,
                "indexed_at": "2026-12-10T10:00:00",
                "source_url": f"https://github.com/example/{repo_name}",
                "owner": "example",
                "repository_name": repo_name,
                "branch": "main",
                "source_revision": commit_sha,
                "index_config_signature": "cfg-v2",
                "repo_file_count": file_count,
                "file_hash": f_hash,
                "chunk_hash": c_hash,
                "file_path": file_path,
                "language": lang,
                "symbol_name": sym,
                "symbol_type": "function_definition",
                "line_start": (idx % 20) * 10 + 1,
                "line_end": (idx % 20) * 10 + 9,
                "signature": sig,
                "content": content,
                "searchable_text": searchable_text,
                "metadata_json": {},
            }
        )
    return chunks


def _extract_real_markupsafe_chunks() -> List[dict]:
    """Build chunks from the locally installed MarkupSafe package if present, else synthetic."""
    import markupsafe

    pkg_dir = Path(markupsafe.__file__).resolve().parent
    parser = CodeParser()
    chunks: List[dict] = []
    for path in sorted(pkg_dir.rglob("*.py")):
        file_chunks = parser.chunk_file(str(path), str(pkg_dir.parent))
        for ch in file_chunks:
            ch = dict(ch)
            ch["id"] = str(uuid4())
            ch["repository_key"] = "github:bench/repo@main"
            ch["cache_generation"] = "gen-bench-1"
            ch["cache_ready"] = True
            ch["file_hash"] = hashlib.sha256(path.read_bytes()).hexdigest()
            ch["chunk_hash"] = hashlib.sha256(ch["searchable_text"].encode("utf-8")).hexdigest()
            ch["metadata_json"] = {}
            chunks.append(ch)
    if len(chunks) < 50:
        chunks.extend(
            _generate_synthetic_chunks(
                repo_name="markupsafe",
                file_count=15,
                chunk_count=180 - len(chunks),
                repository_key="github:bench/repo@main",
                generation="gen-bench-1",
                commit_sha="a" * 40,
            )
        )
    return chunks


def profile_existing_hydration(chunks: List[dict], *, profile_qdrant: bool = True) -> dict:
    """Measure each stage of the current Qdrant -> in-memory hydration pipeline."""
    repo_key = "github:bench/repo@main"
    generation = "gen-bench-1"
    qdrant_ms = 0.0
    decode_ms = 0.0

    if profile_qdrant:
        client = QdrantClient(":memory:")
        dim = 8
        store = QdrantVectorStore(embedding_dim=dim, client=client, collection_name="bench_coll")
        vecs = np.ones((len(chunks), dim), dtype="float32")
        # Normalize
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        # Upload in larger batches for setup speed
        batch_sz = 256
        store.upsert_batch_size = batch_sz
        for i in range(0, len(chunks), batch_sz):
            store.add_embeddings(vecs[i : i + batch_sz], chunks[i : i + batch_sz])
        store.activate_repository_generation(repo_key, generation, expected_count=len(chunks))

        t0 = time.perf_counter()
        raw_records = []
        offset = None
        repo_filter = store._repository_filter(repo_key, generation=generation, ready_only=True)
        while True:
            recs, offset = client.scroll(
                collection_name="bench_coll",
                scroll_filter=repo_filter,
                limit=512,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            raw_records.extend(recs)
            if offset is None:
                break
        qdrant_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        loaded_chunks = []
        for rec in raw_records:
            payload = dict(rec.payload or {})
            payload["id"] = payload.get("id") or str(rec.id)
            payload["content"] = str(payload.get("content") or "")
            payload.setdefault("searchable_text", store._build_searchable_text(payload))
            loaded_chunks.append(payload)
        decode_ms = (time.perf_counter() - t1) * 1000
    else:
        loaded_chunks = chunks

    tracemalloc.start()
    t2 = time.perf_counter()
    serialized = [CodebaseRAGSystem._serialize_chunk(ch) for ch in loaded_chunks]
    chunk_map_ms = (time.perf_counter() - t2) * 1000

    t3 = time.perf_counter()
    corpus_tokens = [tokenize(ch["searchable_text"]) for ch in serialized]
    tokenization_ms = (time.perf_counter() - t3) * 1000

    t4 = time.perf_counter()
    bm25 = FastBM25Index(corpus_tokens)
    bm25_ms = (time.perf_counter() - t4) * 1000

    t5 = time.perf_counter()
    path_index = CodebaseRAGSystem._build_path_index(serialized)
    path_index_ms = (time.perf_counter() - t5) * 1000

    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "chunk_count": len(serialized),
        "vocab_size": len(bm25.idf),
        "total_postings": sum(len(docs) for docs, _ in bm25.postings.values()),
        "file_groups": len(path_index.files),
        "qdrant_local_mem_scroll_ms": round(qdrant_ms, 2),
        "payload_decode_ms": round(decode_ms, 2),
        "chunk_map_ms": round(chunk_map_ms, 2),
        "tokenization_ms": round(tokenization_ms, 2),
        "bm25_construction_ms": round(bm25_ms, 2),
        "path_index_construction_ms": round(path_index_ms, 2),
        "cpu_hydration_total_ms": round(chunk_map_ms + tokenization_ms + bm25_ms + path_index_ms, 2),
        "traced_current_mb": round(current_bytes / (1024 * 1024), 2),
        "traced_peak_mb": round(peak_bytes / (1024 * 1024), 2),
        "_objects": (serialized, bm25, path_index),
    }


def _pack_bm25_csr(bm25: FastBM25Index):
    vocab = list(bm25.idf.keys())
    idf_arr = np.array([bm25.idf[w] for w in vocab], dtype=np.float64)
    indptr = np.empty(len(vocab) + 1, dtype=np.int64)
    indptr[0] = 0
    doc_parts = []
    tf_parts = []
    offset = 0
    for i, w in enumerate(vocab):
        docs, tfs = bm25.postings[w]
        doc_parts.append(docs)
        tf_parts.append(tfs.astype(np.uint32, copy=False))
        offset += len(docs)
        indptr[i + 1] = offset
    doc_ids = np.concatenate(doc_parts) if doc_parts else np.zeros(0, dtype=np.int32)
    tfs_arr = np.concatenate(tf_parts) if tf_parts else np.zeros(0, dtype=np.uint32)
    return vocab, idf_arr, bm25.doc_norm, indptr, doc_ids, tfs_arr


def _path_index_to_dict(path_index: _RepoPathIndex) -> dict:
    return {
        "files": [
            [
                e.file_path_lower,
                e.basename,
                e.stem,
                e.translated_family,
                e.is_test_path,
                e.is_intent_test_path,
                e.is_doc,
                e.doc_priority,
                e.is_api_entry,
                e.is_api_path,
                e.is_setup_file,
                e.is_agent_file,
                e.has_test_substr,
                e.chunk_indices,
            ]
            for e in path_index.files
        ],
        "chunk_file_path_lower": path_index.chunk_file_path_lower,
        "chunk_translated_family": path_index.chunk_translated_family,
        "symbol_lower": path_index.symbol_lower,
        "signature_lower": path_index.signature_lower,
        "text_lower": path_index.text_lower,
        "source_text_lower": path_index.source_text_lower,
        "is_fallback": path_index.is_fallback,
        "has_error_tokens": path_index.has_error_tokens,
        "has_setup_tokens": path_index.has_setup_tokens,
    }


def _dict_to_path_index(d: dict) -> _RepoPathIndex:
    files = [_FilePathEntry(*row) for row in d["files"]]
    return _RepoPathIndex(
        files=files,
        chunk_file_path_lower=d["chunk_file_path_lower"],
        chunk_translated_family=d["chunk_translated_family"],
        symbol_lower=d["symbol_lower"],
        signature_lower=d["signature_lower"],
        text_lower=d["text_lower"],
        source_text_lower=d["source_text_lower"],
        is_fallback=d["is_fallback"],
        has_error_tokens=d["has_error_tokens"],
        has_setup_tokens=d["has_setup_tokens"],
    )


def benchmark_formats(serialized: List[dict], bm25: FastBM25Index, path_index: _RepoPathIndex) -> dict:
    results = {}

    # 1. json_gzip (monolithic JSON + gzip level 6)
    t0 = time.perf_counter()
    raw_json = json.dumps(
        {
            "chunks": serialized,
            "path_index": _path_index_to_dict(path_index),
            "bm25": {
                "k1": bm25.k1,
                "b": bm25.b,
                "epsilon": bm25.epsilon,
                "corpus_size": bm25.corpus_size,
                "avgdl": bm25.avgdl,
                "doc_norm": bm25.doc_norm.tolist(),
                "idf": bm25.idf,
                "postings": {k: [d.tolist(), t.tolist()] for k, (d, t) in bm25.postings.items()},
            },
        },
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    comp_gz = gzip.compress(raw_json, compresslevel=6)
    ser_ms = (time.perf_counter() - t0) * 1000

    tracemalloc.start()
    t1 = time.perf_counter()
    decomp = gzip.decompress(comp_gz)
    obj = json.loads(decomp.decode("utf-8"))
    _ = _dict_to_path_index(obj["path_index"])
    bm25_d = obj["bm25"]
    _ = {k: (np.asarray(v[0], dtype=np.int32), np.asarray(v[1], dtype=np.float64)) for k, v in bm25_d["postings"].items()}
    deser_ms = (time.perf_counter() - t1) * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results["json_gzip_6"] = {
        "uncompressed_mb": round(len(raw_json) / (1024 * 1024), 3),
        "compressed_mb": round(len(comp_gz) / (1024 * 1024), 3),
        "compression_ratio": round(len(raw_json) / len(comp_gz), 2),
        "serialize_compress_ms": round(ser_ms, 2),
        "decompress_deserialize_ms": round(deser_ms, 2),
        "peak_load_mem_mb": round(peak / (1024 * 1024), 2),
    }
    del raw_json, comp_gz, decomp, obj

    # 2. Bundle ZIP (no pickle!): npz-style raw .npy arrays + zlib-compressed columnar chunks + path_index
    for level_label, zlib_level, zip_compress in [
        ("bundle_npz_zlib3", 3, zipfile.ZIP_DEFLATED),
        ("bundle_npz_zlib1", 1, zipfile.ZIP_DEFLATED),
        ("bundle_npz_stored_zlib3", 3, zipfile.ZIP_STORED),
    ]:
        t0 = time.perf_counter()
        vocab, idf_arr, doc_norm, indptr, doc_ids, tfs_arr = _pack_bm25_csr(bm25)

        # Columnar chunks (preserves exact schema)
        cols = {
            "id": [c["id"] for c in serialized],
            "file_path": [c["file_path"] for c in serialized],
            "language": [c["language"] for c in serialized],
            "symbol_name": [c["symbol_name"] for c in serialized],
            "symbol_type": [c["symbol_type"] for c in serialized],
            "line_start": [c["line_start"] for c in serialized],
            "line_end": [c["line_end"] for c in serialized],
            "signature": [c["signature"] for c in serialized],
            "content": [c["content"] for c in serialized],
            "searchable_text": [c["searchable_text"] for c in serialized],
            "file_hash": [c["file_hash"] for c in serialized],
            "chunk_hash": [c["chunk_hash"] for c in serialized],
            "metadata_json": [c["metadata_json"] for c in serialized],
        }
        chunks_raw = json.dumps(cols, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        path_raw = json.dumps(_path_index_to_dict(path_index), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        vocab_raw = json.dumps(vocab, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        bm25_meta_raw = json.dumps(
            {"k1": bm25.k1, "b": bm25.b, "epsilon": bm25.epsilon, "corpus_size": bm25.corpus_size, "avgdl": bm25.avgdl},
            separators=(",", ":"),
        ).encode("utf-8")

        buf = io.BytesIO()
        raw_total = len(chunks_raw) + len(path_raw) + len(vocab_raw) + len(bm25_meta_raw)
        with zipfile.ZipFile(buf, "w", compression=zip_compress, compresslevel=zlib_level if zip_compress == zipfile.ZIP_DEFLATED else None) as zf:
            for name, arr in [
                ("doc_norm.npy", doc_norm),
                ("idf.npy", idf_arr),
                ("indptr.npy", indptr),
                ("doc_ids.npy", doc_ids),
                ("tfs.npy", tfs_arr),
            ]:
                arr_buf = io.BytesIO()
                np.save(arr_buf, arr, allow_pickle=False)
                arr_bytes = arr_buf.getvalue()
                raw_total += len(arr_bytes)
                zf.writestr(name, arr_bytes)
            if zip_compress == zipfile.ZIP_STORED:
                zf.writestr("chunks.json.z", zlib.compress(chunks_raw, level=zlib_level))
                zf.writestr("path_index.json.z", zlib.compress(path_raw, level=zlib_level))
                zf.writestr("vocab.json.z", zlib.compress(vocab_raw, level=zlib_level))
            else:
                zf.writestr("chunks.json", chunks_raw)
                zf.writestr("path_index.json", path_raw)
                zf.writestr("vocab.json", vocab_raw)
            zf.writestr("bm25_meta.json", bm25_meta_raw)

        bundle_bytes = buf.getvalue()
        ser_ms = (time.perf_counter() - t0) * 1000

        # Deserialize
        tracemalloc.start()
        t1 = time.perf_counter()
        with zipfile.ZipFile(io.BytesIO(bundle_bytes), "r") as zf:
            def _load_npy(name: str) -> np.ndarray:
                with zf.open(name) as fh:
                    return np.load(io.BytesIO(fh.read()), allow_pickle=False)

            d_doc_norm = _load_npy("doc_norm.npy")
            d_idf = _load_npy("idf.npy")
            d_indptr = _load_npy("indptr.npy")
            d_doc_ids = _load_npy("doc_ids.npy")
            d_tfs = _load_npy("tfs.npy")
            _ = json.loads(zf.read("bm25_meta.json").decode("utf-8"))
            if zip_compress == zipfile.ZIP_STORED:
                d_vocab = json.loads(zlib.decompress(zf.read("vocab.json.z")).decode("utf-8"))
                d_path = _dict_to_path_index(json.loads(zlib.decompress(zf.read("path_index.json.z")).decode("utf-8")))
                d_cols = json.loads(zlib.decompress(zf.read("chunks.json.z")).decode("utf-8"))
            else:
                d_vocab = json.loads(zf.read("vocab.json").decode("utf-8"))
                d_path = _dict_to_path_index(json.loads(zf.read("path_index.json").decode("utf-8")))
                d_cols = json.loads(zf.read("chunks.json").decode("utf-8"))

            n_chunks = len(d_cols["id"])
            reconstructed_chunks = [
                {
                    "id": d_cols["id"][i],
                    "file_path": d_cols["file_path"][i],
                    "language": d_cols["language"][i],
                    "symbol_name": d_cols["symbol_name"][i],
                    "symbol_type": d_cols["symbol_type"][i],
                    "line_start": d_cols["line_start"][i],
                    "line_end": d_cols["line_end"][i],
                    "signature": d_cols["signature"][i],
                    "content": d_cols["content"][i],
                    "searchable_text": d_cols["searchable_text"][i],
                    "file_hash": d_cols["file_hash"][i],
                    "chunk_hash": d_cols["chunk_hash"][i],
                    "metadata_json": d_cols["metadata_json"][i],
                }
                for i in range(n_chunks)
            ]
            # CSR lookup table build (zero per-token Python tuple allocations)
            vocab_to_id = {tok: idx for idx, tok in enumerate(d_vocab)}
        deser_ms = (time.perf_counter() - t1) * 1000
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        results[level_label] = {
            "uncompressed_mb": round(raw_total / (1024 * 1024), 3),
            "compressed_mb": round(len(bundle_bytes) / (1024 * 1024), 3),
            "compression_ratio": round(raw_total / len(bundle_bytes), 2),
            "serialize_compress_ms": round(ser_ms, 2),
            "decompress_deserialize_ms": round(deser_ms, 2),
            "peak_load_mem_mb": round(peak / (1024 * 1024), 2),
            "vocab_count": len(vocab_to_id),
            "chunks_reconstructed": len(reconstructed_chunks),
        }
        del bundle_bytes, d_cols, reconstructed_chunks, d_path, d_doc_norm, d_idf, d_indptr, d_doc_ids, d_tfs

    return results


def main():
    report = {"repos": {}}
    configs = [
        ("markupsafe", None),
        ("documenso_scale", (2750, 13878)),
        ("fastapi_scale", (2842, 19375)),
        ("django_scale", (2876, 42535)),
    ]
    for name, dims in configs:
        if dims is None:
            chunks = _extract_real_markupsafe_chunks()
        else:
            files, n_chunks = dims
            chunks = _generate_synthetic_chunks(
                repo_name=name,
                file_count=files,
                chunk_count=n_chunks,
                repository_key="github:bench/repo@main",
                generation="gen-bench-1",
                commit_sha="b" * 40,
            )
        hyd = profile_existing_hydration(chunks, profile_qdrant=(len(chunks) <= 2000))
        serialized, bm25, path_index = hyd.pop("_objects")
        fmts = benchmark_formats(serialized, bm25, path_index)
        report["repos"][name] = {
            "existing_hydration": hyd,
            "artifact_formats": fmts,
            "process_rss_mb": _rss_mb(),
        }
        del serialized, bm25, path_index, chunks

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
