import math
import os
import re
import threading
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from src.app_logging import get_logger
from src.performance import (
    benchmark_capture_active,
    benchmark_observe,
    benchmark_span,
    profile_increment,
    profile_observe,
    profile_sample,
    profile_span,
    synchronize_cuda_for_benchmark,
)


startup_logger = get_logger("startup")

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_./:-]*")
SPLIT_RE = re.compile(r"[./:_-]+")
CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+")
QWEN_RERANKER_ID = "Qwen/Qwen3-Reranker-0.6B"
RERANK_INSTRUCTION = (
    "Given a codebase question, determine whether the source passage provides "
    "direct evidence needed to answer it"
)
RERANK_PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on '
    'the Query and the Instruct provided. Note that the answer can only be "yes" '
    'or "no".<|im_end|>\n<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RERANK_MAX_LENGTH = 8192


def tokenize(text: str) -> List[str]:
    raw_tokens = TOKEN_RE.findall(text or "")
    tokens = []

    for raw in raw_tokens:
        lowered = raw.lower()
        tokens.append(lowered)

        # Keep the original code/path token, but also expose its components to
        # BM25. This makes sendDocument, seal-document.handler.ts, etc. match
        # natural-language queries much more reliably.
        pieces = SPLIT_RE.split(raw)
        for piece in pieces:
            if not piece:
                continue
            tokens.append(piece.lower())
            camel_parts = CAMEL_RE.findall(piece)
            for part in camel_parts:
                if part:
                    tokens.append(part.lower())

    return tokens


class FastBM25Index:
    """Inverted-index BM25Okapi scorer with exact parity and O(N) top-k selection."""

    def __init__(
        self,
        corpus_tokens: List[List[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ):
        self.k1 = float(k1)
        self.b = float(b)
        self.epsilon = float(epsilon)
        self.corpus_size = len(corpus_tokens)
        self._idf_dict: Dict[str, float] = {}
        self._postings_dict: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._vocab_list: Optional[List[str]] = None
        self._vocab_to_id: Optional[Dict[str, int]] = None
        self._idf_arr: Optional[np.ndarray] = None
        self._indptr: Optional[np.ndarray] = None
        self._doc_ids: Optional[np.ndarray] = None
        self._tfs: Optional[np.ndarray] = None

        if self.corpus_size == 0:
            self.avgdl = 0.0
            self.doc_norm = np.zeros(0, dtype=np.float64)
            return

        doc_lens = np.empty(self.corpus_size, dtype=np.float64)
        token_docs: Dict[str, list[int]] = defaultdict(list)
        token_tfs: Dict[str, list[int]] = defaultdict(list)
        total_tokens = 0

        for doc_idx, document in enumerate(corpus_tokens):
            doc_len = len(document)
            doc_lens[doc_idx] = doc_len
            total_tokens += doc_len
            if not document:
                continue
            freqs = Counter(document)
            for word, freq in freqs.items():
                token_docs[word].append(doc_idx)
                token_tfs[word].append(freq)

        self.avgdl = total_tokens / self.corpus_size
        if self.avgdl > 0.0:
            self.doc_norm = self.k1 * (
                1.0 - self.b + self.b * (doc_lens / self.avgdl)
            )
        else:
            self.doc_norm = np.ones(self.corpus_size, dtype=np.float64)

        if not token_docs:
            return

        idf_sum = 0.0
        negative_idfs = []
        for word, docs in token_docs.items():
            df = len(docs)
            idf = math.log(self.corpus_size - df + 0.5) - math.log(df + 0.5)
            self._idf_dict[word] = idf
            idf_sum += idf
            if idf < 0.0:
                negative_idfs.append(word)
            self._postings_dict[word] = (
                np.asarray(docs, dtype=np.int32),
                np.asarray(token_tfs[word], dtype=np.float64),
            )

        average_idf = idf_sum / len(self._idf_dict)
        eps = self.epsilon * average_idf
        for word in negative_idfs:
            self._idf_dict[word] = eps

    @property
    def idf(self) -> Dict[str, float]:
        if self._idf_dict is None and self._vocab_list is not None and self._idf_arr is not None:
            self._idf_dict = {
                word: float(self._idf_arr[idx])
                for idx, word in enumerate(self._vocab_list)
            }
        return self._idf_dict if self._idf_dict is not None else {}

    @property
    def postings(self) -> Dict[str, tuple[np.ndarray, np.ndarray]]:
        if (
            self._postings_dict is None
            and self._vocab_list is not None
            and self._indptr is not None
            and self._doc_ids is not None
            and self._tfs is not None
        ):
            rebuilt: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for idx, word in enumerate(self._vocab_list):
                s = int(self._indptr[idx])
                e = int(self._indptr[idx + 1])
                rebuilt[word] = (
                    self._doc_ids[s:e],
                    self._tfs[s:e].astype(np.float64, copy=False),
                )
            self._postings_dict = rebuilt
        return self._postings_dict if self._postings_dict is not None else {}

    def to_csr_arrays(self) -> tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Serialize BM25 structures into safe CSR NumPy arrays (no pickle)."""
        meta = {
            "k1": self.k1,
            "b": self.b,
            "epsilon": self.epsilon,
            "corpus_size": int(self.corpus_size),
            "avgdl": float(self.avgdl),
        }
        if (
            self._vocab_list is not None
            and self._idf_arr is not None
            and self._indptr is not None
            and self._doc_ids is not None
            and self._tfs is not None
        ):
            return (
                list(self._vocab_list),
                self._idf_arr,
                self.doc_norm,
                self._indptr,
                self._doc_ids,
                self._tfs,
                meta,
            )

        vocab = list(self._idf_dict.keys())
        idf_arr = np.array([self._idf_dict[w] for w in vocab], dtype=np.float64)
        indptr = np.empty(len(vocab) + 1, dtype=np.int64)
        indptr[0] = 0
        doc_parts = []
        tf_parts = []
        offset = 0
        for idx, word in enumerate(vocab):
            docs, tfs = self._postings_dict[word]
            doc_parts.append(np.asarray(docs, dtype=np.int32))
            tf_parts.append(np.asarray(tfs, dtype=np.uint32))
            offset += len(docs)
            indptr[idx + 1] = offset
        doc_ids = np.concatenate(doc_parts) if doc_parts else np.zeros(0, dtype=np.int32)
        tfs_arr = np.concatenate(tf_parts) if tf_parts else np.zeros(0, dtype=np.uint32)
        return vocab, idf_arr, self.doc_norm, indptr, doc_ids, tfs_arr, meta

    @classmethod
    def from_csr_arrays(
        cls,
        vocab: List[str],
        idf_arr: np.ndarray,
        doc_norm: np.ndarray,
        indptr: np.ndarray,
        doc_ids: np.ndarray,
        tfs_arr: np.ndarray,
        meta: dict,
    ) -> "FastBM25Index":
        """Reconstruct a zero-copy CSR-backed FastBM25Index without re-tokenizing."""
        obj = cls.__new__(cls)
        obj.k1 = float(meta["k1"])
        obj.b = float(meta["b"])
        obj.epsilon = float(meta["epsilon"])
        obj.corpus_size = int(meta["corpus_size"])
        obj.avgdl = float(meta["avgdl"])
        obj.doc_norm = np.asarray(doc_norm, dtype=np.float64)
        obj._vocab_list = list(vocab)
        obj._vocab_to_id = {word: idx for idx, word in enumerate(obj._vocab_list)}
        obj._idf_arr = np.asarray(idf_arr, dtype=np.float64)
        obj._indptr = np.asarray(indptr, dtype=np.int64)
        obj._doc_ids = np.asarray(doc_ids, dtype=np.int32)
        obj._tfs = np.asarray(tfs_arr, dtype=np.uint32)
        obj._idf_dict = None
        obj._postings_dict = None
        return obj

    def estimated_bytes(self) -> int:
        if self._vocab_to_id is not None:
            total = int(self.doc_norm.nbytes)
            for arr in (self._idf_arr, self._indptr, self._doc_ids, self._tfs):
                if arr is not None:
                    total += int(arr.nbytes)
            total += sum(len(tok) + 64 for tok in (self._vocab_list or ()))
            return total
        total = int(self.doc_norm.nbytes)
        for docs, tfs in self._postings_dict.values():
            total += int(docs.nbytes) + int(tfs.nbytes) + 96
        total += sum(len(tok) + 48 for tok in self._idf_dict)
        return total

    def get_scores(self, tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float64)
        if self.corpus_size == 0 or not tokens or self.avgdl == 0.0:
            return scores
        k1_plus_1 = self.k1 + 1.0
        if self._vocab_to_id is not None and self._idf_arr is not None:
            vocab_to_id = self._vocab_to_id
            idf_arr = self._idf_arr
            indptr = self._indptr
            doc_ids = self._doc_ids
            tfs = self._tfs
            doc_norm = self.doc_norm
            for token, query_count in Counter(tokens).items():
                tid = vocab_to_id.get(token)
                if tid is None:
                    continue
                idf = float(idf_arr[tid])
                if not idf:
                    continue
                s = int(indptr[tid])
                e = int(indptr[tid + 1])
                doc_indices = doc_ids[s:e]
                term_freqs = tfs[s:e]
                scores[doc_indices] += (
                    (query_count * idf)
                    * (term_freqs * k1_plus_1)
                    / (term_freqs + doc_norm[doc_indices])
                )
            return scores

        for token, query_count in Counter(tokens).items():
            idf = self._idf_dict.get(token)
            if not idf:
                continue
            doc_indices, term_freqs = self._postings_dict[token]
            scores[doc_indices] += (
                (query_count * idf)
                * (term_freqs * k1_plus_1)
                / (term_freqs + self.doc_norm[doc_indices])
            )
        return scores

    def top_k_indices(self, tokens: List[str], top_k: int) -> tuple[List[int], np.ndarray]:
        scores = self.get_scores(tokens)
        effective_k = min(max(0, int(top_k)), self.corpus_size)
        if effective_k == 0:
            return [], scores
        if effective_k >= self.corpus_size:
            order = sorted(
                range(self.corpus_size),
                key=lambda idx: (-float(scores[idx]), idx),
            )
            return order, scores
        cutoff = float(
            np.partition(scores, self.corpus_size - effective_k)[
                self.corpus_size - effective_k
            ]
        )
        above = np.flatnonzero(scores > cutoff)
        ordered_above = sorted(
            above.tolist(),
            key=lambda idx: (-float(scores[idx]), idx),
        )
        need = effective_k - len(ordered_above)
        if need <= 0:
            return ordered_above[:effective_k], scores
        tied = np.flatnonzero(scores == cutoff)[:need].tolist()
        return ordered_above + tied, scores


class HybridSearchEngine:
    def __init__(
        self,
        model_name: str = None,
        batch_size: int = None,
        logits_mode: Optional[str] = None,
        inference_client=None,
    ):
        configured_logits_mode = (
            logits_mode
            if logits_mode is not None
            else os.getenv("RERANKER_LOGITS_MODE", "full_logits").strip()
        )
        if configured_logits_mode not in {"full_logits", "last_token_logits"}:
            raise ValueError(
                "RERANKER_LOGITS_MODE must be 'full_logits' or 'last_token_logits'"
            )
        self.reranker_logits_mode = configured_logits_mode
        self.inference_client = inference_client
        self.reranker_model_name = model_name or os.getenv(
            "RERANKER_MODEL_ID", QWEN_RERANKER_ID
        )
        self.rerank_batch_size = max(
            1,
            batch_size or int(os.getenv("RAG_RERANK_BATCH_SIZE", "4")),
        )
        if inference_client is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.device = self._select_device()
            reranker_revision = os.getenv("RERANKER_MODEL_REVISION", "").strip() or None
            self.reranker_tokenizer = AutoTokenizer.from_pretrained(
                self.reranker_model_name,
                revision=reranker_revision,
                trust_remote_code=True,
                padding_side="left",
            )
            if self.reranker_tokenizer.pad_token is None:
                self.reranker_tokenizer.pad_token = self.reranker_tokenizer.eos_token
            self.reranker = AutoModelForCausalLM.from_pretrained(
                self.reranker_model_name,
                revision=reranker_revision,
                trust_remote_code=True,
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
            ).to(self.device)
            self.reranker.config.pad_token_id = self.reranker_tokenizer.pad_token_id
            self.reranker.eval()
            self._yes_token_id = self._label_token_id("yes")
            self._no_token_id = self._label_token_id("no")
            self._prefix_token_ids = self.reranker_tokenizer.encode(
                RERANK_PREFIX,
                add_special_tokens=False,
            )
            self._suffix_token_ids = self.reranker_tokenizer.encode(
                RERANK_SUFFIX,
                add_special_tokens=False,
            )
            startup_logger.info("Reranker model loaded")
        else:
            self.device = "remote"
        self._repo_indexes: Dict[int, dict] = {}
        self._index_lock = threading.Lock()

    def build_for_repository(
        self,
        repo_id: int,
        chunks: List[dict],
        *,
        generation: Optional[str] = None,
    ):
        if not chunks:
            with self._index_lock:
                self._repo_indexes.pop(repo_id, None)
            return

        with profile_span("index.bm25_reconstruction"):
            corpus_tokens = [tokenize(chunk["searchable_text"]) for chunk in chunks]
            bm25 = FastBM25Index(corpus_tokens) if corpus_tokens else None
        with self._index_lock:
            self._repo_indexes[repo_id] = {
                "bm25": bm25,
                "chunks": chunks,
                "generation": generation,
            }

    def remove_repository(self, repo_id: int):
        with self._index_lock:
            self._repo_indexes.pop(repo_id, None)

    def bm25_search(
        self,
        chunks: List[dict],
        query: str,
        top_k: int = 12,
        repo_id: Optional[int] = None,
        generation: Optional[str] = None,
        bm25_index: Optional[FastBM25Index] = None,
    ) -> List[dict]:
        if not chunks:
            return []
        with profile_span("retrieval.bm25_query_tokenization"):
            tokens = tokenize(query)
        if not tokens:
            return []

        bm25 = bm25_index
        source_chunks = chunks
        cache_hit = bm25 is not None

        if bm25 is None and repo_id is not None:
            with self._index_lock:
                cached = self._repo_indexes.get(repo_id)
            if (
                cached is not None
                and len(cached["chunks"]) == len(chunks)
                and (generation is None or cached.get("generation") == generation)
            ):
                bm25 = cached["bm25"]
                source_chunks = cached["chunks"]
                cache_hit = True

        profile_observe("retrieval.bm25_index_cache_hit", cache_hit)

        if bm25 is None:
            corpus_tokens = [tokenize(chunk["searchable_text"]) for chunk in chunks]
            bm25 = FastBM25Index(corpus_tokens) if corpus_tokens else None
            source_chunks = chunks

        if not bm25:
            return []

        profile_observe("retrieval.bm25_corpus_chunks_scored", len(source_chunks))
        profile_increment("retrieval.bm25_chunk_scores_computed", len(source_chunks))
        with profile_span("retrieval.bm25_scoring_and_sort"):
            top_indices, scores = bm25.top_k_indices(tokens, top_k)
        profile_observe("retrieval.bm25_candidate_count", len(top_indices))

        results = []
        with profile_span("retrieval.bm25_candidate_materialization"):
            for rank, idx in enumerate(top_indices, start=1):
                if float(scores[idx]) <= 0.0:
                    continue
                chunk = dict(source_chunks[idx])
                chunk["bm25_score"] = float(scores[idx])
                chunk["bm25_rank"] = len(results) + 1
                results.append(chunk)
        return results

    def reciprocal_rank_fusion(
        self,
        lexical_results: List[dict],
        semantic_results: List[dict],
        top_k: int = 10,
        k: int = 60,
    ) -> List[dict]:
        with profile_span("retrieval.rrf"):
            fused = defaultdict(lambda: {"rrf_score": 0.0})

            for rank, item in enumerate(lexical_results, start=1):
                fused[item["id"]]["rrf_score"] += 1.0 / (k + rank)
                fused[item["id"]].update(item)

            for rank, item in enumerate(semantic_results, start=1):
                fused[item["id"]]["rrf_score"] += 1.0 / (k + rank)
                fused[item["id"]].update(item)

            merged = sorted(
                fused.values(),
                key=lambda item: item["rrf_score"],
                reverse=True,
            )
            result = merged[:top_k]
        profile_observe("retrieval.rrf_candidate_count", len(result))
        return result

    def rerank(
        self,
        query: str,
        candidates: List[dict],
        top_k: Optional[int] = None,
    ) -> List[dict]:
        if not candidates:
            return []

        with benchmark_span("reranker.total_wall"):
            with benchmark_span("reranker.prompt_formatting"):
                documents = [
                    f'{item["file_path"]}\n{item.get("signature") or ""}\n{item["content"]}'
                    for item in candidates
                ]
            profile_increment("reranker.candidates", len(documents))
            profile_observe("reranker.candidate_count", len(documents))
            scores = self._score_relevance_batch(query, documents)
            with benchmark_span("reranker.result_construction"):
                reranked = []
                for item, score in zip(candidates, scores):
                    enriched = dict(item)
                    enriched["rerank_score"] = score
                    reranked.append(enriched)

            with benchmark_span("reranker.python_sorting"):
                reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
            return reranked[:top_k] if top_k is not None else reranked

    def _score_relevance(self, query: str, document: str) -> float:
        return self.score_relevance_batch(query, [document])[0]

    def score_relevance_batch(self, query: str, documents: List[str]) -> List[float]:
        return self._score_relevance_batch(query, documents)

    def _score_relevance_batch(self, query: str, documents: List[str]) -> List[float]:
        if self.inference_client is not None:
            with benchmark_span("reranker.remote_inference"):
                return self.inference_client.score_relevance_batch(query, documents)

        import torch
        import torch.nn.functional as F

        if not documents:
            return []

        max_batch_tokens = max(
            1024,
            int(os.getenv("RAG_RERANK_MAX_BATCH_TOKENS", "16384")),
        )
        if len(documents) == 1:
            batch_groups = [[0]]
        else:
            ordered_indices = sorted(
                range(len(documents)),
                key=lambda idx: len(documents[idx]),
            )
            batch_groups = []
            current_group: List[int] = []
            query_len = len(query)
            for idx in ordered_indices:
                est_tokens = min(
                    RERANK_MAX_LENGTH,
                    (len(documents[idx]) + query_len) // 3 + 64,
                )
                if current_group and (
                    len(current_group) >= self.rerank_batch_size
                    or (len(current_group) + 1) * est_tokens > max_batch_tokens
                ):
                    batch_groups.append(current_group)
                    current_group = []
                current_group.append(idx)
            if current_group:
                batch_groups.append(current_group)

        scores = [0.0] * len(documents)
        for batch_indices in batch_groups:
            batch = [documents[idx] for idx in batch_indices]
            with benchmark_span("reranker.batch_input_preparation"):
                inputs = self._prepare_rerank_inputs(query, batch)
            with benchmark_span("reranker.cuda_sync_before_forward"):
                synchronize_cuda_for_benchmark(self.device)
            with profile_span("reranker.inference"):
                with benchmark_span("reranker.model_forward_cpu_wall"):
                    with torch.inference_mode():
                        logits_output = self._forward_reranker(inputs)
                if benchmark_capture_active():
                    with benchmark_span("reranker.logits_metadata"):
                        benchmark_observe(
                            "reranker.logits_mode",
                            self.reranker_logits_mode,
                        )
                        benchmark_observe(
                            "reranker.logits_output_shape",
                            [int(dimension) for dimension in logits_output.shape],
                        )
                        benchmark_observe(
                            "reranker.logits_output_dtype",
                            str(logits_output.dtype),
                        )
                        benchmark_observe(
                            "reranker.logits_output_bytes",
                            int(logits_output.numel() * logits_output.element_size()),
                        )
                        profile_sample(
                            "reranker.logits_output_sequence_length",
                            float(logits_output.shape[1]),
                        )
                        profile_sample(
                            "reranker.logits_output_bytes_by_batch",
                            float(logits_output.numel() * logits_output.element_size()),
                        )
                with benchmark_span("reranker.final_token_extraction"):
                    logits = logits_output[:, -1, :]
            with benchmark_span("reranker.cuda_sync_after_forward"):
                synchronize_cuda_for_benchmark(self.device)

            profile_increment("reranker.inference_batches")
            with benchmark_span("reranker.yes_no_logit_extraction"):
                label_logits = torch.stack(
                    [logits[:, self._no_token_id], logits[:, self._yes_token_id]],
                    dim=1,
                )
            if benchmark_capture_active():
                benchmark_observe(
                    "reranker.yes_no_logits_shape",
                    [int(dimension) for dimension in label_logits.shape],
                )
                benchmark_observe(
                    "reranker.yes_no_logits_dtype",
                    str(label_logits.dtype),
                )
            with benchmark_span("reranker.logits_dtype_conversion"):
                float_label_logits = label_logits.float()
            if benchmark_capture_active():
                benchmark_observe(
                    "reranker.probability_logits_dtype",
                    str(float_label_logits.dtype),
                )
            with benchmark_span("reranker.probability_calculation"):
                batch_scores = F.softmax(float_label_logits, dim=1)[:, 1]
            with benchmark_span("reranker.gpu_to_cpu_score_transfer"):
                cpu_scores = batch_scores.detach().cpu()
            with benchmark_span("reranker.python_score_construction"):
                for orig_idx, score in zip(batch_indices, cpu_scores):
                    scores[orig_idx] = float(score)
        return scores

    def _forward_reranker(self, inputs: dict):
        if self.reranker_logits_mode == "last_token_logits":
            return self.reranker(**inputs, logits_to_keep=1).logits
        return self.reranker(**inputs).logits

    def _prepare_rerank_inputs(self, query: str, documents: List[str]):
        import torch

        with benchmark_span("reranker.prompt_pair_formatting"):
            pairs = [
                self._format_rerank_pair(query, document) for document in documents
            ]
        content_limit = RERANK_MAX_LENGTH - len(self._prefix_token_ids) - len(
            self._suffix_token_ids
        )
        with benchmark_span("reranker.tokenization_cpu_wall"):
            with profile_span("reranker.tokenization"):
                encoded = self.reranker_tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=content_limit,
                    add_special_tokens=False,
                    return_attention_mask=True,
                    return_tensors="pt",
                )
        content_lengths = encoded["attention_mask"].sum(dim=1).tolist()
        complete_lengths = [
            int(length) + len(self._prefix_token_ids) + len(self._suffix_token_ids)
            for length in content_lengths
        ]
        profile_increment("reranker.input_tokens", sum(complete_lengths))
        profile_increment("reranker.input_candidates", len(complete_lengths))
        for length in complete_lengths:
            profile_sample("reranker.input_token_lengths", length)

        # Keep the fixed classifier prompt outside content truncation so the
        # final token always asks the model for its yes/no answer. Rebuild the
        # already padded batch with left padding around the complete sequence.
        with benchmark_span("reranker.padding_attention_mask_construction"):
            batch_size, content_width = encoded["input_ids"].shape
            prefix = torch.tensor(self._prefix_token_ids, dtype=torch.long)
            suffix = torch.tensor(self._suffix_token_ids, dtype=torch.long)
            sequence_width = len(prefix) + content_width + len(suffix)
            input_ids = torch.full(
                (batch_size, sequence_width),
                self.reranker_tokenizer.pad_token_id,
                dtype=torch.long,
            )
            attention_mask = torch.zeros_like(input_ids)

            for row in range(batch_size):
                content_ids = encoded["input_ids"][row][
                    encoded["attention_mask"][row].bool()
                ]
                sequence = torch.cat((prefix, content_ids, suffix))
                offset = sequence_width - len(sequence)
                input_ids[row, offset:] = sequence
                attention_mask[row, offset:] = 1

        with benchmark_span("reranker.cpu_to_gpu_transfer"):
            return {
                "input_ids": input_ids.to(self.device),
                "attention_mask": attention_mask.to(self.device),
            }

    @staticmethod
    def _format_rerank_pair(query: str, document: str) -> str:
        return (
            f"<Instruct>: {RERANK_INSTRUCTION}\n"
            f"<Query>: {query}\n"
            f"<Document>: {document}"
        )

    def _label_token_id(self, label: str) -> int:
        token_id = self.reranker_tokenizer.convert_tokens_to_ids(label)
        if token_id is None or token_id == self.reranker_tokenizer.unk_token_id:
            ids = self.reranker_tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1:
                raise RuntimeError(
                    f"Reranker label {label!r} must map to exactly one token; got {ids}."
                )
            token_id = ids[0]
        return int(token_id)

    @staticmethod
    def _select_device() -> str:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @staticmethod
    def normalize_semantic_results(results: List[dict]) -> List[dict]:
        normalized = []
        for rank, item in enumerate(results, start=1):
            enriched = dict(item)
            enriched["semantic_rank"] = rank
            enriched["semantic_score"] = float(item.get("semantic_score", 0.0))
            normalized.append(enriched)
        return normalized
