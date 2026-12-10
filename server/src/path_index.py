"""Compact precomputed repository path and symbol flags for fast intent retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(slots=True)
class _FilePathEntry:
    file_path_lower: str
    basename: str
    stem: str
    translated_family: Optional[str]
    is_test_path: bool
    is_intent_test_path: bool
    is_doc: bool
    doc_priority: int
    is_api_entry: bool
    is_api_path: bool
    is_setup_file: bool
    is_agent_file: bool
    has_test_substr: bool
    chunk_indices: List[int]


@dataclass(slots=True)
class _RepoPathIndex:
    files: List[_FilePathEntry]
    chunk_file_path_lower: List[str]
    chunk_translated_family: List[Optional[str]]
    symbol_lower: List[str]
    signature_lower: List[str]
    text_lower: List[str]
    source_text_lower: List[str]
    is_fallback: List[bool]
    has_error_tokens: List[bool]
    has_setup_tokens: List[bool]

    def to_serializable(self) -> dict:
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
                for e in self.files
            ],
            "chunk_file_path_lower": self.chunk_file_path_lower,
            "chunk_translated_family": self.chunk_translated_family,
            "symbol_lower": self.symbol_lower,
            "signature_lower": self.signature_lower,
            "text_lower": self.text_lower,
            "source_text_lower": self.source_text_lower,
            "is_fallback": self.is_fallback,
            "has_error_tokens": self.has_error_tokens,
            "has_setup_tokens": self.has_setup_tokens,
        }

    @classmethod
    def from_serializable(cls, payload: dict) -> "_RepoPathIndex":
        files = [_FilePathEntry(*row) for row in payload["files"]]
        return cls(
            files=files,
            chunk_file_path_lower=list(payload["chunk_file_path_lower"]),
            chunk_translated_family=list(payload["chunk_translated_family"]),
            symbol_lower=list(payload["symbol_lower"]),
            signature_lower=list(payload["signature_lower"]),
            text_lower=list(payload["text_lower"]),
            source_text_lower=list(payload["source_text_lower"]),
            is_fallback=list(payload["is_fallback"]),
            has_error_tokens=list(payload["has_error_tokens"]),
            has_setup_tokens=list(payload["has_setup_tokens"]),
        )

    def estimated_bytes(self) -> int:
        total = 256
        for entry in self.files:
            total += (
                len(entry.file_path_lower)
                + len(entry.basename)
                + len(entry.stem)
                + len(entry.translated_family or "")
                + len(entry.chunk_indices) * 8
                + 160
            )
        for col in (
            self.chunk_file_path_lower,
            self.symbol_lower,
            self.signature_lower,
            self.text_lower,
            self.source_text_lower,
        ):
            total += sum(len(s) + 48 for s in col)
        total += len(self.is_fallback) * 24
        return total
