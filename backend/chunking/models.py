"""Chunk data model and chunking exceptions."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


class ChunkingError(Exception):
    """Raised when text normalization or chunking fails."""


@dataclass(frozen=True)
class Chunk:
    """A single text chunk derived from an ingested Document."""

    text: str
    chunk_id: str
    doc_id: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def build_stable_id(
        *,
        doc_id: str,
        chunk_index: int,
        start_char: int,
        end_char: int,
        text: str,
    ) -> str:
        """Compute a deterministic chunk identifier from source identity and span."""
        payload = f"{doc_id}|{chunk_index}|{start_char}|{end_char}|{text}".encode()
        digest = hashlib.sha256(payload).hexdigest()[:16]
        return f"chk_{digest}"
