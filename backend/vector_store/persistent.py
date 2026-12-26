"""File-backed persistent vector store with atomic per-file writes and SHA-256 verification.

NOTE: This is a single-node local file-backed vector store (JSON manifest +
NumPy .npy matrix) for Phase 2 engineering and experimentation. It is NOT a
distributed production vector database.

Reliability & Concurrency Assumptions:
- Each file (``embeddings.npy`` and ``manifest.json``) is written to a temporary
  file and swapped via ``os.replace()``. However, updating two separate files
  is NOT a single atomic transaction: a process crash between the two
  ``os.replace()`` calls can leave ``embeddings.npy`` and ``manifest.json`` out
  of sync.
- On ``load()``, SHA-256 checksum verification detects such mismatches and raises
  ``CorruptedIndexError`` rather than silently serving corrupt data. Automatic
  recovery is not performed.
- Concurrent multi-process writes to the same ``storage_dir`` are not guarded
  by file locks and are therefore not guaranteed safe; use a single writer.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.chunking.models import Chunk
from backend.vector_store.in_memory import InMemoryVectorStore
from backend.vector_store.math import VectorMathError


class CorruptedIndexError(Exception):
    """Raised when persisted vector store files are corrupted, tampered, or incompatible."""


class PersistentVectorStore(InMemoryVectorStore):
    """Versioned, file-backed vector store with atomic persistence and SHA-256 verification."""

    STORAGE_VERSION = "2.0.0"
    MANIFEST_FILENAME = "manifest.json"
    EMBEDDINGS_FILENAME = "embeddings.npy"

    def __init__(
        self,
        storage_dir: str | Path,
        *,
        auto_load: bool = True,
        auto_save: bool = True,
    ) -> None:
        super().__init__()
        self.storage_dir = Path(storage_dir)
        self.auto_save = auto_save
        if auto_load and self.manifest_path.exists():
            self.load()

    @property
    def manifest_path(self) -> Path:
        return self.storage_dir / self.MANIFEST_FILENAME

    @property
    def embeddings_path(self) -> Path:
        return self.storage_dir / self.EMBEDDINGS_FILENAME

    def add(self, chunks: Sequence[Chunk], embeddings: NDArray[np.float32]) -> list[str]:
        ids = super().add(chunks, embeddings)
        if self.auto_save:
            self.save()
        return ids

    def update(self, chunk: Chunk, embedding: NDArray[np.float32]) -> str:
        """Update an existing record or insert if not present, then persist if auto_save is enabled."""
        emb = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        return self.add([chunk], emb)[0]

    def delete(self, record_ids: Sequence[str]) -> int:
        removed = super().delete(record_ids)
        if removed > 0 and self.auto_save:
            self.save()
        return removed

    def clear(self) -> None:
        super().clear()
        if self.auto_save:
            self.save()

    def rebuild_index(self) -> None:
        """Reconstruct the in-memory ID index and contiguous NumPy matrix from stored records."""
        if not self._records:
            self._id_to_index.clear()
            self._matrix = None
            self._dimension = None
        else:
            self._id_to_index = {rec.record_id: idx for idx, rec in enumerate(self._records)}
            self._matrix = np.vstack([rec.embedding for rec in self._records]).astype(np.float32)
            self._dimension = int(self._matrix.shape[1])
        if self.auto_save:
            self.save()

    def save(self) -> None:
        """Atomically persist manifest and embeddings to disk."""
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        emb_tmp = self.storage_dir / f"{self.EMBEDDINGS_FILENAME}.tmp"
        manifest_tmp = self.storage_dir / f"{self.MANIFEST_FILENAME}.tmp"

        if self._matrix is not None and self._records:
            matrix_to_write = np.asarray(self._matrix, dtype=np.float32)
            with emb_tmp.open("wb") as f:
                np.save(f, matrix_to_write, allow_pickle=False)
            emb_bytes = emb_tmp.read_bytes()
            emb_sha256 = hashlib.sha256(emb_bytes).hexdigest()
            os.replace(emb_tmp, self.embeddings_path)
        else:
            emb_sha256 = ""
            if self.embeddings_path.exists():
                self.embeddings_path.unlink()

        records_payload: list[dict[str, Any]] = [
            {
                "chunk_id": rec.chunk.chunk_id,
                "doc_id": rec.chunk.doc_id,
                "chunk_index": rec.chunk.chunk_index,
                "start_char": rec.chunk.start_char,
                "end_char": rec.chunk.end_char,
                "text": rec.chunk.text,
                "metadata": rec.chunk.metadata,
            }
            for rec in self._records
        ]

        manifest = {
            "storage_version": self.STORAGE_VERSION,
            "count": len(self._records),
            "dimension": self._dimension,
            "embeddings_sha256": emb_sha256,
            "records": records_payload,
        }
        manifest_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(manifest_tmp, self.manifest_path)

    def load(self) -> None:
        """Load and validate persisted manifest and embeddings from disk."""
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Vector store manifest not found: {self.manifest_path}")

        try:
            raw_manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise CorruptedIndexError(
                f"Failed to read manifest {self.manifest_path}: {exc}"
            ) from exc

        if not isinstance(raw_manifest, dict):
            raise CorruptedIndexError("Manifest root must be a JSON object.")

        version = raw_manifest.get("storage_version")
        if version != self.STORAGE_VERSION:
            raise CorruptedIndexError(
                f"Unsupported storage_version {version!r}; expected {self.STORAGE_VERSION!r}."
            )

        records_data = raw_manifest.get("records")
        expected_count = raw_manifest.get("count")
        expected_dim = raw_manifest.get("dimension")
        expected_sha = raw_manifest.get("embeddings_sha256")

        if (
            not isinstance(expected_count, int)
            or isinstance(expected_count, bool)
            or expected_count < 0
        ):
            raise CorruptedIndexError("Manifest count must be a non-negative integer.")
        if not isinstance(records_data, list) or expected_count != len(records_data):
            raise CorruptedIndexError("Manifest record count does not match records array length.")
        if expected_dim is not None and (
            not isinstance(expected_dim, int) or isinstance(expected_dim, bool) or expected_dim <= 0
        ):
            raise CorruptedIndexError("Manifest dimension must be a positive integer or null.")

        super().clear()
        if expected_count == 0:
            if expected_dim is not None:
                raise CorruptedIndexError("Empty manifest must not declare a non-null dimension.")
            if expected_sha not in ("", None):
                raise CorruptedIndexError(
                    "Empty manifest must not declare a non-empty embeddings_sha256."
                )
            if self.embeddings_path.exists():
                raise CorruptedIndexError(
                    f"Stale embeddings file {self.embeddings_path} found for empty manifest."
                )
            return

        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise CorruptedIndexError(
                "Non-empty manifest requires a valid 64-character SHA-256 embeddings_sha256."
            )

        if not self.embeddings_path.exists():
            raise CorruptedIndexError(
                f"Missing embeddings file {self.embeddings_path} for non-empty manifest."
            )

        try:
            actual_sha = hashlib.sha256(self.embeddings_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise CorruptedIndexError(
                    "Embeddings checksum mismatch: index file may be corrupted."
                )
            with self.embeddings_path.open("rb") as f:
                matrix = np.load(f, allow_pickle=False)
        except CorruptedIndexError:
            raise
        except Exception as exc:
            raise CorruptedIndexError(f"Failed to load embeddings array: {exc}") from exc

        if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
            raise CorruptedIndexError("Persisted embeddings must be a 2D NumPy array.")
        if matrix.shape[0] != expected_count:
            raise CorruptedIndexError(
                f"Embeddings row count ({matrix.shape[0]}) != manifest count ({expected_count})."
            )
        if expected_dim is not None and matrix.shape[1] != expected_dim:
            raise CorruptedIndexError(
                f"Embeddings dimension ({matrix.shape[1]}) != manifest dimension ({expected_dim})."
            )
        if not np.all(np.isfinite(matrix)):
            raise CorruptedIndexError("Persisted embeddings contain NaN or Inf values.")

        try:
            chunks = []
            for item in records_data:
                if not isinstance(item, dict):
                    raise TypeError("Each record entry must be a JSON object.")
                raw_meta = item.get("metadata", {})
                if not isinstance(raw_meta, dict):
                    raise TypeError("Record metadata must be a JSON object.")
                chunks.append(
                    Chunk(
                        text=str(item["text"]),
                        chunk_id=str(item["chunk_id"]),
                        doc_id=str(item["doc_id"]),
                        chunk_index=int(item["chunk_index"]),
                        start_char=int(item["start_char"]),
                        end_char=int(item["end_char"]),
                        metadata=dict(raw_meta),
                    )
                )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise CorruptedIndexError(f"Malformed record entry in manifest: {exc}") from exc

        try:
            super().add(chunks, matrix.astype(np.float32))
        except (ValueError, VectorMathError) as exc:
            raise CorruptedIndexError(f"Failed to restore vector store state: {exc}") from exc
