"""Common document representation and ingestion exception hierarchy."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


class IngestionError(Exception):
    """Base exception for document ingestion failures."""


class UnsupportedFormatError(IngestionError):
    """Raised when a file extension is not supported by any registered loader."""


class EmptyDocumentError(IngestionError):
    """Raised when a document contains no extractable text."""


class FileSizeLimitError(IngestionError):
    """Raised when a file exceeds the configured maximum size."""


class CorruptedDocumentError(IngestionError):
    """Raised when a file cannot be parsed due to corruption or invalid encoding."""


@dataclass(frozen=True)
class DocumentMetadata:
    """Structured source metadata attached to every ingested document."""

    filename: str
    source_path: str
    file_type: str
    file_size_bytes: int
    page_number: int | None = None
    total_pages: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert metadata to a plain serializable dictionary."""
        data: dict[str, Any] = {
            "filename": self.filename,
            "source_path": self.source_path,
            "file_type": self.file_type,
            "file_size_bytes": self.file_size_bytes,
        }
        if self.page_number is not None:
            data["page_number"] = self.page_number
        if self.total_pages is not None:
            data["total_pages"] = self.total_pages
        if self.extra:
            data.update(self.extra)
        return data


@dataclass(frozen=True)
class Document:
    """Unified representation of an ingested document or document page."""

    text: str
    metadata: DocumentMetadata
    doc_id: str = ""

    def __post_init__(self) -> None:
        if not self.text or not self.text.strip():
            raise EmptyDocumentError(
                f"Document {self.metadata.filename!r} contains no non-whitespace text."
            )
        if not self.doc_id:
            page_part = str(self.metadata.page_number or 0)
            raw = f"{self.metadata.source_path}|{page_part}|{self.text}".encode()
            digest = hashlib.sha256(raw).hexdigest()[:16]
            object.__setattr__(self, "doc_id", f"doc_{digest}")
