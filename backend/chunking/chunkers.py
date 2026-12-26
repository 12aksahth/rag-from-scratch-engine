"""Chunking strategies: fixed-size, overlapping, and recursive character."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from backend.chunking.models import Chunk, ChunkingError
from backend.chunking.normalizer import normalize_text
from backend.ingestion.models import Document


class BaseChunker(ABC):
    """Abstract base class for document chunkers."""

    strategy_name: str = "base"

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        *,
        normalize: bool = True,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.normalize = normalize

    def _prepare_text(self, text: str) -> str:
        return normalize_text(text) if self.normalize else text.strip()

    def _build_chunk(
        self,
        *,
        doc: Document,
        text: str,
        chunk_index: int,
        start_char: int,
        end_char: int,
    ) -> Chunk:
        meta = doc.metadata.to_dict()
        meta.update(
            {
                "doc_id": doc.doc_id,
                "chunk_index": chunk_index,
                "start_char": start_char,
                "end_char": end_char,
                "chunk_strategy": self.strategy_name,
            }
        )
        chunk_id = Chunk.build_stable_id(
            doc_id=doc.doc_id,
            chunk_index=chunk_index,
            start_char=start_char,
            end_char=end_char,
            text=text,
        )
        return Chunk(
            text=text,
            chunk_id=chunk_id,
            doc_id=doc.doc_id,
            chunk_index=chunk_index,
            start_char=start_char,
            end_char=end_char,
            metadata=meta,
        )

    @abstractmethod
    def split_text(self, text: str) -> list[tuple[str, int, int]]:
        """Split text into (chunk_text, start_char, end_char) tuples."""

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a Document into Chunk objects preserving source metadata."""
        prepared = self._prepare_text(document.text)
        if not prepared:
            raise ChunkingError(
                f"Document {document.metadata.filename!r} is empty after normalization."
            )
        spans = self.split_text(prepared)
        return [
            self._build_chunk(
                doc=document,
                text=chunk_text,
                chunk_index=idx,
                start_char=start,
                end_char=end,
            )
            for idx, (chunk_text, start, end) in enumerate(spans)
        ]

    def chunk_documents(self, documents: Sequence[Document]) -> list[Chunk]:
        """Chunk a sequence of Documents into a flat list of Chunks."""
        chunks: list[Chunk] = []
        for doc in documents:
            chunks.extend(self.chunk_document(doc))
        return chunks


class FixedSizeChunker(BaseChunker):
    """Split text into fixed-size character windows with optional overlap."""

    strategy_name = "fixed"

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 0,
        *,
        normalize: bool = True,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap, normalize=normalize)

    def split_text(self, text: str) -> list[tuple[str, int, int]]:
        if not text:
            return []
        step = self.chunk_size - self.chunk_overlap
        spans: list[tuple[str, int, int]] = []
        start = 0
        length = len(text)
        while start < length:
            end = min(start + self.chunk_size, length)
            piece = text[start:end].strip()
            if piece:
                spans.append((piece, start, end))
            if end >= length:
                break
            start += step
        return spans


class OverlappingChunker(FixedSizeChunker):
    """Sliding-window overlapping chunker requiring positive overlap."""

    strategy_name = "overlapping"

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        *,
        normalize: bool = True,
    ) -> None:
        if chunk_overlap <= 0:
            raise ValueError("OverlappingChunker requires chunk_overlap > 0.")
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap, normalize=normalize)


class RecursiveCharacterChunker(BaseChunker):
    """Split text recursively along semantic separators before falling back to character slices."""

    strategy_name = "recursive"
    DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        *,
        separators: Sequence[str] | None = None,
        normalize: bool = True,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap, normalize=normalize)
        self.separators = tuple(separators) if separators is not None else self.DEFAULT_SEPARATORS

    def _split_recursive(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        if not separators:
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
                if text[i : i + self.chunk_size].strip()
            ]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
                if text[i : i + self.chunk_size].strip()
            ]

        if sep not in text:
            return self._split_recursive(text, remaining_seps)

        parts = text.split(sep)
        # Re-attach separator to preserve sentence/paragraph boundaries where helpful
        segments: list[str] = []
        for idx, part in enumerate(parts):
            piece = part if idx == len(parts) - 1 else part + sep
            if piece.strip():
                segments.append(piece)

        merged: list[str] = []
        current = ""
        for seg in segments:
            if len(seg) > self.chunk_size:
                if current.strip():
                    merged.append(current.strip())
                    current = ""
                merged.extend(self._split_recursive(seg, remaining_seps))
            elif len(current) + len(seg) <= self.chunk_size:
                current += seg
            else:
                if current.strip():
                    merged.append(current.strip())
                current = seg

        if current.strip():
            merged.append(current.strip())

        return merged

    def _apply_overlap(self, pieces: list[str], original_text: str) -> list[tuple[str, int, int]]:
        if not pieces:
            return []

        spans: list[tuple[str, int, int]] = []
        search_cursor = 0
        prev_piece = ""

        for idx, piece in enumerate(pieces):
            found = original_text.find(piece, search_cursor)
            if found == -1:
                found = original_text.find(piece)
            start_char = max(0, found)
            end_char = start_char + len(piece)
            search_cursor = max(search_cursor, start_char + 1)

            if idx > 0 and self.chunk_overlap > 0 and prev_piece:
                available = self.chunk_size - len(piece) - 1
                if available > 0:
                    overlap_len = min(self.chunk_overlap, available)
                    overlap_prefix = prev_piece[-overlap_len:].lstrip()
                    if overlap_prefix and not piece.startswith(overlap_prefix):
                        combined = f"{overlap_prefix} {piece}".strip()
                        if len(combined) <= self.chunk_size:
                            spans.append(
                                (combined, max(0, start_char - len(overlap_prefix)), end_char)
                            )
                            prev_piece = piece
                            continue

            spans.append((piece, start_char, end_char))
            prev_piece = piece

        return spans

    def split_text(self, text: str) -> list[tuple[str, int, int]]:
        if not text:
            return []
        pieces = self._split_recursive(text, self.separators)
        return self._apply_overlap(pieces, text)


def create_chunker(
    strategy: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    normalize: bool = True,
) -> BaseChunker:
    """Factory for creating a configured chunker by strategy name."""
    key = strategy.strip().lower()
    if key == "fixed":
        return FixedSizeChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap, normalize=normalize
        )
    if key == "overlapping":
        return OverlappingChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap, normalize=normalize
        )
    if key == "recursive":
        return RecursiveCharacterChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap, normalize=normalize
        )
    raise ValueError(
        f"Unknown chunking strategy {strategy!r}. Expected 'fixed', 'overlapping', or 'recursive'."
    )
