"""Streaming generation utilities."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from backend.generation.base import LLMGenerator
from backend.generation.models import StreamChunk
from backend.vector_store.base import VectorSearchResult


def stream_generate(
    generator: LLMGenerator,
    query: str,
    context: str,
    *,
    retrieved_results: Sequence[VectorSearchResult] = (),
    chunk_size_chars: int = 40,
) -> Iterator[StreamChunk]:
    """Stream a generator's response in deterministic text chunks."""
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be a positive integer.")

    result = generator.generate(query, context, retrieved_results=retrieved_results)
    text = result.answer
    if not text:
        yield StreamChunk(text="", index=0, is_final=True, finish_reason="stop")
        return

    pieces = [text[i : i + chunk_size_chars] for i in range(0, len(text), chunk_size_chars)]
    for idx, piece in enumerate(pieces):
        is_last = idx == len(pieces) - 1
        yield StreamChunk(
            text=piece,
            index=idx,
            is_final=is_last,
            finish_reason="stop" if is_last else None,
        )
