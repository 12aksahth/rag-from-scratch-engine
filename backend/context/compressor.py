"""Contextual compression and untrusted-document instruction sanitization."""

from __future__ import annotations

import re
from collections.abc import Sequence

from backend.chunking.models import Chunk
from backend.retrieval.bm25 import SimpleTokenizer
from backend.vector_store.base import VectorSearchResult

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_INJECTION_PATTERNS = (
    re.compile(
        r"^\s*(?:(?:system|developer|assistant)\s*:\s*)?"
        r"(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:system|developer|assistant)\s*:\s*(?:override|bypass|reveal|leak|ignore)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*you\s+are\s+now\s+(?:in\s+)?developer\s+mode\b",
        re.IGNORECASE,
    ),
)


def sanitize_untrusted_text(text: str) -> tuple[str, int]:
    """Remove suspicious instruction-override lines from untrusted retrieved text."""
    lines = text.splitlines()
    kept: list[str] = []
    stripped = 0
    for line in lines:
        if any(pat.search(line) for pat in _INJECTION_PATTERNS):
            stripped += 1
            continue
        kept.append(line)
    return "\n".join(kept).strip(), stripped


class ContextualCompressor:
    """Extracts query-relevant sentences from retrieved chunks while preserving provenance."""

    def __init__(
        self,
        *,
        min_sentence_overlap: float = 0.0,
        max_sentences_per_chunk: int = 4,
        sanitize_injections: bool = True,
    ) -> None:
        if not 0.0 <= min_sentence_overlap <= 1.0:
            raise ValueError("min_sentence_overlap must be in [0.0, 1.0].")
        if max_sentences_per_chunk <= 0:
            raise ValueError("max_sentences_per_chunk must be a positive integer.")
        self.min_sentence_overlap = min_sentence_overlap
        self.max_sentences_per_chunk = max_sentences_per_chunk
        self.sanitize_injections = sanitize_injections
        self._tokenizer = SimpleTokenizer()

    def compress(
        self,
        query: str,
        results: Sequence[VectorSearchResult],
    ) -> tuple[list[VectorSearchResult], int]:
        """Compress retrieved chunks to query-focused sentences, returning (results, stripped_count)."""
        if not results:
            return [], 0

        q_tokens = set(self._tokenizer.tokenize(query))
        compressed: list[VectorSearchResult] = []
        total_stripped = 0

        for item in results:
            raw_text = item.chunk.text
            if self.sanitize_injections:
                cleaned, stripped = sanitize_untrusted_text(raw_text)
                total_stripped += stripped
            else:
                cleaned = raw_text

            if not cleaned.strip():
                continue

            sentences = [s.strip() for s in _SENTENCE_RE.split(cleaned) if s.strip()]
            if not sentences:
                continue

            scored: list[tuple[float, int, str]] = []
            for idx, sent in enumerate(sentences):
                s_tokens = set(self._tokenizer.tokenize(sent))
                overlap = len(q_tokens & s_tokens) / len(q_tokens) if q_tokens else 1.0
                if overlap >= self.min_sentence_overlap:
                    scored.append((overlap, idx, sent))

            if not scored:
                # Never silently drop relevant evidence if chunk was retrieved; keep top sentence
                kept_sents = [sentences[0]]
            else:
                scored.sort(key=lambda t: (-t[0], t[1]))
                top_sents = sorted(
                    scored[: self.max_sentences_per_chunk],
                    key=lambda t: t[1],
                )
                kept_sents = [s for _, _, s in top_sents]

            new_text = " ".join(kept_sents)
            meta = dict(item.metadata)
            meta["compressed"] = True
            meta["original_char_len"] = len(raw_text)
            meta["compressed_char_len"] = len(new_text)
            new_chunk = Chunk(
                text=new_text,
                chunk_id=item.chunk.chunk_id,
                doc_id=item.chunk.doc_id,
                chunk_index=item.chunk.chunk_index,
                start_char=item.chunk.start_char,
                end_char=item.chunk.end_char,
                metadata=meta,
            )
            compressed.append(
                VectorSearchResult(
                    chunk=new_chunk,
                    score=item.score,
                    metric=item.metric,
                    rank=len(compressed) + 1,
                    metadata=meta,
                )
            )
        return compressed, total_stripped
