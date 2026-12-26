"""BM25 (Okapi BM25) sparse lexical retrieval implemented from scratch.

Formula (Lucene / Robertson-Sparck Jones variant):
    IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score(D, Q) = sum_{t in Q} IDF(t) * (tf(t, D) * (k1 + 1)) /
                                       (tf(t, D) + k1 * (1 - b + b * |D| / avgdl))
"""

from __future__ import annotations

import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence

from backend.chunking.models import Chunk
from backend.retrieval.filters import FilterExpression, matches_filter, validate_filter
from backend.vector_store.base import VectorSearchResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Tokenizer(ABC):
    """Abstract text tokenizer for sparse lexical retrieval."""

    @abstractmethod
    def tokenize(self, text: str) -> list[str]:
        """Convert raw text into a list of normalized tokens."""


class SimpleTokenizer(Tokenizer):
    """Unicode-normalized, lowercased alphanumeric tokenizer with optional stopword filtering."""

    def __init__(self, *, stopwords: frozenset[str] | None = None) -> None:
        self.stopwords = stopwords or frozenset()

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        normalized = unicodedata.normalize("NFKC", text).lower()
        tokens = _TOKEN_RE.findall(normalized)
        if self.stopwords:
            return [t for t in tokens if t not in self.stopwords]
        return tokens


class BM25Retriever:
    """Okapi BM25 sparse retriever built from scratch with incremental add/delete."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        if k1 < 0:
            raise ValueError("BM25 k1 must be non-negative.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("BM25 b must be in [0.0, 1.0].")
        self.k1 = k1
        self.b = b
        self.tokenizer: Tokenizer = tokenizer if tokenizer is not None else SimpleTokenizer()

        self._chunks: dict[str, Chunk] = {}
        self._insertion_order: list[str] = []
        self._doc_term_freqs: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._doc_freqs: Counter[str] = Counter()
        self._total_doc_length: int = 0

    @property
    def corpus_size(self) -> int:
        return len(self._chunks)

    @property
    def avg_doc_length(self) -> float:
        if not self._chunks:
            return 0.0
        return self._total_doc_length / len(self._chunks)

    def document_frequency(self, term: str) -> int:
        """Return the number of indexed documents containing `term`."""
        return self._doc_freqs.get(term, 0)

    def idf(self, term: str) -> float:
        """Compute non-negative Robertson-Sparck Jones IDF for `term`."""
        n = self.corpus_size
        if n == 0:
            return 0.0
        df = self._doc_freqs.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def add_chunks(self, chunks: Sequence[Chunk]) -> int:
        """Index or update chunks incrementally. Returns number of chunks processed."""
        if not chunks:
            return 0
        for chunk in chunks:
            if chunk.chunk_id in self._chunks:
                self.delete_chunks([chunk.chunk_id])
            tokens = self.tokenizer.tokenize(chunk.text)
            tf = Counter(tokens)
            doc_len = len(tokens)

            self._chunks[chunk.chunk_id] = chunk
            self._insertion_order.append(chunk.chunk_id)
            self._doc_term_freqs[chunk.chunk_id] = tf
            self._doc_lengths[chunk.chunk_id] = doc_len
            self._total_doc_length += doc_len
            for term in tf:
                self._doc_freqs[term] += 1
        return len(chunks)

    def delete_chunks(self, chunk_ids: Sequence[str]) -> int:
        """Remove chunks by ID and update document frequencies and average length."""
        if not chunk_ids:
            return 0
        removed = 0
        to_remove = set(chunk_ids)
        for cid in list(to_remove):
            if cid not in self._chunks:
                continue
            tf = self._doc_term_freqs.pop(cid)
            doc_len = self._doc_lengths.pop(cid)
            self._chunks.pop(cid)
            self._total_doc_length -= doc_len
            for term in tf:
                self._doc_freqs[term] -= 1
                if self._doc_freqs[term] <= 0:
                    del self._doc_freqs[term]
            removed += 1
        if removed > 0:
            self._insertion_order = [cid for cid in self._insertion_order if cid not in to_remove]
        return removed

    def clear(self) -> None:
        """Reset the BM25 index."""
        self._chunks.clear()
        self._insertion_order.clear()
        self._doc_term_freqs.clear()
        self._doc_lengths.clear()
        self._doc_freqs.clear()
        self._total_doc_length = 0

    def score_document(self, chunk_id: str, query_tokens: Sequence[str]) -> float:
        """Compute BM25 score of a single indexed chunk for `query_tokens`."""
        if not query_tokens or chunk_id not in self._chunks:
            return 0.0
        avgdl = self.avg_doc_length
        if avgdl <= 0.0:
            return 0.0

        tf_map = self._doc_term_freqs[chunk_id]
        doc_len = self._doc_lengths[chunk_id]
        norm_factor = 1.0 - self.b + self.b * (doc_len / avgdl)

        score = 0.0
        for term in query_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            idf_val = self.idf(term)
            denom = tf + self.k1 * norm_factor
            if denom > 0.0:
                score += idf_val * (tf * (self.k1 + 1.0)) / denom
        return score

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        metadata_filter: FilterExpression | None = None,
    ) -> list[VectorSearchResult]:
        """Rank indexed chunks by BM25 score for `query`."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        validate_filter(metadata_filter)

        if not isinstance(query, str) or not query.strip() or not self._chunks:
            return []

        query_tokens = self.tokenizer.tokenize(query)
        if not query_tokens:
            return []

        scored: list[tuple[float, int, str]] = []
        for pos, cid in enumerate(self._insertion_order):
            chunk = self._chunks[cid]
            if metadata_filter is not None and not matches_filter(
                chunk.metadata, metadata_filter, validate=False
            ):
                continue
            score = self.score_document(cid, query_tokens)
            if score > 0.0:
                scored.append((score, pos, cid))

        # Deterministic ordering: highest score first, then earliest insertion order, then chunk_id
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))

        results: list[VectorSearchResult] = []
        for rank, (score, _, cid) in enumerate(scored[:top_k], start=1):
            chunk = self._chunks[cid]
            results.append(
                VectorSearchResult(
                    chunk=chunk,
                    score=score,
                    metric="bm25",
                    rank=rank,
                    metadata=dict(chunk.metadata),
                )
            )
        return results
