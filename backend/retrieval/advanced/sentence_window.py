"""Sentence-window retrieval expanding matched sentences to surrounding context."""

from __future__ import annotations

import re
from collections.abc import Sequence

from backend.chunking.models import Chunk
from backend.embeddings.base import EmbeddingModel
from backend.ingestion.models import Document
from backend.retrieval.bm25 import BM25Retriever
from backend.retrieval.dense import AdvancedDenseRetriever
from backend.retrieval.filters import FilterExpression
from backend.retrieval.hybrid import HybridRetriever
from backend.vector_store.base import VectorSearchResult
from backend.vector_store.in_memory import InMemoryVectorStore

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class SentenceWindowRetriever:
    """Indexes individual sentences and expands matches to a +/- window_size span."""

    def __init__(
        self,
        *,
        embedder: EmbeddingModel,
        window_size: int = 1,
    ) -> None:
        if window_size < 0:
            raise ValueError("window_size must be non-negative.")
        self.embedder = embedder
        self.window_size = window_size
        self._doc_sentences: dict[str, list[Chunk]] = {}
        self._store = InMemoryVectorStore()
        self._bm25 = BM25Retriever()
        self._hybrid = HybridRetriever(
            dense_retriever=AdvancedDenseRetriever(
                embedder=self.embedder, vector_store=self._store
            ),
            sparse_retriever=self._bm25,
            default_strategy="rrf",
        )

    def index_documents(self, documents: Sequence[Document]) -> int:
        """Split documents into sentence chunks and index them."""
        if not documents:
            return 0
        all_sentences: list[Chunk] = []
        for doc in documents:
            parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(doc.text.strip()) if s.strip()]
            if not parts:
                continue
            doc_sents: list[Chunk] = []
            cursor = 0
            for idx, sent in enumerate(parts):
                start = doc.text.find(sent, cursor)
                if start == -1:
                    start = cursor
                end = start + len(sent)
                cursor = end
                meta = doc.metadata.to_dict()
                meta["doc_id"] = doc.doc_id
                meta["sentence_index"] = idx
                cid = Chunk.build_stable_id(
                    doc_id=doc.doc_id,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    text=sent,
                )
                chunk = Chunk(
                    text=sent,
                    chunk_id=cid,
                    doc_id=doc.doc_id,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    metadata=meta,
                )
                doc_sents.append(chunk)
                all_sentences.append(chunk)
            self._doc_sentences[doc.doc_id] = doc_sents

        if not all_sentences:
            return 0
        embeddings = self.embedder.embed_batch([c.text for c in all_sentences])
        self._store.add(all_sentences, embeddings)
        self._bm25.add_chunks(all_sentences)
        return len(all_sentences)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        window_size: int | None = None,
        strategy: str = "rrf",
        metadata_filter: FilterExpression | None = None,
    ) -> list[VectorSearchResult]:
        """Retrieve matching sentences and expand each to its surrounding sentence window."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        win = self.window_size if window_size is None else window_size
        if win < 0:
            raise ValueError("window_size must be non-negative.")
        if self._store.count() == 0:
            return []

        matches = self._hybrid.retrieve(
            query,
            strategy=strategy,
            top_k=max(top_k * 2, 4),
            metadata_filter=metadata_filter,
        )

        results: list[VectorSearchResult] = []
        seen_windows: set[tuple[str, int, int]] = set()
        for match in matches:
            doc_sents = self._doc_sentences.get(match.chunk.doc_id)
            if not doc_sents:
                continue
            s_idx = int(match.chunk.metadata.get("sentence_index", match.chunk.chunk_index))
            lo = max(0, s_idx - win)
            hi = min(len(doc_sents) - 1, s_idx + win)
            win_key = (match.chunk.doc_id, lo, hi)
            if win_key in seen_windows:
                continue
            seen_windows.add(win_key)

            window_chunks = doc_sents[lo : hi + 1]
            combined_text = " ".join(c.text for c in window_chunks)
            meta = dict(match.chunk.metadata)
            meta["expansion_method"] = "sentence_window"
            meta["window_start_idx"] = lo
            meta["window_end_idx"] = hi
            meta["center_chunk_id"] = match.chunk.chunk_id
            expanded_chunk = Chunk(
                text=combined_text,
                chunk_id=match.chunk.chunk_id,
                doc_id=match.chunk.doc_id,
                chunk_index=match.chunk.chunk_index,
                start_char=window_chunks[0].start_char,
                end_char=window_chunks[-1].end_char,
                metadata=meta,
            )
            results.append(
                VectorSearchResult(
                    chunk=expanded_chunk,
                    score=match.score,
                    metric=match.metric,
                    rank=len(results) + 1,
                    metadata=meta,
                )
            )
            if len(results) >= top_k:
                break
        return results
