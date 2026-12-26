"""Parent-child hierarchical retrieval preserving provenance."""

from __future__ import annotations

from collections.abc import Sequence

from backend.chunking.chunkers import BaseChunker, RecursiveCharacterChunker
from backend.chunking.models import Chunk
from backend.embeddings.base import EmbeddingModel
from backend.ingestion.models import Document
from backend.retrieval.bm25 import BM25Retriever
from backend.retrieval.dense import AdvancedDenseRetriever
from backend.retrieval.filters import FilterExpression
from backend.retrieval.hybrid import HybridRetriever
from backend.vector_store.base import VectorSearchResult
from backend.vector_store.in_memory import InMemoryVectorStore


class ParentChildRetriever:
    """Indexes small child chunks for precision and returns deduplicated parent chunks."""

    def __init__(
        self,
        *,
        embedder: EmbeddingModel,
        parent_chunker: BaseChunker | None = None,
        child_chunker: BaseChunker | None = None,
    ) -> None:
        self.embedder = embedder
        self.parent_chunker = (
            parent_chunker
            if parent_chunker is not None
            else RecursiveCharacterChunker(chunk_size=600, chunk_overlap=60)
        )
        self.child_chunker = (
            child_chunker
            if child_chunker is not None
            else RecursiveCharacterChunker(chunk_size=180, chunk_overlap=30)
        )
        self._parents: dict[str, Chunk] = {}
        self._child_to_parent: dict[str, str] = {}
        self._store = InMemoryVectorStore()
        self._bm25 = BM25Retriever()
        self._hybrid = HybridRetriever(
            dense_retriever=AdvancedDenseRetriever(
                embedder=self.embedder, vector_store=self._store
            ),
            sparse_retriever=self._bm25,
            default_strategy="rrf",
        )

    @property
    def parent_count(self) -> int:
        return len(self._parents)

    @property
    def child_count(self) -> int:
        return self._store.count()

    def index_documents(self, documents: Sequence[Document]) -> tuple[int, int]:
        """Chunk documents into parent and child chunks and index children."""
        if not documents:
            return (0, 0)
        parent_chunks = self.parent_chunker.chunk_documents(documents)
        return self.index_parent_chunks(parent_chunks)

    def index_parent_chunks(self, parent_chunks: Sequence[Chunk]) -> tuple[int, int]:
        """Split pre-built parent chunks into child chunks and index them."""
        if not parent_chunks:
            return (0, 0)
        all_children: list[Chunk] = []
        for parent in parent_chunks:
            self._parents[parent.chunk_id] = parent
            spans = self.child_chunker.split_text(parent.text)
            if not spans:
                spans = [(parent.text, 0, len(parent.text))]
            for idx, (text, start, end) in enumerate(spans):
                child_id = Chunk.build_stable_id(
                    doc_id=parent.doc_id,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    text=f"{parent.chunk_id}|{text}",
                )
                meta = dict(parent.metadata)
                meta["parent_chunk_id"] = parent.chunk_id
                meta["child_index"] = idx
                child = Chunk(
                    text=text,
                    chunk_id=child_id,
                    doc_id=parent.doc_id,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    metadata=meta,
                )
                self._child_to_parent[child_id] = parent.chunk_id
                all_children.append(child)

        embeddings = self.embedder.embed_batch([c.text for c in all_children])
        self._store.add(all_children, embeddings)
        self._bm25.add_chunks(all_children)
        return (len(parent_chunks), len(all_children))

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        strategy: str = "rrf",
        metadata_filter: FilterExpression | None = None,
    ) -> list[VectorSearchResult]:
        """Retrieve child chunks and expand to deduplicated parent chunks."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if self._store.count() == 0:
            return []

        child_results = self._hybrid.retrieve(
            query,
            strategy=strategy,
            top_k=max(top_k * 3, 6),
            metadata_filter=metadata_filter,
        )

        expanded: list[VectorSearchResult] = []
        seen_parents: set[str] = set()
        for child_res in child_results:
            parent_id = self._child_to_parent.get(child_res.chunk.chunk_id)
            if not parent_id or parent_id in seen_parents:
                continue
            parent = self._parents.get(parent_id)
            if parent is None:
                continue
            seen_parents.add(parent_id)
            meta = dict(parent.metadata)
            meta["expansion_method"] = "parent_child"
            meta["matched_child_id"] = child_res.chunk.chunk_id
            meta["matched_child_score"] = child_res.score
            expanded.append(
                VectorSearchResult(
                    chunk=parent,
                    score=child_res.score,
                    metric=child_res.metric,
                    rank=len(expanded) + 1,
                    metadata=meta,
                )
            )
            if len(expanded) >= top_k:
                break
        return expanded
