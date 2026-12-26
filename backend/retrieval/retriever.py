"""Dense retriever and grounded context formatting."""

from __future__ import annotations

from collections.abc import Sequence

from backend.embeddings.base import EmbeddingModel
from backend.vector_store.base import VectorSearchResult, VectorStore


def format_grounded_context(results: Sequence[VectorSearchResult]) -> str:
    """Format retrieved chunks into a traceable, citation-tagged context block."""
    if not results:
        return ""

    sections: list[str] = []
    for item in results:
        meta = item.chunk.metadata
        filename = meta.get("filename", "unknown")
        page = meta.get("page_number")
        page_label = f", page {page}" if page is not None else ""
        header = (
            f"[Source {item.rank} | {filename}{page_label} | "
            f"chunk={item.chunk.chunk_id} | {item.metric}={item.score:.4f}]"
        )
        sections.append(f"{header}\n{item.chunk.text}")
    return "\n\n".join(sections)


class DenseRetriever:
    """Phase 1 dense vector retriever."""

    def __init__(
        self,
        embedder: EmbeddingModel,
        vector_store: VectorStore,
        *,
        default_top_k: int = 3,
        default_metric: str = "cosine",
    ) -> None:
        if default_top_k <= 0:
            raise ValueError("default_top_k must be a positive integer.")
        self.embedder = embedder
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.default_metric = default_metric

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        metric: str | None = None,
    ) -> list[VectorSearchResult]:
        """Embed a user query and return the top-K matching chunks."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        k = top_k if top_k is not None else self.default_top_k
        selected_metric = metric if metric is not None else self.default_metric
        query_vec = self.embedder.embed_text(query)
        return self.vector_store.search(query_vec, top_k=k, metric=selected_metric)
