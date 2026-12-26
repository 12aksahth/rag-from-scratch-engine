"""End-to-end Phase 1 Retrieval-Augmented Generation pipeline."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from backend.chunking.chunkers import BaseChunker, create_chunker
from backend.chunking.models import Chunk
from backend.config.settings import RAGSettings, load_settings
from backend.embeddings.base import EmbeddingModel
from backend.embeddings.deterministic import DeterministicTestEmbedder
from backend.embeddings.sentence_transformers import SentenceTransformerEmbedder
from backend.generation.base import GenerationResult, LLMGenerator
from backend.generation.deterministic import DeterministicDevGenerator
from backend.generation.openai_compatible import OpenAICompatibleGenerator
from backend.ingestion.loaders import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    load_directory,
    load_document,
)
from backend.ingestion.models import Document
from backend.retrieval.bm25 import BM25Retriever
from backend.retrieval.dense import AdvancedDenseRetriever
from backend.retrieval.filters import FilterExpression
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.reranker import BaseReranker, ScoreReranker, WeightedFeatureReranker
from backend.retrieval.retriever import DenseRetriever, format_grounded_context
from backend.vector_store.base import VectorSearchResult, VectorStore
from backend.vector_store.in_memory import InMemoryVectorStore
from backend.vector_store.persistent import PersistentVectorStore


@dataclass(frozen=True)
class SourceReference:
    """Traceable citation metadata for a retrieved chunk."""

    rank: int
    chunk_id: str
    doc_id: str
    filename: str
    source_path: str
    file_type: str
    score: float
    metric: str
    page_number: int | None = None
    chunk_index: int | None = None


@dataclass(frozen=True)
class RAGResponse:
    """Complete output of a Phase 1 RAG pipeline query."""

    query: str
    answer: str
    sources: list[SourceReference]
    retrieved_chunks: list[VectorSearchResult]
    context: str
    generation: GenerationResult
    metadata: dict[str, object] = field(default_factory=dict)


class RAGPipeline:
    """Orchestrates document ingestion, chunking, embedding, retrieval, and generation."""

    def __init__(
        self,
        *,
        chunker: BaseChunker,
        embedder: EmbeddingModel,
        vector_store: VectorStore | None = None,
        generator: LLMGenerator | None = None,
        default_top_k: int = 3,
        default_metric: str = "cosine",
        default_strategy: str = "dense",
        reranker: BaseReranker | None = None,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
        rrf_k: int = 60,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> None:
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store if vector_store is not None else InMemoryVectorStore()
        self.generator = generator if generator is not None else DeterministicDevGenerator()
        self.retriever = DenseRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            default_top_k=default_top_k,
            default_metric=default_metric,
        )
        self.dense_retriever = AdvancedDenseRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            default_top_k=default_top_k,
            default_metric=default_metric,
        )
        self.bm25_retriever = BM25Retriever(k1=bm25_k1, b=bm25_b)
        existing = self.vector_store.list_records()
        if existing:
            self.bm25_retriever.add_chunks([rec.chunk for rec in existing])

        self.hybrid_retriever = HybridRetriever(
            dense_retriever=self.dense_retriever,
            sparse_retriever=self.bm25_retriever,
            default_strategy=default_strategy,
            default_top_k=default_top_k,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
            rrf_k=rrf_k,
        )
        self.default_strategy = default_strategy
        self.reranker = reranker
        self.max_file_size_bytes = max_file_size_bytes

    def ingest_documents(self, documents: Sequence[Document]) -> list[Chunk]:
        """Chunk, embed, and store a sequence of pre-loaded Documents.

        Note: VectorStore and BM25Retriever are updated sequentially. If BM25
        indexing fails after VectorStore was modified, the pipeline rolls back
        newly added chunk IDs and restores prior snapshots of updated chunk IDs
        before raising RuntimeError.
        """
        if not documents:
            raise ValueError("Cannot ingest an empty sequence of documents.")
        chunks = self.chunker.chunk_documents(documents)
        embeddings = self.embedder.embed_batch([c.text for c in chunks])

        prior_records = []
        seen_cids: set[str] = set()
        for c in chunks:
            if c.chunk_id in seen_cids:
                continue
            seen_cids.add(c.chunk_id)
            rec = self.vector_store.get(c.chunk_id)
            if rec is not None:
                prior_records.append(rec)

        prior_ids = {rec.record_id for rec in prior_records}
        new_ids = [c.chunk_id for c in chunks if c.chunk_id not in prior_ids]

        self.vector_store.add(chunks, embeddings)
        try:
            self.bm25_retriever.add_chunks(chunks)
        except Exception as exc:
            if new_ids:
                with contextlib.suppress(Exception):
                    self.vector_store.delete(new_ids)
            if prior_records:
                with contextlib.suppress(Exception):
                    self.vector_store.add(
                        [r.chunk for r in prior_records],
                        np.vstack([r.embedding for r in prior_records]).astype(np.float32),
                    )
            raise RuntimeError(
                f"Failed to index chunks into BM25Retriever after VectorStore update: {exc}"
            ) from exc
        return chunks

    def delete_chunks(self, chunk_ids: Sequence[str]) -> dict[str, int]:
        """Delete chunks from both VectorStore and BM25Retriever, verifying consistency."""
        if not chunk_ids:
            return {"vector_store_deleted": 0, "bm25_deleted": 0}
        vs_deleted = self.vector_store.delete(chunk_ids)
        bm25_deleted = self.bm25_retriever.delete_chunks(chunk_ids)
        if vs_deleted != bm25_deleted:
            raise RuntimeError(
                f"Index inconsistency during deletion: vector_store deleted {vs_deleted}, "
                f"bm25_retriever deleted {bm25_deleted}."
            )
        return {"vector_store_deleted": vs_deleted, "bm25_deleted": bm25_deleted}

    def ingest_files(self, file_paths: Sequence[str | Path]) -> list[Chunk]:
        """Load, chunk, embed, and store one or more supported files."""
        if not file_paths:
            raise ValueError("Cannot ingest an empty sequence of file paths.")
        docs: list[Document] = []
        for path in file_paths:
            docs.extend(load_document(path, max_file_size_bytes=self.max_file_size_bytes))
        return self.ingest_documents(docs)

    def ingest_directory(
        self,
        directory: str | Path,
        *,
        recursive: bool = False,
    ) -> list[Chunk]:
        """Load, chunk, embed, and store all supported files in a directory."""
        docs = load_directory(
            directory,
            recursive=recursive,
            max_file_size_bytes=self.max_file_size_bytes,
        )
        return self.ingest_documents(docs)

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        metric: str | None = None,
        strategy: str | None = None,
        metadata_filter: FilterExpression | None = None,
        reranker: BaseReranker | None = None,
    ) -> RAGResponse:
        """Retrieve relevant chunks for `question` and generate a grounded answer."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        selected_strategy = (
            (strategy if strategy is not None else self.default_strategy).strip().lower()
        )
        active_reranker = reranker if reranker is not None else self.reranker

        retrieved = self.hybrid_retriever.retrieve(
            question,
            strategy=selected_strategy,
            top_k=top_k,
            dense_metric=metric,
            metadata_filter=metadata_filter,
        )
        if active_reranker is not None and retrieved:
            reranked = active_reranker.rerank(question, retrieved, top_n=top_k)
            retrieved = [r.to_vector_search_result() for r in reranked]

        context = format_grounded_context(retrieved)
        generation = self.generator.generate(
            question,
            context,
            retrieved_results=retrieved,
        )
        sources = [
            SourceReference(
                rank=item.rank,
                chunk_id=item.chunk.chunk_id,
                doc_id=item.chunk.doc_id,
                filename=str(item.chunk.metadata.get("filename", "unknown")),
                source_path=str(item.chunk.metadata.get("source_path", "")),
                file_type=str(item.chunk.metadata.get("file_type", "unknown")),
                score=item.score,
                metric=item.metric,
                page_number=item.chunk.metadata.get("page_number"),
                chunk_index=item.chunk.metadata.get("chunk_index"),
            )
            for item in retrieved
        ]
        return RAGResponse(
            query=question,
            answer=generation.answer,
            sources=sources,
            retrieved_chunks=retrieved,
            context=context,
            generation=generation,
            metadata={
                "embedder_model": self.embedder.model_name,
                "embedder_is_semantic": self.embedder.is_semantic,
                "total_indexed_chunks": self.vector_store.count(),
            },
        )


def build_pipeline_from_settings(settings: RAGSettings | None = None) -> RAGPipeline:
    """Construct a RAGPipeline from validated RAGSettings."""
    cfg = settings if settings is not None else load_settings()

    chunker = create_chunker(
        cfg.chunk_strategy,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )

    if cfg.embedding_provider == "deterministic":
        embedder: EmbeddingModel = DeterministicTestEmbedder(normalize=cfg.embedding_normalize)
    else:
        embedder = SentenceTransformerEmbedder(
            model_name=cfg.embedding_model,
            normalize=cfg.embedding_normalize,
        )

    if cfg.llm_provider == "openai-compatible" and cfg.llm_api_key:
        generator: LLMGenerator = OpenAICompatibleGenerator(
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url,
            model=cfg.llm_model,
            temperature=cfg.llm_temperature,
            max_tokens=cfg.llm_max_tokens,
        )
    else:
        generator = DeterministicDevGenerator()

    vector_store: VectorStore
    if cfg.use_persistent_store:
        store_dir = cfg.vector_store_dir or ".rag_vector_store"
        vector_store = PersistentVectorStore(store_dir)
    else:
        vector_store = InMemoryVectorStore()

    reranker: BaseReranker | None = None
    if cfg.rerank_strategy == "score":
        reranker = ScoreReranker()
    elif cfg.rerank_strategy == "weighted":
        reranker = WeightedFeatureReranker()

    return RAGPipeline(
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
        generator=generator,
        default_top_k=cfg.top_k,
        default_metric=cfg.similarity_metric,
        default_strategy=cfg.retrieval_strategy,
        reranker=reranker,
        bm25_k1=cfg.bm25_k1,
        bm25_b=cfg.bm25_b,
        dense_weight=cfg.dense_weight,
        sparse_weight=cfg.sparse_weight,
        rrf_k=cfg.rrf_k,
        max_file_size_bytes=cfg.max_file_size_bytes,
    )
