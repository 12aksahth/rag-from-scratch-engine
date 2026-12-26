"""End-to-end Phase 1 Retrieval-Augmented Generation pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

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
from backend.retrieval.retriever import DenseRetriever, format_grounded_context
from backend.vector_store.base import VectorSearchResult, VectorStore
from backend.vector_store.in_memory import InMemoryVectorStore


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
        self.max_file_size_bytes = max_file_size_bytes

    def ingest_documents(self, documents: Sequence[Document]) -> list[Chunk]:
        """Chunk, embed, and store a sequence of pre-loaded Documents."""
        if not documents:
            raise ValueError("Cannot ingest an empty sequence of documents.")
        chunks = self.chunker.chunk_documents(documents)
        embeddings = self.embedder.embed_batch([c.text for c in chunks])
        self.vector_store.add(chunks, embeddings)
        return chunks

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
    ) -> RAGResponse:
        """Retrieve relevant chunks for `question` and generate a grounded answer."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        retrieved = self.retriever.retrieve(question, top_k=top_k, metric=metric)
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

    return RAGPipeline(
        chunker=chunker,
        embedder=embedder,
        vector_store=InMemoryVectorStore(),
        generator=generator,
        default_top_k=cfg.top_k,
        default_metric=cfg.similarity_metric,
        max_file_size_bytes=cfg.max_file_size_bytes,
    )
