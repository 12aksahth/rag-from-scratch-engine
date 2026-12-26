"""Coherent Phase 3 AdvancedRAGPipeline integrating intelligence, retrieval, context, KG, and CRAG."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from backend.app.pipeline import SourceReference
from backend.chunking.chunkers import BaseChunker, RecursiveCharacterChunker
from backend.chunking.models import Chunk
from backend.context.packer import ContextPacker
from backend.embeddings.base import EmbeddingModel
from backend.generation.base import LLMGenerator
from backend.generation.deterministic import DeterministicDevGenerator
from backend.ingestion.loaders import DEFAULT_MAX_FILE_SIZE_BYTES, load_directory, load_document
from backend.ingestion.models import Document
from backend.intelligence.analyzer import QueryAnalyzer
from backend.intelligence.decomposer import QueryDecomposer
from backend.intelligence.hyde import DeterministicHyDEGenerator, HyDEGenerator
from backend.intelligence.rewriter import QueryRewriter
from backend.intelligence.router import QueryRouter
from backend.knowledge_graph.graph import KnowledgeGraph
from backend.orchestration.corrective import CorrectiveRAGController
from backend.orchestration.models import (
    AdvancedRAGResponse,
    AnswerabilityStatus,
    ExecutionTraceStep,
)
from backend.orchestration.multi_hop import MultiHopRetriever
from backend.retrieval.advanced.adaptive import AdaptiveRetriever, deduplicate_results
from backend.retrieval.advanced.multi_query import MultiQueryRetriever
from backend.retrieval.bm25 import BM25Retriever
from backend.retrieval.dense import AdvancedDenseRetriever
from backend.retrieval.filters import FilterExpression
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.reranker import BaseReranker
from backend.vector_store.base import VectorSearchResult, VectorStore
from backend.vector_store.in_memory import InMemoryVectorStore


class AdvancedRAGPipeline:
    """End-to-end Phase 3 Advanced RAG Intelligence Engine."""

    def __init__(
        self,
        *,
        embedder: EmbeddingModel,
        chunker: BaseChunker | None = None,
        vector_store: VectorStore | None = None,
        generator: LLMGenerator | None = None,
        reranker: BaseReranker | None = None,
        hyde_generator: HyDEGenerator | None = None,
        knowledge_graph: KnowledgeGraph | None = None,
        context_packer: ContextPacker | None = None,
        corrective_controller: CorrectiveRAGController | None = None,
        default_top_k: int = 5,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> None:
        self.embedder = embedder
        self.chunker = chunker if chunker is not None else RecursiveCharacterChunker()
        self.vector_store = vector_store if vector_store is not None else InMemoryVectorStore()
        self.generator = generator if generator is not None else DeterministicDevGenerator()
        self.reranker = reranker
        self.hyde_generator = (
            hyde_generator if hyde_generator is not None else DeterministicHyDEGenerator()
        )
        self.knowledge_graph = knowledge_graph if knowledge_graph is not None else KnowledgeGraph()
        self.context_packer = context_packer if context_packer is not None else ContextPacker()
        self.corrective_controller = (
            corrective_controller
            if corrective_controller is not None
            else CorrectiveRAGController()
        )
        self.max_file_size_bytes = max_file_size_bytes

        self.analyzer = QueryAnalyzer()
        self.rewriter = QueryRewriter()
        self.decomposer = QueryDecomposer()
        self.router = QueryRouter()

        self.dense_retriever = AdvancedDenseRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            default_top_k=default_top_k,
        )
        self.bm25_retriever = BM25Retriever()
        existing = self.vector_store.list_records()
        if existing:
            chunks = [r.chunk for r in existing]
            self.bm25_retriever.add_chunks(chunks)
            self.knowledge_graph.index_chunks(chunks)

        self.hybrid_retriever = HybridRetriever(
            dense_retriever=self.dense_retriever,
            sparse_retriever=self.bm25_retriever,
            default_strategy="rrf",
            default_top_k=default_top_k,
        )
        self.multi_query_retriever = MultiQueryRetriever(self.hybrid_retriever)
        self.adaptive_retriever = AdaptiveRetriever(self.hybrid_retriever, base_top_k=default_top_k)
        self.multi_hop_retriever = MultiHopRetriever(
            self.hybrid_retriever, decomposer=self.decomposer
        )

    def ingest_chunks(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        """Embed and index pre-built Chunks across VectorStore, BM25, and KnowledgeGraph."""
        if not chunks:
            raise ValueError("Cannot ingest an empty sequence of chunks.")
        chunk_list = list(chunks)
        embeddings = self.embedder.embed_batch([c.text for c in chunk_list])
        self.vector_store.add(chunk_list, embeddings)
        self.bm25_retriever.add_chunks(chunk_list)
        self.knowledge_graph.index_chunks(chunk_list)
        return chunk_list

    def ingest_documents(self, documents: Sequence[Document]) -> list[Chunk]:
        """Chunk, embed, and index documents across VectorStore, BM25, and KnowledgeGraph."""
        if not documents:
            raise ValueError("Cannot ingest an empty sequence of documents.")
        chunks = self.chunker.chunk_documents(documents)
        return self.ingest_chunks(chunks)

    def ingest_files(self, file_paths: Sequence[str | Path]) -> list[Chunk]:
        """Load and ingest files into all Phase 3 indexes."""
        if not file_paths:
            raise ValueError("Cannot ingest an empty sequence of file paths.")
        docs: list[Document] = []
        for path in file_paths:
            docs.extend(load_document(path, max_file_size_bytes=self.max_file_size_bytes))
        return self.ingest_documents(docs)

    def ingest_directory(self, directory: str | Path, *, recursive: bool = False) -> list[Chunk]:
        """Load and ingest all supported files in a directory."""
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
        max_tokens: int | None = None,
        metadata_filter: FilterExpression | None = None,
        use_hyde: bool = False,
        strategy_override: str | None = None,
    ) -> AdvancedRAGResponse:
        """Execute the full Phase 3 intelligence, retrieval, context, CRAG, and generation flow."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        t_pipeline = time.perf_counter()
        trace: list[ExecutionTraceStep] = []

        # 1. Query Analysis
        t0 = time.perf_counter()
        analysis = self.analyzer.analyze(question)
        trace.append(
            ExecutionTraceStep(
                stage="query_analysis",
                status="ok",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                details={
                    "intent": analysis.intent.value,
                    "complexity": analysis.complexity.value,
                    "is_ambiguous": analysis.is_ambiguous,
                },
            )
        )

        # 2. Query Rewriting & Decomposition
        t0 = time.perf_counter()
        rewrite_res = self.rewriter.rewrite(question)
        decomp_res = self.decomposer.decompose(question)
        trace.append(
            ExecutionTraceStep(
                stage="rewrite_and_decompose",
                status="ok",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                details={
                    "rewrites": len(rewrite_res.rewrites),
                    "subquestions": len(decomp_res.subquestions),
                },
            )
        )

        # 3. Routing
        t0 = time.perf_counter()
        routing = self.router.route(analysis)
        selected_strategy = strategy_override or routing.selected_strategy
        trace.append(
            ExecutionTraceStep(
                stage="routing",
                status="ok",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                details={
                    "selected_strategy": selected_strategy,
                    "fallback_strategy": routing.fallback_strategy,
                },
            )
        )

        # 4. Retrieval (multi_hop / graph / multi_query / adaptive)
        t0 = time.perf_counter()
        target_k = top_k if top_k is not None else self.adaptive_retriever.select_top_k(analysis)
        contradictions: list[str] = []

        def _execute_strategy(q_text: str, strat: str) -> list[VectorSearchResult]:
            if strat == "multi_hop":
                mh = self.multi_hop_retriever.retrieve(
                    q_text,
                    decomposition=decomp_res,
                    final_top_k=target_k,
                    metadata_filter=metadata_filter,
                )
                return mh.merged_results
            if strat == "graph":
                kg_results: list[VectorSearchResult] = []
                try:
                    kg_res = self.knowledge_graph.retrieve(q_text, top_k=target_k)
                    kg_results = kg_res.retrieved_results
                    for f1, f2 in kg_res.conflicting_relations:
                        contradictions.append(
                            f"Graph conflict: {f1.subject} {f1.predicate} ({f1.obj} vs {f2.obj})"
                        )
                except Exception as exc:
                    contradictions.append(f"Graph fallback triggered: {exc}")
                hybrid_res = self.hybrid_retriever.retrieve(
                    q_text, strategy="rrf", top_k=target_k, metadata_filter=metadata_filter
                )
                return deduplicate_results([*kg_results, *hybrid_res])[:target_k]
            if use_hyde:
                hyde = self.hyde_generator.generate_hypothetical(q_text)
                queries = [*rewrite_res.rewrites, hyde.hypothetical_text]
                return self.multi_query_retriever.retrieve(
                    queries, top_k=target_k, metadata_filter=metadata_filter
                )
            if len(rewrite_res.rewrites) > 1:
                return self.multi_query_retriever.retrieve(
                    rewrite_res.rewrites,
                    top_k=target_k,
                    strategy=strat
                    if strat in {"dense", "sparse", "hybrid_weighted", "rrf"}
                    else "rrf",
                    metadata_filter=metadata_filter,
                )
            return self.adaptive_retriever.retrieve(
                q_text,
                analysis=analysis,
                strategy=strat if strat in {"dense", "sparse", "hybrid_weighted", "rrf"} else "rrf",
                top_k=target_k,
                metadata_filter=metadata_filter,
            )

        candidates = _execute_strategy(analysis.normalized_query, selected_strategy)
        retrieval_details: dict[str, object] = {
            "candidates_retrieved": len(candidates),
            "strategy": selected_strategy,
        }
        if self.reranker is not None and candidates:
            try:
                candidates = [
                    r.to_vector_search_result()
                    for r in self.reranker.rerank(question, candidates, top_n=target_k)
                ]
            except Exception as exc:
                retrieval_details["reranker_fallback"] = str(exc)

        trace.append(
            ExecutionTraceStep(
                stage="retrieval",
                status="ok",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                details=retrieval_details,
            )
        )

        # 5. Corrective RAG Sufficiency Check & Bounded Retry
        t0 = time.perf_counter()
        final_candidates, assessment, corrective_actions = (
            self.corrective_controller.run_with_correction(
                query=question,
                analysis=analysis,
                initial_results=candidates,
                fallback_strategy=routing.fallback_strategy,
                retrieve_fn=_execute_strategy,
                contradictions=contradictions,
            )
        )
        trace.append(
            ExecutionTraceStep(
                stage="corrective_rag",
                status="ok",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                details={
                    "is_sufficient": assessment.is_sufficient,
                    "answerability": assessment.answerability.value,
                    "retries": len(corrective_actions),
                },
            )
        )

        # 6. Context Compression, MMR, and Token-Budget Packing
        t0 = time.perf_counter()
        context_pkg = self.context_packer.pack(
            question,
            final_candidates,
            max_tokens=max_tokens,
            top_k=target_k,
        )
        trace.append(
            ExecutionTraceStep(
                stage="context_engineering",
                status="ok",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                details={
                    "selected_chunks": len(context_pkg.selected_results),
                    "tokens_used": context_pkg.total_tokens_used,
                    "stripped_injections": context_pkg.stripped_injection_lines,
                },
            )
        )

        # 7. Abstention or Grounded Generation
        t0 = time.perf_counter()
        should_abstain = (
            self.corrective_controller.abstain_on_insufficient
            and assessment.answerability == AnswerabilityStatus.INSUFFICIENT_EVIDENCE
            and len(context_pkg.selected_results) == 0
        ) or (len(context_pkg.selected_results) == 0)

        if should_abstain:
            answerability = AnswerabilityStatus.ABSTAINED
            answer = (
                "Abstaining: insufficient grounded evidence was retrieved in the knowledge base "
                f"to answer {question.strip()!r}."
            )
            generation_res = None
            abstained = True
        else:
            answerability = assessment.answerability
            generation_res = self.generator.generate(
                question,
                context_pkg.formatted_context,
                retrieved_results=context_pkg.selected_results,
            )
            answer = generation_res.answer
            abstained = False

        trace.append(
            ExecutionTraceStep(
                stage="generation_or_abstention",
                status="abstained" if abstained else "ok",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                details={"abstained": abstained, "answerability": answerability.value},
            )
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
            for item in context_pkg.selected_results
        ]

        return AdvancedRAGResponse(
            query=question,
            answer=answer,
            answerability=answerability,
            abstained=abstained,
            sources=sources,
            context_package=context_pkg,
            query_analysis=analysis,
            rewrite_result=rewrite_res,
            decomposition=decomp_res,
            routing_decision=routing,
            corrective_assessment=assessment,
            corrective_actions=corrective_actions,
            trace=trace,
            generation=generation_res,
            total_duration_ms=(time.perf_counter() - t_pipeline) * 1000.0,
            metadata={
                "embedder_model": self.embedder.model_name,
                "total_indexed_chunks": self.vector_store.count(),
                "kg_entities": self.knowledge_graph.entity_count,
                "kg_relations": self.knowledge_graph.relation_count,
            },
        )
