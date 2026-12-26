"""Phase 4 End-to-End Pipeline integrating Phases 1-3 with Security, Grounding, Verification, and Observability."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.app.pipeline import SourceReference
from backend.chunking.chunkers import BaseChunker
from backend.chunking.models import Chunk
from backend.context.packer import ContextPacker
from backend.embeddings.base import EmbeddingModel
from backend.generation.base import LLMGenerator
from backend.generation.models import ProviderPricing, TokenUsage
from backend.ingestion.models import Document
from backend.observability.tracing import PipelineTracer, PipelineTraceRecord
from backend.orchestration.pipeline import AdvancedRAGPipeline
from backend.reliability.abstention import ABSTENTION_MESSAGE, AbstentionPolicy
from backend.reliability.verification import VerificationLoop, VerificationResult
from backend.retrieval.filters import FilterExpression
from backend.retrieval.reranker import BaseReranker
from backend.security.injection_detection import wrap_untrusted_context
from backend.security.policy import SecurityAuditResult, SecurityPolicy
from backend.vector_store.base import VectorStore


@dataclass(frozen=True)
class Phase4RAGResponse:
    """Complete Phase 4 response with verification, security audit, and observability IDs."""

    query_id: str
    execution_id: str
    query: str
    answer: str
    verified: bool
    abstained: bool
    sources: list[SourceReference]
    verification: VerificationResult | None
    security_audit: SecurityAuditResult
    total_duration_ms: float
    retrieval_duration_ms: float
    generation_duration_ms: float
    verification_duration_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class Phase4RAGPipeline:
    """Integrates Phase 3 retrieval/context with Phase 4 security, verification, and observability."""

    def __init__(
        self,
        *,
        embedder: EmbeddingModel,
        generator: LLMGenerator | None = None,
        chunker: BaseChunker | None = None,
        vector_store: VectorStore | None = None,
        reranker: BaseReranker | None = None,
        security_policy: SecurityPolicy | None = None,
        verification_loop: VerificationLoop | None = None,
        abstention_policy: AbstentionPolicy | None = None,
        tracer: PipelineTracer | None = None,
        pricing: ProviderPricing | None = None,
        default_top_k: int = 5,
    ) -> None:
        self.core = AdvancedRAGPipeline(
            embedder=embedder,
            chunker=chunker,
            vector_store=vector_store,
            generator=generator,
            reranker=reranker,
            context_packer=ContextPacker(redundancy_threshold=0.95),
            default_top_k=default_top_k,
        )
        self.security_policy = security_policy if security_policy is not None else SecurityPolicy()
        self.verification_loop = (
            verification_loop
            if verification_loop is not None
            else VerificationLoop(
                generator=self.core.generator,
                abstention_policy=abstention_policy,
            )
        )
        self.tracer = tracer if tracer is not None else PipelineTracer(pricing=pricing)

    def ingest_chunks(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        return self.core.ingest_chunks(chunks)

    def ingest_documents(self, documents: Sequence[Document]) -> list[Chunk]:
        return self.core.ingest_documents(documents)

    def ingest_files(self, file_paths: Sequence[str | Path]) -> list[Chunk]:
        return self.core.ingest_files(file_paths)

    def ingest_directory(self, directory: str | Path, *, recursive: bool = False) -> list[Chunk]:
        return self.core.ingest_directory(directory, recursive=recursive)

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        max_tokens: int | None = None,
        metadata_filter: FilterExpression | None = None,
        use_hyde: bool = False,
        strategy_override: str | None = None,
    ) -> Phase4RAGResponse:
        """Execute full Phase 4 security -> retrieval -> sanitization -> verification -> observability."""
        t_start = time.perf_counter()
        query_id, execution_id = self.tracer.new_ids()

        # 1. Input validation & direct prompt injection check
        cleaned_q, input_inj, blocked_reason = self.security_policy.check_input(question)
        if blocked_reason is not None:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            audit = SecurityAuditResult(
                query_safe=False,
                input_injection_findings=list(input_inj),
                blocked_reason=blocked_reason,
            )
            self.tracer.emit(
                PipelineTraceRecord(
                    query_id=query_id,
                    execution_id=execution_id,
                    retrieval_duration_ms=0.0,
                    generation_duration_ms=0.0,
                    verification_duration_ms=0.0,
                    total_duration_ms=total_ms,
                    provider=self.core.generator.provider_name,
                    model=self.core.generator.model_name,
                    token_usage=TokenUsage(),
                    retry_count=0,
                    failure_stage="input_security",
                    citation_validity_rate=1.0,
                    abstained=True,
                )
            )
            return Phase4RAGResponse(
                query_id=query_id,
                execution_id=execution_id,
                query=question,
                answer=ABSTENTION_MESSAGE,
                verified=False,
                abstained=True,
                sources=[],
                verification=None,
                security_audit=audit,
                total_duration_ms=total_ms,
                retrieval_duration_ms=0.0,
                generation_duration_ms=0.0,
                verification_duration_ms=0.0,
                metadata={"blocked_reason": blocked_reason},
            )

        # 2. Retrieval + Phase 3 intelligence + untrusted context sanitization/packing
        t_ret = time.perf_counter()
        p3_resp = self.core.query(
            cleaned_q,
            top_k=top_k,
            max_tokens=max_tokens,
            metadata_filter=metadata_filter,
            use_hyde=use_hyde,
            strategy_override=strategy_override,
        )
        ret_ms = (time.perf_counter() - t_ret) * 1000.0

        selected_results = p3_resp.context_package.selected_results
        doc_inj = []
        for r in selected_results:
            doc_inj.extend(self.security_policy.injection_detector.scan(r.chunk.text))

        # Abstain early if Phase 3 retrieval found zero relevant query coverage and abstention is enabled
        if self.verification_loop.abstention_policy.enabled and (
            p3_resp.abstained or p3_resp.corrective_assessment.coverage_heuristic == 0.0
        ):
            total_ms = (time.perf_counter() - t_start) * 1000.0
            audit = self.security_policy.audit_output(
                ABSTENTION_MESSAGE,
                retrieved_results=selected_results,
                input_injections=input_inj,
                doc_injections=doc_inj,
            )
            self.tracer.emit(
                PipelineTraceRecord(
                    query_id=query_id,
                    execution_id=execution_id,
                    retrieval_duration_ms=ret_ms,
                    generation_duration_ms=0.0,
                    verification_duration_ms=0.0,
                    total_duration_ms=total_ms,
                    provider=self.core.generator.provider_name,
                    model=self.core.generator.model_name,
                    token_usage=TokenUsage(),
                    retry_count=0,
                    failure_stage=None,
                    citation_validity_rate=1.0,
                    abstained=True,
                )
            )
            return Phase4RAGResponse(
                query_id=query_id,
                execution_id=execution_id,
                query=question,
                answer=ABSTENTION_MESSAGE,
                verified=False,
                abstained=True,
                sources=p3_resp.sources,
                verification=None,
                security_audit=audit,
                total_duration_ms=total_ms,
                retrieval_duration_ms=ret_ms,
                generation_duration_ms=0.0,
                verification_duration_ms=0.0,
                metadata={"abstention_reason": "insufficient_retrieval_coverage"},
            )

        delimited_context = wrap_untrusted_context(p3_resp.context_package.formatted_context)

        # 3. Grounded generation + verification loop (draft -> claims -> citations -> revision/abstention)
        t_ver = time.perf_counter()
        ver_res = self.verification_loop.run(cleaned_q, delimited_context, selected_results)
        ver_ms = (time.perf_counter() - t_ver) * 1000.0

        # 4. Output validation & secret/PII audit
        audit = self.security_policy.audit_output(
            ver_res.final_answer,
            retrieved_results=selected_results,
            input_injections=input_inj,
            doc_injections=doc_inj,
        )
        final_answer = (
            audit.output_validation.sanitized_output
            if audit.output_validation is not None
            else ver_res.final_answer
        )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        cit_rate = (
            audit.output_validation.citation_report.citation_validity_rate
            if (audit.output_validation and audit.output_validation.citation_report)
            else 1.0
        )

        self.tracer.emit(
            PipelineTraceRecord(
                query_id=query_id,
                execution_id=execution_id,
                retrieval_duration_ms=ret_ms,
                generation_duration_ms=ver_ms,
                verification_duration_ms=ver_ms,
                total_duration_ms=total_ms,
                provider=ver_res.provider,
                model=ver_res.model,
                token_usage=TokenUsage(),
                retry_count=ver_res.revision_count,
                failure_stage=None,
                citation_validity_rate=cit_rate,
                abstained=ver_res.abstained,
                metrics={
                    "faithfulness_heuristic": round(ver_res.faithfulness.faithfulness_heuristic, 4),
                    "contradictions": len(ver_res.contradictions),
                },
            )
        )

        return Phase4RAGResponse(
            query_id=query_id,
            execution_id=execution_id,
            query=question,
            answer=final_answer,
            verified=ver_res.verified,
            abstained=ver_res.abstained,
            sources=p3_resp.sources,
            verification=ver_res,
            security_audit=audit,
            total_duration_ms=total_ms,
            retrieval_duration_ms=ret_ms,
            generation_duration_ms=ver_ms,
            verification_duration_ms=ver_ms,
            metadata={"phase3_trace_steps": len(p3_resp.trace)},
        )
