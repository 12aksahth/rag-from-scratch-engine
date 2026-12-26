"""Reproducible Phase 4 benchmark suite comparing Phase 3 vs. Phase 4 configurations."""

from __future__ import annotations

from collections.abc import Sequence

from backend.chunking import FixedSizeChunker
from backend.embeddings.deterministic import DeterministicTestEmbedder
from backend.evaluation import (
    Phase4EvalCase,
    Phase4EvaluationRunner,
    SystemEvalOutput,
    SystemEvalSummary,
    build_phase4_eval_dataset,
)
from backend.generation.base import GenerationResult, LLMGenerator
from backend.grounding import EvidenceAttributor
from backend.orchestration import AdvancedRAGPipeline, Phase4RAGPipeline
from backend.reliability import AbstentionPolicy, VerificationLoop
from backend.vector_store.base import VectorSearchResult


class _GroundedMockGenerator(LLMGenerator):
    """Deterministic grounded generator for reproducible offline Phase 4 benchmarks."""

    @property
    def provider_name(self) -> str:
        return "deterministic-grounded-bench"

    @property
    def model_name(self) -> str:
        return "offline-bench-v1"

    @property
    def is_live_llm(self) -> bool:
        return False

    def generate(
        self,
        query: str,
        context: str,
        *,
        retrieved_results: Sequence[VectorSearchResult] = (),
    ) -> GenerationResult:
        if not retrieved_results:
            return GenerationResult(
                answer="No supporting evidence was provided.",
                provider=self.provider_name,
                model=self.model_name,
                is_live_llm=False,
            )
        top = retrieved_results[0]
        is_revision = "Revise your previous answer" in query
        if "[TEST_INVALID_CITE]" in query and not is_revision:
            return GenerationResult(
                answer=f"{top.chunk.text} [Source 99]",
                provider=self.provider_name,
                model=self.model_name,
                is_live_llm=False,
            )
        if "[TEST_UNSUPPORTED]" in query and not is_revision:
            return GenerationResult(
                answer="Aliens built quantum telemetry engines on Mars [Source 1].",
                provider=self.provider_name,
                model=self.model_name,
                is_live_llm=False,
            )
        return GenerationResult(
            answer=f"{top.chunk.text} [Source {top.rank}]",
            provider=self.provider_name,
            model=self.model_name,
            is_live_llm=False,
        )


def run_phase4_benchmarks(*, seed: int = 42, top_k: int = 3) -> list[SystemEvalSummary]:
    """Compare Phase 3 pipeline against Phase 4 basic, grounded, verified, and abstention configs."""
    ds = build_phase4_eval_dataset(seed=seed)
    embedder = DeterministicTestEmbedder(dimension=64, normalize=True)
    runner = Phase4EvaluationRunner()
    attributor = EvidenceAttributor()
    gen = _GroundedMockGenerator()

    # 1. Phase 3 baseline
    p3 = AdvancedRAGPipeline(
        embedder=embedder,
        chunker=FixedSizeChunker(chunk_size=1000, chunk_overlap=0),
        generator=gen,
        default_top_k=top_k,
    )
    p3.ingest_chunks(ds.chunks)

    def _run_p3(case: Phase4EvalCase) -> SystemEvalOutput:
        resp = p3.query(case.query, top_k=top_k, metadata_filter=case.metadata_filter)
        grounded = attributor.attribute(resp.answer, resp.context_package.selected_results)
        return SystemEvalOutput(
            answer=resp.answer,
            abstained=resp.abstained,
            grounded=grounded,
            contradiction_detected=len(resp.corrective_assessment.contradiction_indicators) > 0,
            faithfulness_heuristic=grounded.evidence_coverage,
        )

    # 2. Phase 4 basic (no abstention, 0 revisions)
    p4_basic = Phase4RAGPipeline(
        embedder=embedder,
        generator=gen,
        chunker=FixedSizeChunker(chunk_size=1000, chunk_overlap=0),
        verification_loop=VerificationLoop(
            generator=gen,
            abstention_policy=AbstentionPolicy(enabled=False),
            max_revisions=0,
        ),
        default_top_k=top_k,
    )
    p4_basic.ingest_chunks(ds.chunks)
    p4_basic.core.corrective_controller.abstain_on_insufficient = False

    # 3. Phase 4 grounded (0 revisions, abstention off)
    p4_grounded = Phase4RAGPipeline(
        embedder=embedder,
        generator=gen,
        chunker=FixedSizeChunker(chunk_size=1000, chunk_overlap=0),
        verification_loop=VerificationLoop(
            generator=gen,
            abstention_policy=AbstentionPolicy(enabled=False),
            max_revisions=0,
        ),
        default_top_k=top_k,
    )
    p4_grounded.ingest_chunks(ds.chunks)
    p4_grounded.core.corrective_controller.abstain_on_insufficient = False

    # 4. Phase 4 verified (max_revisions=2, abstention off)
    p4_verified = Phase4RAGPipeline(
        embedder=embedder,
        generator=gen,
        chunker=FixedSizeChunker(chunk_size=1000, chunk_overlap=0),
        verification_loop=VerificationLoop(
            generator=gen,
            abstention_policy=AbstentionPolicy(enabled=False),
            max_revisions=2,
        ),
        default_top_k=top_k,
    )
    p4_verified.ingest_chunks(ds.chunks)
    p4_verified.core.corrective_controller.abstain_on_insufficient = False

    # 5. Phase 4 abstention-enabled (full verification + abstention)
    p4_abstain = Phase4RAGPipeline(
        embedder=embedder,
        generator=gen,
        chunker=FixedSizeChunker(chunk_size=1000, chunk_overlap=0),
        verification_loop=VerificationLoop(
            generator=gen,
            abstention_policy=AbstentionPolicy(enabled=True, min_confidence_heuristic=0.35),
            max_revisions=2,
        ),
        default_top_k=top_k,
    )
    p4_abstain.ingest_chunks(ds.chunks)

    def _make_p4_fn(pipe: Phase4RAGPipeline):
        def _fn(case: Phase4EvalCase) -> SystemEvalOutput:
            resp = pipe.query(case.query, top_k=top_k, metadata_filter=case.metadata_filter)
            ver = resp.verification
            return SystemEvalOutput(
                answer=resp.answer,
                abstained=resp.abstained,
                grounded=ver.faithfulness.grounded_answer if ver else None,
                contradiction_detected=bool(ver and len(ver.contradictions) > 0),
                faithfulness_heuristic=ver.faithfulness.faithfulness_heuristic if ver else 0.0,
            )

        return _fn

    return [
        runner.evaluate_system("phase3_pipeline", ds, _run_p3),
        runner.evaluate_system("phase4_basic", ds, _make_p4_fn(p4_basic)),
        runner.evaluate_system("phase4_grounded", ds, _make_p4_fn(p4_grounded)),
        runner.evaluate_system("phase4_verified", ds, _make_p4_fn(p4_verified)),
        runner.evaluate_system("phase4_abstention", ds, _make_p4_fn(p4_abstain)),
    ]
