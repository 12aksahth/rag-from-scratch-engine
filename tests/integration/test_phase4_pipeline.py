"""End-to-end integration tests for Phase4RAGPipeline."""

from __future__ import annotations

from backend.embeddings.deterministic import DeterministicTestEmbedder
from backend.evaluation import build_phase4_eval_dataset
from backend.generation.base import GenerationResult, LLMGenerator
from backend.observability import InMemoryEventRecorder, PipelineTracer
from backend.orchestration import Phase4RAGPipeline
from backend.reliability import ABSTENTION_MESSAGE


class _MockGroundedGen(LLMGenerator):
    @property
    def provider_name(self) -> str:
        return "mock-grounded"

    @property
    def model_name(self) -> str:
        return "mock-v1"

    @property
    def is_live_llm(self) -> bool:
        return False

    def generate(self, query: str, context: str, *, retrieved_results=()) -> GenerationResult:
        if not retrieved_results:
            return GenerationResult(
                answer="No evidence.", provider="mock", model="m1", is_live_llm=False
            )
        top = retrieved_results[0]
        return GenerationResult(
            answer=f"{top.chunk.text} [Source {top.rank}]",
            provider=self.provider_name,
            model=self.model_name,
            is_live_llm=False,
        )


def test_phase4_pipeline_grounded_abstention_contradiction_and_trace() -> None:
    ds = build_phase4_eval_dataset()
    recorder = InMemoryEventRecorder()
    pipeline = Phase4RAGPipeline(
        embedder=DeterministicTestEmbedder(dimension=64),
        generator=_MockGroundedGen(),
        tracer=PipelineTracer(recorder=recorder),
    )
    pipeline.ingest_chunks(ds.chunks)

    # 1. Answerable query with grounded citation
    resp = pipeline.query("How does Okapi BM25 score documents?")
    assert resp.abstained is False
    assert resp.verified is True
    assert len(resp.sources) >= 1
    assert resp.security_audit.query_safe is True

    # 2. Unanswerable query -> abstains cleanly
    abstain_resp = pipeline.query(
        "What is the orbital period of Exoplanet Kepler-999b?",
        metadata_filter={"filename": "missing.md"},
    )
    assert abstain_resp.abstained is True
    assert abstain_resp.answer == ABSTENTION_MESSAGE

    # 3. Contradictory evidence detected
    conflict_resp = pipeline.query("What is the max file size for PersistentVectorStore?")
    assert conflict_resp.verification is not None
    assert len(conflict_resp.verification.contradictions) >= 1
    assert "Conflict Notice" in conflict_resp.answer

    assert len(recorder.events) == 3
