"""Unit tests for Phase 4 Reliability: faithfulness, contradiction, uncertainty, abstention, verification."""

from __future__ import annotations

from backend.chunking.models import Chunk
from backend.generation.base import GenerationResult, LLMGenerator
from backend.reliability import (
    ABSTENTION_MESSAGE,
    AbstentionPolicy,
    ContradictionDetector,
    VerificationLoop,
)
from backend.vector_store.base import VectorSearchResult


class _RevisionMockGenerator(LLMGenerator):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    @property
    def provider_name(self) -> str:
        return "rev-mock"

    @property
    def model_name(self) -> str:
        return "mock-v1"

    @property
    def is_live_llm(self) -> bool:
        return False

    def generate(self, query: str, context: str, *, retrieved_results=()) -> GenerationResult:
        ans = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        return GenerationResult(
            answer=ans, provider=self.provider_name, model=self.model_name, is_live_llm=False
        )


def _vs(cid: str, rank: int, text: str) -> VectorSearchResult:
    chunk = Chunk(
        text=text,
        chunk_id=cid,
        doc_id=f"d_{cid}",
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        metadata={"filename": f"{cid}.txt"},
    )
    return VectorSearchResult(
        chunk=chunk, score=0.9, metric="cosine", rank=rank, metadata=dict(chunk.metadata)
    )


def test_contradiction_detection_negation_and_numeric() -> None:
    detector = ContradictionDetector(min_shared_term_ratio=0.4)
    c1 = _vs("c1", 1, "PersistentVectorStore max file size is 25 MB.")
    c2 = _vs("c2", 2, "PersistentVectorStore max file size is 100 MB.")
    c3 = _vs("c3", 3, "PersistentVectorStore does not support max file size.")

    conflicts = detector.detect([c1, c2, c3])
    assert len(conflicts) >= 2
    reasons = " ".join(c.reason for c in conflicts)
    assert "numeric_value_conflict" in reasons
    assert "negation_polarity_conflict" in reasons


def test_verification_loop_revision_and_abstention() -> None:
    src = _vs("c1", 1, "BM25 uses term frequency and inverse document frequency.")

    # Draft 1 has unsupported claim -> revised in Draft 2 -> verified
    gen = _RevisionMockGenerator(
        [
            "Aliens invented quantum cheese [Source 1].",
            "BM25 uses term frequency and inverse document frequency [Source 1].",
        ]
    )
    loop = VerificationLoop(generator=gen, max_revisions=2)
    res = loop.run("How does BM25 work?", "[Source 1] BM25 uses TF and IDF.", [src])
    assert res.verified is True
    assert res.abstained is False
    assert res.revision_count == 1

    # Empty evidence triggers abstention immediately
    empty_res = loop.run("Unknown?", "", [])
    assert empty_res.abstained is True
    assert empty_res.final_answer == ABSTENTION_MESSAGE

    # Persistent unsupported claims exhaust max_revisions -> abstains
    bad_gen = _RevisionMockGenerator(["Totally unsupported claim about Mars."])
    bad_loop = VerificationLoop(
        generator=bad_gen,
        abstention_policy=AbstentionPolicy(enabled=True),
        max_revisions=1,
    )
    abstain_res = bad_loop.run("How does BM25 work?", "[Source 1] BM25.", [src])
    assert abstain_res.abstained is True
    assert abstain_res.revision_count == 1
