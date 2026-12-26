"""Unit tests for Phase 4 Grounded Answer & Citation Engine."""

from __future__ import annotations

from backend.chunking.models import Chunk
from backend.grounding import (
    CitationValidator,
    ClaimSupportStatus,
    DeterministicClaimExtractor,
    EvidenceAttributor,
)
from backend.vector_store.base import VectorSearchResult


def _vs(cid: str, rank: int, text: str, page: int = 1) -> VectorSearchResult:
    chunk = Chunk(
        text=text,
        chunk_id=cid,
        doc_id=f"doc_{cid}",
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        metadata={"filename": f"{cid}.md", "page_number": page},
    )
    return VectorSearchResult(
        chunk=chunk, score=0.9, metric="cosine", rank=rank, metadata=dict(chunk.metadata)
    )


def test_claim_extraction_citation_validation_and_attribution() -> None:
    extractor = DeterministicClaimExtractor()
    answer = (
        "BM25 uses term frequency and inverse document frequency [Source 1]. "
        "Mars has purple oceans [Source 99]."
    )
    claims = extractor.extract(answer)
    assert len(claims) == 2

    src1 = _vs("c1", 1, "BM25 uses term frequency and inverse document frequency.", page=3)
    val_report = CitationValidator().validate(answer, [src1])
    assert val_report.total_citations == 2
    assert val_report.valid_citations == 1
    assert val_report.unknown_source_ids == ["[Source 99]"]
    assert val_report.citation_validity_rate == 0.5

    # Malformed citation tag
    bad_report = CitationValidator().validate("See [Source abc].", [src1])
    assert bad_report.malformed_tags == ["[Source abc]"]

    attributor = EvidenceAttributor()
    grounded = attributor.attribute(answer, [src1])
    assert grounded.supported_count == 1
    assert grounded.unsupported_count == 1
    assert grounded.claims[0].status == ClaimSupportStatus.SUPPORTED
    assert grounded.claims[1].status == ClaimSupportStatus.UNSUPPORTED
    assert "p.3" in grounded.formatted_answer

    # Zero-citation and unsupported factual claim without citations
    zero_cite_val = CitationValidator().validate("Mars has purple oceans.", [src1])
    assert zero_cite_val.total_citations == 0
    zero_cite_ga = attributor.attribute("Mars has purple oceans.", [src1])
    assert zero_cite_ga.unsupported_count == 1
    assert zero_cite_ga.evidence_coverage == 0.0

    # Incomplete citation coverage: 1 cited supported claim + 1 uncited unsupported claim
    partial_ga = attributor.attribute(
        "BM25 uses term frequency and inverse document frequency [Source 1]. "
        "Pluto is made of green cheese.",
        [src1],
    )
    assert partial_ga.supported_count == 1
    assert partial_ga.unsupported_count == 1
    assert partial_ga.evidence_coverage == 0.5
