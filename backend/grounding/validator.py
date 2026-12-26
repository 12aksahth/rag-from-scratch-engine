"""Citation validation against retrieved evidence."""

from __future__ import annotations

from collections.abc import Sequence

from backend.grounding.citations import CitationParser
from backend.grounding.models import CitationReference, CitationValidationReport
from backend.vector_store.base import VectorSearchResult


class CitationValidator:
    """Validates that every citation in an answer maps to supplied source evidence."""

    def __init__(self) -> None:
        self._parser = CitationParser()

    def validate(
        self,
        answer: str,
        retrieved_results: Sequence[VectorSearchResult],
    ) -> CitationValidationReport:
        """Validate explicit citation tags against `retrieved_results`.

        Note: When `total_citations == 0`, `citation_validity_rate` is `1.0`
        (zero invalid citations present); grounding coverage must be checked
        separately via `EvidenceAttributor` / `citation_coverage`.
        """
        parsed = self._parser.parse(answer)
        if not parsed:
            return CitationValidationReport(
                total_citations=0,
                valid_citations=0,
                citation_validity_rate=1.0,
            )

        by_rank = {r.rank: r for r in retrieved_results}
        by_chunk = {r.chunk.chunk_id: r for r in retrieved_results}

        valid_count = 0
        invalid_refs: list[CitationReference] = []
        unknown_ids: list[str] = []
        malformed: list[str] = []

        for ref in parsed:
            if not ref.is_valid:
                invalid_refs.append(ref)
                malformed.append(ref.raw_tag)
                continue

            matched = None
            if ref.source_rank is not None:
                matched = by_rank.get(ref.source_rank)
            elif ref.chunk_id is not None:
                matched = by_chunk.get(ref.chunk_id)

            if matched is None:
                invalid_ref = CitationReference(
                    raw_tag=ref.raw_tag,
                    source_rank=ref.source_rank,
                    chunk_id=ref.chunk_id,
                    is_valid=False,
                    error=f"Citation {ref.raw_tag} does not match any retrieved source.",
                )
                invalid_refs.append(invalid_ref)
                unknown_ids.append(ref.raw_tag)
            else:
                valid_count += 1

        total = len(parsed)
        return CitationValidationReport(
            total_citations=total,
            valid_citations=valid_count,
            invalid_citations=invalid_refs,
            unknown_source_ids=unknown_ids,
            malformed_tags=malformed,
            citation_validity_rate=valid_count / total if total > 0 else 1.0,
        )
