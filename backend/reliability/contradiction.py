"""Contradiction detection across retrieved evidence chunks."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from backend.retrieval.bm25 import SimpleTokenizer
from backend.vector_store.base import VectorSearchResult

_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|cannot|can't|does not|do not|is not|are not)\b", re.IGNORECASE
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


@dataclass(frozen=True)
class Contradiction:
    """Detected contradiction between two retrieved chunks without arbitrary resolution."""

    chunk_id_a: str
    chunk_id_b: str
    reason: str
    shared_terms: list[str]


class ContradictionDetector:
    """Detects polarity (negation) and numeric conflicts across high-overlap chunk pairs."""

    def __init__(self, *, min_shared_term_ratio: float = 0.45) -> None:
        if not 0.0 <= min_shared_term_ratio <= 1.0:
            raise ValueError("min_shared_term_ratio must be in [0.0, 1.0].")
        self.min_shared_term_ratio = min_shared_term_ratio
        self._tokenizer = SimpleTokenizer()

    def detect(self, results: Sequence[VectorSearchResult]) -> list[Contradiction]:
        if len(results) < 2:
            return []

        token_sets = [set(self._tokenizer.tokenize(r.chunk.text)) for r in results]
        has_neg = [bool(_NEGATION_RE.search(r.chunk.text)) for r in results]
        numbers = [set(_NUMBER_RE.findall(r.chunk.text)) for r in results]

        contradictions: list[Contradiction] = []
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                union = token_sets[i] | token_sets[j]
                if not union:
                    continue
                shared = token_sets[i] & token_sets[j]
                ratio = len(shared) / len(union)
                if ratio < self.min_shared_term_ratio:
                    continue

                if has_neg[i] != has_neg[j]:
                    contradictions.append(
                        Contradiction(
                            chunk_id_a=results[i].chunk.chunk_id,
                            chunk_id_b=results[j].chunk.chunk_id,
                            reason="negation_polarity_conflict",
                            shared_terms=sorted(shared)[:6],
                        )
                    )
                elif numbers[i] and numbers[j] and numbers[i] != numbers[j]:
                    contradictions.append(
                        Contradiction(
                            chunk_id_a=results[i].chunk.chunk_id,
                            chunk_id_b=results[j].chunk.chunk_id,
                            reason=f"numeric_value_conflict ({sorted(numbers[i])} vs {sorted(numbers[j])})",
                            shared_terms=sorted(shared)[:6],
                        )
                    )
        return contradictions
