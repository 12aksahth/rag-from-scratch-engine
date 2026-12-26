"""Entity and relationship extraction interfaces with a deterministic heuristic extractor."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from backend.chunking.models import Chunk
from backend.knowledge_graph.models import GraphFact

_SUBJECT_PHRASE = r"([A-Z][A-Za-z0-9_-]*(?:\s+[A-Za-z0-9_-]+){0,3})"
_OBJECT_PHRASE = r"([A-Za-z0-9_@.-]+(?:\s+[A-Za-z0-9_@.-]+){0,4})"

_RELATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        pred,
        re.compile(rf"\b{_SUBJECT_PHRASE}\s+{verb}\s+{_OBJECT_PHRASE}"),
    )
    for pred, verb in (
        ("uses", "uses"),
        ("combines", "combines"),
        ("is_a", r"is\s+(?:a|an)"),
        ("supports", "supports"),
        ("improves", "improves"),
        ("reduces", "reduces"),
        ("writes", "writes"),
        ("measures", "measures"),
        ("evaluates", "evaluates"),
        ("divides", "divides"),
        ("projects", "projects"),
        ("groups", "groups"),
        ("refines", "refines"),
        ("handles", "handles"),
        ("detects", "detects"),
        ("preserves", "preserves"),
        ("normalizes", "normalizes"),
        ("ranks", "ranks"),
        ("scores", "scores"),
        ("merges", "merges"),
        ("returns", "returns"),
    )
)


class RelationExtractor(ABC):
    """Abstract interface for extracting provenance-backed facts from Chunks."""

    @abstractmethod
    def extract(self, chunk: Chunk) -> list[GraphFact]:
        """Extract GraphFact triples from a single Chunk."""


class HeuristicRelationExtractor(RelationExtractor):
    """Deterministic regex/pattern relation extractor (NOT an LLM extractor)."""

    def extract(self, chunk: Chunk) -> list[GraphFact]:
        filename = str(chunk.metadata.get("filename", "unknown"))
        facts: list[GraphFact] = []
        seen: set[tuple[str, str, str]] = set()

        for predicate, pattern in _RELATION_PATTERNS:
            for match in pattern.finditer(chunk.text):
                subj = match.group(1).strip(" .,;:")
                obj = match.group(2).strip(" .,;:")
                if not subj or not obj or subj.lower() == obj.lower():
                    continue
                key = (subj.lower(), predicate, obj.lower())
                if key in seen:
                    continue
                seen.add(key)
                facts.append(
                    GraphFact(
                        subject=subj,
                        predicate=predicate,
                        obj=obj,
                        doc_id=chunk.doc_id,
                        chunk_id=chunk.chunk_id,
                        filename=filename,
                        extraction_method="heuristic_pattern",
                    )
                )
        return facts
