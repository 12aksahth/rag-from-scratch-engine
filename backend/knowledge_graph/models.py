"""Typed models for Knowledge Graph RAG with strict source provenance."""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.vector_store.base import VectorSearchResult


@dataclass(frozen=True)
class Entity:
    """Normalized entity node in the knowledge graph."""

    entity_id: str
    canonical_name: str
    aliases: frozenset[str] = field(default_factory=frozenset)
    chunk_ids: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class Relation:
    """Directed typed edge between two entities with source provenance."""

    source_id: str
    relation_type: str
    target_id: str
    doc_id: str
    chunk_id: str
    filename: str
    extraction_method: str = "heuristic_pattern"


@dataclass(frozen=True)
class GraphFact:
    """Human-readable triple backed by chunk provenance."""

    subject: str
    predicate: str
    obj: str
    doc_id: str
    chunk_id: str
    filename: str
    extraction_method: str = "heuristic_pattern"


@dataclass(frozen=True)
class GraphTraversalResult:
    """Result of bounded knowledge graph traversal and candidate retrieval."""

    seed_entities: list[str]
    visited_entities: list[str]
    facts: list[GraphFact]
    conflicting_relations: list[tuple[GraphFact, GraphFact]]
    retrieved_results: list[VectorSearchResult]
    truncated: bool = False
