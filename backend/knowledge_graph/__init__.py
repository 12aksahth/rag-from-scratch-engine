"""Phase 3 Knowledge Graph RAG: entities, relations, provenance, and bounded traversal."""

from backend.knowledge_graph.extractor import HeuristicRelationExtractor, RelationExtractor
from backend.knowledge_graph.graph import KnowledgeGraph, normalize_entity_name
from backend.knowledge_graph.models import Entity, GraphFact, GraphTraversalResult, Relation

__all__ = [
    "Entity",
    "GraphFact",
    "GraphTraversalResult",
    "HeuristicRelationExtractor",
    "KnowledgeGraph",
    "Relation",
    "RelationExtractor",
    "normalize_entity_name",
]
