"""Unit tests for Phase 3 Knowledge Graph RAG."""

from __future__ import annotations

import pytest

from backend.chunking.models import Chunk
from backend.knowledge_graph import KnowledgeGraph


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(
        text=text,
        chunk_id=cid,
        doc_id=f"doc_{cid}",
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        metadata={"filename": f"{cid}.md"},
    )


def test_knowledge_graph_extraction_traversal_conflicts_and_bounds() -> None:
    kg = KnowledgeGraph()
    c1 = _chunk("c1", "HybridRetriever combines dense search and BM25.")
    c2 = _chunk("c2", "BM25 uses term frequency.")
    c3 = _chunk("c3", "BM25 uses neural embeddings.")

    added = kg.index_chunks([c1, c2, c3])
    assert added >= 3
    assert kg.entity_count >= 3

    res = kg.retrieve("How does HybridRetriever relate to BM25?", top_k=3, max_hops=2, max_nodes=10)
    assert len(res.retrieved_results) >= 1
    assert all(f.extraction_method == "heuristic_pattern" for f in res.facts)
    assert all(f.chunk_id in {"c1", "c2", "c3"} for f in res.facts)
    assert len(res.conflicting_relations) >= 1

    # Bounded max_nodes truncation
    bounded = kg.retrieve("HybridRetriever", top_k=2, max_hops=2, max_nodes=1)
    assert len(bounded.visited_entities) == 1
    assert bounded.truncated is True

    with pytest.raises(ValueError):
        kg.retrieve("BM25", top_k=0)
    with pytest.raises(ValueError):
        kg.retrieve("BM25", max_hops=0)
