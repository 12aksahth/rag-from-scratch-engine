"""Explainable in-memory Knowledge Graph with bounded traversal and provenance."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence

from backend.chunking.models import Chunk
from backend.knowledge_graph.extractor import HeuristicRelationExtractor, RelationExtractor
from backend.knowledge_graph.models import Entity, GraphFact, GraphTraversalResult, Relation
from backend.retrieval.bm25 import SimpleTokenizer
from backend.vector_store.base import VectorSearchResult

_WS_RE = re.compile(r"\s+")


def normalize_entity_name(name: str) -> str:
    """Normalize an entity string into a canonical lowercase identifier."""
    cleaned = _WS_RE.sub(" ", name.strip().lower())
    return re.sub(r"[^a-z0-9_ -]", "", cleaned).strip()


class KnowledgeGraph:
    """Provenance-preserving Knowledge Graph supporting bounded BFS and conflict detection."""

    def __init__(self, *, extractor: RelationExtractor | None = None) -> None:
        self.extractor: RelationExtractor = (
            extractor if extractor is not None else HeuristicRelationExtractor()
        )
        self._entities: dict[str, Entity] = {}
        self._relations: list[Relation] = []
        self._adj: dict[str, list[Relation]] = {}
        self._chunks: dict[str, Chunk] = {}
        self._tokenizer = SimpleTokenizer()

    @property
    def entity_count(self) -> int:
        return len(self._entities)

    @property
    def relation_count(self) -> int:
        return len(self._relations)

    def _upsert_entity(self, raw_name: str, chunk_id: str) -> Entity:
        eid = normalize_entity_name(raw_name)
        if not eid:
            eid = raw_name.strip().lower()
        existing = self._entities.get(eid)
        if existing is None:
            ent = Entity(
                entity_id=eid,
                canonical_name=raw_name.strip(),
                aliases=frozenset({raw_name.strip()}),
                chunk_ids=frozenset({chunk_id}),
            )
        else:
            ent = Entity(
                entity_id=eid,
                canonical_name=existing.canonical_name,
                aliases=existing.aliases | {raw_name.strip()},
                chunk_ids=existing.chunk_ids | {chunk_id},
            )
        self._entities[eid] = ent
        return ent

    def index_chunks(self, chunks: Sequence[Chunk]) -> int:
        """Extract and index entities/relations from `chunks`, preserving provenance."""
        added = 0
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
            facts = self.extractor.extract(chunk)
            for fact in facts:
                subj_ent = self._upsert_entity(fact.subject, chunk.chunk_id)
                obj_ent = self._upsert_entity(fact.obj, chunk.chunk_id)
                rel = Relation(
                    source_id=subj_ent.entity_id,
                    relation_type=fact.predicate,
                    target_id=obj_ent.entity_id,
                    doc_id=fact.doc_id,
                    chunk_id=fact.chunk_id,
                    filename=fact.filename,
                    extraction_method=fact.extraction_method,
                )
                self._relations.append(rel)
                self._adj.setdefault(subj_ent.entity_id, []).append(rel)
                # Also index reverse lookup for undirected neighbor expansion
                rev_rel = Relation(
                    source_id=obj_ent.entity_id,
                    relation_type=f"rev:{fact.predicate}",
                    target_id=subj_ent.entity_id,
                    doc_id=fact.doc_id,
                    chunk_id=fact.chunk_id,
                    filename=fact.filename,
                    extraction_method=fact.extraction_method,
                )
                self._adj.setdefault(obj_ent.entity_id, []).append(rev_rel)
                added += 1
        return added

    def link_query_entities(self, query: str) -> list[str]:
        """Link query terms/phrases to known entity_ids in the graph."""
        q_norm = normalize_entity_name(query)
        q_tokens = {t for t in self._tokenizer.tokenize(query) if len(t) > 2}
        matched: list[tuple[float, str]] = []
        for eid, ent in self._entities.items():
            if eid and eid in q_norm:
                matched.append((2.0, eid))
            else:
                ent_tokens = {t for t in self._tokenizer.tokenize(ent.canonical_name) if len(t) > 2}
                if not ent_tokens:
                    continue
                overlap = len(ent_tokens & q_tokens)
                if ent_tokens.issubset(q_tokens):
                    matched.append((1.5, eid))
                elif overlap > 0:
                    matched.append((overlap / len(ent_tokens), eid))
        matched.sort(key=lambda t: (-t[0], t[1]))
        return [eid for _, eid in matched]

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        max_hops: int = 2,
        max_nodes: int = 25,
    ) -> GraphTraversalResult:
        """Perform bounded BFS from linked query entities and return provenance-backed chunks."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if max_hops <= 0 or max_nodes <= 0:
            raise ValueError("max_hops and max_nodes must be positive integers.")

        seeds = self.link_query_entities(query)
        if not seeds:
            return GraphTraversalResult(
                seed_entities=[],
                visited_entities=[],
                facts=[],
                conflicting_relations=[],
                retrieved_results=[],
                truncated=False,
            )

        visited: list[str] = []
        visited_set: set[str] = set()
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
        facts: list[GraphFact] = []
        chunk_scores: dict[str, float] = {}
        truncated = False

        while queue:
            curr_id, depth = queue.popleft()
            if curr_id in visited_set:
                continue
            if len(visited) >= max_nodes:
                truncated = True
                break
            visited_set.add(curr_id)
            visited.append(curr_id)

            ent = self._entities.get(curr_id)
            if ent is not None:
                hop_score = 1.0 / (1.0 + depth)
                for cid in ent.chunk_ids:
                    chunk_scores[cid] = chunk_scores.get(cid, 0.0) + hop_score

            if depth >= max_hops:
                continue

            for rel in self._adj.get(curr_id, ()):
                if not rel.relation_type.startswith("rev:"):
                    subj_name = self._entities[rel.source_id].canonical_name
                    obj_name = self._entities[rel.target_id].canonical_name
                    facts.append(
                        GraphFact(
                            subject=subj_name,
                            predicate=rel.relation_type,
                            obj=obj_name,
                            doc_id=rel.doc_id,
                            chunk_id=rel.chunk_id,
                            filename=rel.filename,
                            extraction_method=rel.extraction_method,
                        )
                    )
                if rel.target_id not in visited_set:
                    queue.append((rel.target_id, depth + 1))

        # Detect conflicting facts (same subject + predicate, different objects)
        by_sp: dict[tuple[str, str], list[GraphFact]] = {}
        for f in facts:
            by_sp.setdefault((f.subject.lower(), f.predicate), []).append(f)
        conflicts: list[tuple[GraphFact, GraphFact]] = []
        for group in by_sp.values():
            objs = {g.obj.lower(): g for g in group}
            if len(objs) >= 2:
                vals = list(objs.values())
                conflicts.append((vals[0], vals[1]))

        ordered_cids = sorted(chunk_scores.keys(), key=lambda c: (-chunk_scores[c], c))[:top_k]
        results: list[VectorSearchResult] = []
        for rank, cid in enumerate(ordered_cids, start=1):
            chunk = self._chunks.get(cid)
            if chunk is None:
                continue
            meta = dict(chunk.metadata)
            meta["retrieval_method"] = "knowledge_graph"
            meta["graph_hops"] = max_hops
            results.append(
                VectorSearchResult(
                    chunk=chunk,
                    score=chunk_scores[cid],
                    metric="graph",
                    rank=rank,
                    metadata=meta,
                )
            )

        return GraphTraversalResult(
            seed_entities=seeds,
            visited_entities=visited,
            facts=facts,
            conflicting_relations=conflicts,
            retrieved_results=results,
            truncated=truncated,
        )
