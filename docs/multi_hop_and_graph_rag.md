# Multi-Hop Retrieval & Knowledge Graph RAG

## Multi-Hop Retrieval (`backend/orchestration/multi_hop.py`)

- Executes decomposed subquestions sequentially up to `max_hops`, `max_attempts`, and `max_elapsed_seconds`.
- Guards against cycles (`cycle_detected`) and repeated normalized queries, fusing per-hop evidence via `reciprocal_rank_fusion`.

## Knowledge Graph RAG (`backend/knowledge_graph/`)

- **`HeuristicRelationExtractor`**: Extracts `(subject, predicate, object)` `GraphFact`s via deterministic regex patterns (`extraction_method="heuristic_pattern"`). Every fact retains `doc_id`, `chunk_id`, and `filename` provenance.
- **`KnowledgeGraph`**: Normalizes entity names, indexes directed + reverse edges, performs bounded BFS (`max_hops`, `max_nodes`), detects conflicting relations (same subject + predicate with differing objects), and ranks linked chunks.
