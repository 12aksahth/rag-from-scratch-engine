# Reranking Architecture

Implemented in `backend/retrieval/reranker.py`.

## Supported Rerankers

1. **`ScoreReranker`**: Baseline score-based reranker preserving `original_rank` and `original_score`.
2. **`WeightedFeatureReranker`**: Combines min-max normalized retrieval score with exact query-token overlap. Explicitly documented as a heuristic reranker, **not** equivalent to a trained neural cross-encoder.
3. **`CrossEncoderReranker`**: Optional adapter wrapping `sentence_transformers.CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2` default), lazy-loaded on first `rerank()` call so offline tests do not require model downloads.

## API Example

```python
from backend.retrieval import WeightedFeatureReranker

reranker = WeightedFeatureReranker(retrieval_weight=0.6, overlap_weight=0.4)
reranked = reranker.rerank(query, candidates, top_n=3)
for item in reranked:
    print(item.original_rank, "->", item.new_rank, item.rerank_score, item.explanation)
```
