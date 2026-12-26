# Hybrid Retrieval & Reciprocal Rank Fusion

Implemented in `backend/retrieval/hybrid.py` (`HybridRetriever`) and `backend/retrieval/fusion.py` (`reciprocal_rank_fusion`, `weighted_score_fusion`).

## Why Hybrid Retrieval?

- **Dense Retrieval** captures semantic similarity and paraphrases.
- **BM25 Sparse Retrieval** excels at exact keywords, identifiers, acronyms, and rare terms.

## Reciprocal Rank Fusion (RRF)

$$\text{RRF}(d) = \sum_{i} \frac{1}{k + \text{rank}_i(d)}$$

where $k$ (default `60`) dampens the dominance of top ranks and $\text{rank}_i(d)$ is the 1-indexed rank of chunk $d$ in list $i$. RRF requires no score calibration across dense and sparse systems.

## Weighted Score Fusion

When combining scores directly (`strategy="hybrid_weighted"`), each candidate list is min-max normalized into $[0, 1]$ (with Euclidean distance inverted so lower distance maps to higher score) before applying `dense_weight` and `sparse_weight`.

## API Example

```python
from backend.retrieval import HybridRetriever

hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=bm25, default_strategy="rrf")
results = hybrid.retrieve(
    "cosine similarity", strategy="rrf", top_k=5, metadata_filter={"file_type": "md"}
)
```
