# Context Engineering & MMR Mathematics

Implemented in `backend/context/`:

## Maximal Marginal Relevance (MMR)

$$\text{MMR} = \arg\max_{d \in R \setminus S} \left[ \lambda \cdot \text{rel}(d) - (1 - \lambda) \cdot \max_{s \in S} \text{sim}(d, s) \right]$$

- $\lambda \in [0, 1]$ balances relevance ($\lambda = 1$) against novelty/diversity ($\lambda = 0$).
- `mmr_select` normalizes relevance scores into $[0, 1]$ and measures redundancy using `cosine_similarity` (when embeddings are provided) or token-Jaccard similarity.

## Contextual Compression & Token-Budget Packing

- **`ContextualCompressor`**: Extracts top query-overlapping sentences per chunk and sanitizes suspicious instruction-override lines (`ignore previous instructions`, `system:`, etc.).
- **`ContextPacker`**: Runs compression → MMR selection → redundancy filtering (`redundancy_threshold`) → token-budget packing (`max_tokens`), emitting a `ContextItemDecision` (`selected` / `reason`) for every candidate and computing `evidence_coverage`.
