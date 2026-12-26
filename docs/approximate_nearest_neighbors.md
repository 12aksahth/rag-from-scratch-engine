# Approximate Nearest-Neighbor Indexing (LSH)

Implemented in `backend/vector_store/ann.py` (`LSHIndex`).

## Random Hyperplane LSH

For cosine similarity, $L$ independent hash tables (`num_tables`) each draw $B$ Gaussian random hyperplanes (`num_bits`). Each vector $x \in \mathbb{R}^D$ is mapped to a $B$-bit signature $\text{sign}(x \cdot R) \in \{0, 1\}^B$. Vectors with small angular distance share buckets with high probability:

$$P[h(u) = h(v)] = 1 - \frac{\theta(u, v)}{\pi}$$

## Trade-offs & Limitations

- Increasing `num_tables` improves recall at the cost of memory and candidate set size.
- Increasing `num_bits` reduces bucket collisions (fewer candidates) but lowers recall if `num_tables` is small.
- When no bucket matches, `query(..., fallback_to_exact=True)` falls back to exact `top_k_search` (disable with `fallback_to_exact=False` for pure LSH recall measurement via `compare_with_exact`).
- **Scope**: Educational NumPy index for understanding ANN recall/latency trade-offs; not comparable to production C++ HNSW/IVF implementations in FAISS.
