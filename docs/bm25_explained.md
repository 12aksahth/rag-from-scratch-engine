# Okapi BM25 Sparse Retrieval Explained

Implemented from scratch in `backend/retrieval/bm25.py` (`BM25Retriever`, `SimpleTokenizer`).

## Mathematical Formula

Given a corpus of $N$ documents, document $D$, and query $Q$:

$$\text{IDF}(t) = \ln\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$$

$$\text{score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{\text{tf}(t, D) \cdot (k_1 + 1)}{\text{tf}(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

- **$k_1$** (default `1.5`): Controls term-frequency saturation. Higher values increase the impact of repeated terms.
- **$b$** (default `0.75`): Controls document-length normalization relative to `avgdl` ($b=0$ disables length normalization).
- **Non-negative IDF**: Using the $\ln(1 + \dots)$ Lucene/RSJ formulation guarantees $\text{IDF}(t) \ge 0$ even when $\text{df}(t) > N/2$.

## API Example

```python
from backend.retrieval import BM25Retriever

bm25 = BM25Retriever(k1=1.5, b=0.75)
bm25.add_chunks(chunks)
results = bm25.retrieve("term frequency normalization", top_k=5)
```

## Edge Cases & Limitations

- Empty queries, empty corpora, and unknown query terms return `0.0` / `[]` safely.
- Incremental `add_chunks` and `delete_chunks` keep `df`, `doc_len`, and `avgdl` consistent.
- Lexical matching only: BM25 does not capture synonyms or semantic paraphrases without dense retrieval.
