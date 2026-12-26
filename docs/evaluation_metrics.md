# Retrieval Evaluation Metrics

Implemented from scratch in `backend/evaluation/metrics.py`.

## Mathematical Definitions (1-Indexed Ranks)

- **Precision@K**: $\frac{|\text{retrieved}_{1..K} \cap \text{relevant}|}{K}$
- **Recall@K**: $\frac{|\text{retrieved}_{1..K} \cap \text{relevant}|}{|\text{relevant}|}$
- **Hit Rate@K**: $1.0$ if $|\text{retrieved}_{1..K} \cap \text{relevant}| > 0$, else $0.0$
- **Reciprocal Rank (RR)** & **MRR**: $\frac{1}{\text{rank}_1}$ where $\text{rank}_1$ is the position of the first relevant item ($0.0$ if none); $\text{MRR} = \frac{1}{|Q|}\sum_{q \in Q} \text{RR}(q)$
- **Average Precision (AP)** & **MAP**: $\text{AP} = \frac{1}{|\text{relevant}|} \sum_{i=1}^{N} \text{Precision@}i \cdot \mathbb{I}[\text{doc}_i \in \text{relevant}]$
- **DCG@K** & **nDCG@K**:
  $$\text{DCG@}K = \sum_{i=1}^{\min(K, N)} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \quad \text{nDCG@}K = \frac{\text{DCG@}K}{\text{IDCG@}K}$$

## API Example

```python
from backend.evaluation import QueryJudgment, RetrievalEvaluator

evaluator = RetrievalEvaluator()
report = evaluator.evaluate(judgments, retrieved_by_query_id, k=5)
print(report.to_dict())
```
