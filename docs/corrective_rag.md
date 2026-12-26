# Self-Reflective & Corrective RAG

Implemented in `backend/orchestration/corrective.py`:

- **`RetrievalQualityEvaluator`**: Computes explicit lexical `relevance_heuristic` and `coverage_heuristic` against `min_coverage_threshold` and `min_results`, producing `AnswerabilityStatus` (`ANSWERABLE`, `PARTIALLY_ANSWERABLE`, `INSUFFICIENT_EVIDENCE`, `ABSTAINED`).
- **`CorrectiveRAGController`**: When initial retrieval is insufficient, executes up to `max_retries` corrective attempts (e.g., missing-keyword sparse query, fallback strategy).
- **Abstention**: When `abstain_on_insufficient=True` and no sufficient evidence is found, `AdvancedRAGPipeline` abstains rather than fabricating an answer.

> **Note:** Heuristic scores are explicit lexical overlap indicators, not calibrated probabilities.
