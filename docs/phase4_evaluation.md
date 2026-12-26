# Phase 4 Evaluation Lab

Implemented in `backend/evaluation/phase4_metrics.py` and `evaluation_runner.py`:

- **Context & Generation Metrics**: `context_utilization`, `answer_relevancy_score`, `answer_correctness_score` (token F1), `completeness_score`, `conciseness_score`.
- **Citation & Reliability Metrics**: `citation_precision`, `citation_recall`, `unsupported_claim_rate`, `abstention_accuracy`, `hallucination_detection_metrics` `(precision, recall)`, `contradiction_detection_rate`.
- **Optional Model Judge**: `LLMJudge` ABC (disabled by default; must be explicitly enabled and configured).
- **Reproducible Runner**: `build_phase4_eval_dataset(seed=42)` and `Phase4EvaluationRunner` export JSON and Markdown reports across answerable, multi-hop, unanswerable, contradictory, and adversarial cases.
