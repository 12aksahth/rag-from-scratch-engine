# Phase 3 Evaluation & Benchmark Methodology

- **Metrics** (`backend/evaluation/phase3_metrics.py`): `classification_accuracy`, `context_precision`, `context_recall`, `multi_hop_completion_rate`, `answerability_accuracy`, and `faithfulness_proxy` (explicit lexical-overlap proxy, not an NLI/LLM judge).
- **Benchmark Suite** (`benchmarks/phase3_benchmarks.py`): Compares Phase 1 Dense, Phase 2 Dense/BM25/Hybrid RRF, and Phase 3 Adaptive, Contextual+MMR, Graph, and Corrective Pipeline on a deterministic synthetic corpus (`build_benchmark_dataset`), measuring mean/P95 latency, `tracemalloc` peak memory, Recall@K, MRR, nDCG@K, and `context_recall`.

Run:
```powershell
.\.venv\Scripts\python.exe benchmarks\run_phase3_benchmarks.py
```

> **Limitation:** Synthetic benchmark results measure deterministic offline behavior and do not represent production semantic accuracy.
