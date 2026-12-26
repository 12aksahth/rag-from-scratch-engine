"""CLI entry point for Phase 3 benchmark & ablation suite."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.phase3_benchmarks import run_phase3_benchmarks  # noqa: E402


def main() -> None:
    report = run_phase3_benchmarks(top_k=5, num_distractors=200)
    print(
        f"Phase 3 Benchmarks | Dataset={report.dataset_size} chunks | top_k={report.top_k} | "
        f"IntentAcc={report.intent_accuracy:.2f} | RoutingAcc={report.routing_accuracy:.2f}"
    )
    print("-" * 106)
    print(
        f"{'Strategy':<26} {'Mean(ms)':>9} {'P95(ms)':>9} {'Mem(KB)':>9} "
        f"{'Recall@K':>9} {'MRR':>8} {'nDCG@K':>8} {'CtxRec':>8}"
    )
    for s in report.strategies:
        print(
            f"{s.strategy:<26} {s.mean_latency_ms:>9.3f} {s.p95_latency_ms:>9.3f} "
            f"{s.peak_memory_kb:>9.1f} {s.recall_at_k:>9.4f} {s.mrr:>8.4f} "
            f"{s.ndcg_at_k:>8.4f} {s.context_recall_score:>8.4f}"
        )
    print(f"Failure cases recorded: {len(report.failure_cases)}")


if __name__ == "__main__":
    main()
