"""CLI entry point for running the Phase 2 benchmark laboratory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.runner import run_benchmark_suite, run_lsh_scale_benchmarks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 retrieval benchmarks.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--lsh-scale", action="store_true", help="Run 136/1k/10k LSH scale sweep.")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    report = run_benchmark_suite(top_k=args.top_k, repetitions=args.repetitions)
    print(
        f"Dataset: {report.dataset_name} ({report.dataset_size} chunks, dim={report.embedding_dimension})"
    )
    print(
        f"Environment: Python {report.environment['python']} | NumPy {report.environment['numpy']}"
    )
    print("-" * 96)
    print(
        f"{'Strategy':<28} {'Status':<9} {'Build(ms)':>10} {'Mean(ms)':>10} "
        f"{'P95(ms)':>9} {'Recall@K':>9} {'MRR':>8} {'nDCG@K':>8}"
    )
    for r in report.results:
        print(
            f"{r.strategy:<28} {r.status:<9} {r.index_build_ms:>10.2f} {r.mean_query_ms:>10.3f} "
            f"{r.p95_query_ms:>9.3f} {r.recall_at_k:>9.4f} {r.mrr:>8.4f} {r.ndcg_at_k:>8.4f}"
        )

    if args.lsh_scale:
        print("\nLSH Scale Benchmarks (fallback_to_exact=False)")
        print("-" * 116)
        print(
            f"{'Size':>6} {'Cfg(T,B)':>10} {'Build(ms)':>10} {'Mem(KB)':>9} "
            f"{'ExactMs':>8} {'LSHMs':>8} {'LSH_P95':>8} {'Recall@K':>9} "
            f"{'AvgCands':>9} {'Cand%':>7} {'AvgRet':>7}"
        )
        scale_res = run_lsh_scale_benchmarks(top_k=args.top_k, repetitions=args.repetitions)
        for s in scale_res:
            cfg_str = f"({s.num_tables},{s.num_bits})"
            print(
                f"{s.dataset_size:>6} {cfg_str:>10} {s.build_ms:>10.2f} {s.peak_memory_kb:>9.1f} "
                f"{s.exact_mean_ms:>8.3f} {s.lsh_mean_ms:>8.3f} {s.lsh_p95_ms:>8.3f} "
                f"{s.recall_at_k:>9.4f} {s.avg_candidates:>9.1f} {s.candidate_ratio_pct:>6.1f}% "
                f"{s.avg_returned:>7.2f}"
            )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"\nSaved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
