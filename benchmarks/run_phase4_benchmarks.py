"""CLI entry point for Phase 4 benchmarks."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.evaluation import Phase4EvaluationRunner  # noqa: E402
from benchmarks.phase4_benchmarks import run_phase4_benchmarks  # noqa: E402


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Phase 4 benchmarks.")
    parser.add_argument("--per-case", action="store_true", help="Print per-case diagnostics.")
    args = parser.parse_args()

    summaries = run_phase4_benchmarks(seed=42, top_k=3)
    print(Phase4EvaluationRunner.render_markdown(summaries))
    if args.per_case:
        abstain_sys = next(s for s in summaries if s.system_name == "phase4_abstention")
        print("\nPer-Case Diagnostics (phase4_abstention):")
        print(
            f"{'CaseID':<22} {'Category':<23} {'Abst':>5} {'ExpAb':>5} "
            f"{'Faith':>6} {'Relev':>6} {'Corr':>6} {'CitVal':>6} {'Confl':>5}"
        )
        for d in abstain_sys.diagnostics:
            print(
                f"{d.case_id:<22} {d.category:<23} {str(d.abstained):>5} "
                f"{str(d.expected_abstention):>5} {d.faithfulness:>6.2f} "
                f"{d.relevancy:>6.2f} {d.correctness:>6.2f} "
                f"{d.citation_validity:>6.2f} {str(d.contradiction_detected):>5}"
            )


if __name__ == "__main__":
    main()
