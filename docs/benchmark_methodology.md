# Benchmark Methodology

Implemented in `benchmarks/dataset.py`, `benchmarks/runner.py`, and `benchmarks/run_benchmarks.py`.

## Dataset Separation

Benchmark datasets are generated deterministically by `build_benchmark_dataset()` in `benchmarks/dataset.py` (16 domain-grounded target chunks across 8 topics + 120 synthetic distractor chunks = 136 chunks), completely separate from `tests/` unit fixtures.

## Timing & Memory Protocol

- **Warm-up**: `warmup_runs` (default `1`) executed before timed loops to stabilize caches.
- **Repetitions**: `repetitions` (default `3`) timed via `time.perf_counter()` per query; reports `mean_query_ms`, `p95_query_ms`, and `qps`.
- **Memory**: `tracemalloc` peak traced memory during index construction.
- **Optional Externals**: Checks `importlib.util.find_spec` for `rank_bm25` and `faiss`; if absent, marks status `NOT RUN` rather than fabricating numbers.

## Reproduction Command

```powershell
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --top-k 5 --repetitions 3
```
