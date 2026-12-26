# Phase 4 Benchmarks

Run the reproducible offline benchmark comparison:

```powershell
.\.venv\Scripts\python.exe benchmarks\run_phase4_benchmarks.py
```

Compares `phase3_pipeline`, `phase4_basic`, `phase4_grounded`, `phase4_verified`, and `phase4_abstention` on `build_phase4_eval_dataset(seed=42)` using `_GroundedMockGenerator` and `DeterministicTestEmbedder`. All reported values are deterministic offline measurements, not live LLM judge scores.
