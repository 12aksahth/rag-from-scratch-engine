# Hallucination Detection & Reliability

Implemented in `backend/reliability/`:

- **`HeuristicFaithfulnessVerifier`**: Evaluates claim-level lexical/structural support against retrieved evidence (`is_semantic_judge=False`).
- **`ContradictionDetector`**: Flags negation-polarity and numeric-value conflicts across high-overlap retrieved chunks without arbitrarily picking a winner.
- **`UncertaintyEstimator`**: Combines missing evidence, unsupported claims, and contradiction flags into a heuristic `confidence_heuristic` (not a calibrated probability).
- **`AbstentionPolicy` & `VerificationLoop`**: Runs up to `max_revisions` bounded revisions and abstains with `"I cannot answer this reliably from the available evidence."` when evidence remains insufficient.
