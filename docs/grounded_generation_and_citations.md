# Grounded Generation & Citations

Implemented in `backend/grounding/`:

- **`DeterministicClaimExtractor`**: Splits answers into `FactualClaim` sentences while ignoring boilerplate notices.
- **`CitationParser` & `CitationValidator`**: Parses `[Source N]` and `[chunk_id]` tags, rejecting unknown source IDs and malformed tags.
- **`EvidenceAttributor`**: Links claims to retrieved chunks and classifies each claim as `SUPPORTED`, `PARTIALLY_SUPPORTED`, `UNSUPPORTED`, or `CONFLICTING`, computing `evidence_coverage`.
- **`CitationFormatter`**: Distinguishes partial support (`PARTIAL_SUPPORT (not full proof)`) from full support and preserves `doc_id`, `chunk_id`, `filename`, and `page_number`.
