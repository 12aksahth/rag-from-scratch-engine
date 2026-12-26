# Phase 4 Security Engine

Implemented in `backend/security/`:

- **Input Validation** (`InputValidator`): Enforces query type/length, null-byte rejection, and metadata key/value limits.
- **Prompt Injection Defense** (`PromptInjectionDetector`, `wrap_untrusted_context`): Detects direct and indirect injection patterns (`ignore previous instructions`, fake `System:`/`Developer:` overrides, `</context>` escapes) while preserving legitimate technical prose, and isolates retrieved text inside `<UNTRUSTED_EVIDENCE>` delimiters.
- **Secret & PII Protection** (`SecretScanner`, `PIIDetector`): Redacts OpenAI/GitHub/AWS/Bearer credentials and pattern-matched emails/phones/SSNs/cards without mutating source documents.
- **Output Validation** (`OutputValidator`): Scans generated answers for secret disclosure, length bounds, and citation validity.

## Residual Risks & Limitations
Pattern-based detection reduces risk but cannot stop all novel paraphrased or encoded prompt injections or unstructured PII.
