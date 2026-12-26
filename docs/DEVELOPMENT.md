# Development Guide (Windows PowerShell)

## Environment Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` if you want to customize settings or configure a live OpenAI-compatible LLM provider:

```powershell
Copy-Item .env.example .env
```

## Running Checks

### Unit & Integration Tests

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=backend --cov-report=term-missing
```

All unit and integration tests run completely offline without API keys or model downloads by using `DeterministicTestEmbedder` and `DeterministicDevGenerator` (plus mocked HTTP tests for `OpenAICompatibleGenerator`).

### Linting & Formatting

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

### Example Pipeline

```powershell
.\.venv\Scripts\python.exe examples\run_rag_example.py
```

By default, the example script uses `DeterministicTestEmbedder` and `DeterministicDevGenerator` when `--semantic` or live LLM credentials are not specified, so it runs cleanly offline. Pass `--semantic` to use `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2`).
