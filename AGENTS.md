# Repository Guidelines

## Project Structure & Modules
- Entry point: `main.py` (loads Gemma 3 via Transformers, runs generation).
- Dependencies: `requirements.txt` (Torch, Transformers, dotenv, etc.).
- Docs: `README.md` (setup, usage, flags).
- Config: `.env` for `HUGGINGFACEHUB_API_TOKEN` or `HF_TOKEN`.
- Virtual env: `.venv/` (do not commit). Tests live under `tests/` (add as needed).

## Build, Test, and Development
- Create environment:
  - `python -m venv .venv && source .venv/bin/activate`
  - `pip install --upgrade pip && pip install -r requirements.txt`
- Run locally:
  - `python main.py --prompt "Hello" --model-id google/gemma-3-4b-it`
  - Optional: `--device cuda|cpu`, `--dtype bfloat16|float32`, `--max-new-tokens 128`, `--hf-token <token>`.
- Hugging Face auth: `huggingface-cli login` or set token in `.env`.
- Tests (recommended): `pytest -q` (see Testing Guidelines to add tests).

## Coding Style & Naming
- Python 3.10+, follow PEP 8; 4-space indentation; max line length ~100.
- Use type hints (existing code already does) and docstrings for public functions.
- Naming: modules/files `snake_case.py`; functions/vars `snake_case`; constants `UPPER_SNAKE_CASE`.
- If using formatters/linters, prefer `black` and `ruff` with defaults (optional).

## Testing Guidelines
- Framework: `pytest` (add to dev environment if needed).
- Location: `tests/` with files named `test_*.py` (e.g., `tests/test_main.py`).
- Strategy: mock model/tokenizer for fast unit tests; avoid downloading weights in tests. Add a smoke test for CLI arg parsing.
- Goal: keep tests fast and deterministic; target >=80% coverage when practical.

## Commit & Pull Request Guidelines
- Commits: use Conventional Commits when possible: `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`.
- PRs: include a clear description, reproduction/run steps (command + flags), and link related issues. Add sample output when relevant.
- Do not commit secrets, `.env`, `.venv`, or large model artifacts/cache.

## Security & Configuration Tips
- Accept Gemma 3 license and authenticate before running.
- Store tokens only in environment variables or `.env` (excluded from VCS). Rotate tokens if exposed.
- On low VRAM, prefer smaller models, reduce `--max-new-tokens`, or use CPU with `--dtype float32`.
