# agy-eval — Agent Instructions

`agy-eval` is Antigravity's evaluation harness built on **UK AISI `inspect_ai`** inside an isolated `uv` virtual environment (`.venv`).

## Layout
- `agy_eval/tasks/regression.py` — Deterministic outcome-graded regression suite (config, hooks, routing, Atlas schema invariants; near-100% gate).
- `agy_eval/tasks/capability.py` — Stretch agentic/decision capability suite.
- `agy_eval/scorers/outcome.py` — Deterministic state/outcome `inspect_ai` scorer (no prose regex).
- `agy_eval/scorers/blind_judge.py` — Strictly blind `$0` local calibrated judge adapter (`http://127.0.0.1:11437/v1`, graceful offline/mock fallback).
- `agy_eval/local_model.py` — `inspect_ai` `@modelapi("local-openai")` provider backed by `httpx`.
- `agy_eval/metrics.py` — `pass@k`, `pass^k`, `EvalLog` aggregation, and ablation deltas.
- `agy_eval/ablation.py` — Modular harness component ablation registry.
- `agy_eval/cli.py` — Thin CLI (`list`, `run`, `view`) invoked by `~/.local/bin/agy-eval`.
- `tests/` — Pytest unit and integration tests.

## Commands
- Run tests: `.venv/bin/pytest`
- List suites: `agy-eval list`
- Run regression: `agy-eval run --suite regression --trials 3 --json`
- Run capability: `agy-eval run --suite capability --trials 2 --json`
- Run ablation: `agy-eval run --suite regression --ablate token-budget-guard --json`
- View logs: `agy-eval view`

## Invariants
1. Keep all Python dependencies isolated inside `.venv` via `/usr/bin/uv`.
2. Always pass `PYTHONDONTWRITEBYTECODE=1` when spawning external hook scripts so `~/Sync/antigravity/scripts/__pycache__` is never created.
3. Blind-judge prompts MUST strip authorship, model identity, and peer-vote metadata before scoring.
4. Keep `logs/` and `.venv/` untracked in git.
