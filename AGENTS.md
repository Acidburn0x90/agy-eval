# agy-eval — Agent Instructions

`agy-eval` is Antigravity's evaluation harness built on **UK AISI `inspect_ai`** inside an isolated `uv` virtual environment (`.venv`).

## Layout
- `agy_eval/tasks/regression.py` — Deterministic outcome-graded regression suite (config, hooks, routing, Atlas schema invariants; near-100% gate).
- `agy_eval/tasks/capability.py` — Stretch agentic/decision capability suite.
- `agy_eval/scorers/outcome.py` — Deterministic state/outcome `inspect_ai` scorer (no prose regex).
- `agy_eval/scorers/blind_judge.py` — Strictly blind `$0` local calibrated judge adapter (`http://127.0.0.1:11437/v1`, graceful offline/mock fallback).
- `agy_eval/local_model.py` — `inspect_ai` `@modelapi("local-openai")` provider backed by `httpx`.
- `agy_eval/metrics.py` — `pass@k`, `pass^k`, `EvalLog` aggregation, ablation deltas, and per-rule ROI ranking.
- `agy_eval/calibration.py` — Blind-judge calibration (`P(PASS)` vs golden set, Brier/ECE, optimal `pass_threshold`) and JEV confidence-threshold (`tau`) sweep.
- `agy_eval/ablation.py` — Modular harness component ablation registry (`token-budget-guard`, `polkit-sudo-rewrite`, `vault-draft-guard`, `cross-session-coord`, prompt rules).
- `agy_eval/cli.py` — Thin CLI (`list`, `run`, `sweep`, `calibrate`, `view`) invoked by `~/.local/bin/agy-eval`.
- `tests/` — Pytest unit and integration tests.

## Commands
- Run tests: `.venv/bin/pytest`
- List suites: `agy-eval list`
- Run regression gate: `agy-eval regression` (or `agy-eval run --suite regression --trials 1 --fail-below 1.0 --json`)
- Run capability: `agy-eval run --suite capability --trials 2 --json` (defaults: `pass_threshold=0.77`, JEV `tau=0.70`, `--max-logs 25`)
- Run ablation: `agy-eval run --suite regression --ablate token-budget-guard --json`
- Run per-rule ROI sweep: `agy-eval sweep --k 5 --json`
- Run judge calibration & JEV tau report: `agy-eval calibrate --json`
- View logs: `agy-eval view`

## Invariants
1. Keep all Python dependencies isolated inside `.venv` via `/usr/bin/uv`.
2. Always pass `PYTHONDONTWRITEBYTECODE=1` when spawning external hook scripts so `__pycache__` is never created in external script directories (`$AGY_EXTERNAL_SCRIPTS_DIR`).
3. Blind-judge prompts MUST strip authorship, model identity, and peer-vote metadata before scoring; defaults are calibrated `pass_threshold=0.77` (`AGY_EVAL_PASS_THRESHOLD`) and JEV selective-abstention `tau=0.70` (`AGY_EVAL_JEV_TAU`).
4. Keep `logs/` (auto-rotated to newest `25` `.eval` files via `--max-logs` / `AGY_EVAL_MAX_LOGS`) and `.venv/` untracked in git.
