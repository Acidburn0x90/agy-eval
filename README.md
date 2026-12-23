# agy-eval

[![CI](https://github.com/Acidburn0x90/agy-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/Acidburn0x90/agy-eval/actions/workflows/ci.yml)

Deterministic agent harness evaluation suite built on **UK AISI `inspect_ai`** with blind `$0` local logprobs judging, JEV selective abstention, per-rule token ROI ablation sweeps, and automatic `.eval` log rotation.

## Features

- **Outcome-Graded Regression Suite (`agy_eval/tasks/regression.py`)**: 24 deterministic execution and state invariants covering hook replays (`token_guard`, `polkit_guard`, `vault_guard`, `coord_guard`), routing sets, and schema contracts with zero prose regex.
- **Stretch Capability Suite (`agy_eval/tasks/capability.py`)**: Multi-trial agentic routing, TDD planning, fail-closed security triage, and knowledge-vault hygiene tasks scored via a strictly blind local judge.
- **Calibrated Blind Judge & JEV Selective Abstention (`agy_eval/scorers/blind_judge.py`)**:
  - Strips authorship headers, model/provider names, and peer-vote leaks before scoring.
  - Computes calibrated `P(PASS)` from `top_logprobs` on any OpenAI-compatible local endpoint (default `http://127.0.0.1:11437/v1`) with graceful offline/mock fallback.
  - Defaults to calibrated `pass_threshold=0.77` (`AGY_EVAL_PASS_THRESHOLD` / `--pass-threshold`) and JEV selective-abstention `tau=0.70` (`AGY_EVAL_JEV_TAU` / `--tau`).
- **Metrics & Per-Rule Ablation ROI (`agy_eval/metrics.py`, `agy_eval/ablation.py`)**: Unbiased `pass@k`, combinatorial reliability `pass^k`, and ranked prompt-rule ablation sweeps (`KEEP` vs `CANDIDATE_PRUNE`).
- **Calibration & Log Rotation (`agy_eval/calibration.py`, `agy_eval/cli.py`)**: Brier/ECE calibration against a labeled golden set, JEV confidence-threshold (`tau`) curves, and automatic `.eval` log rotation keeping the newest `25` logs (`--max-logs` / `AGY_EVAL_MAX_LOGS`).

## Quickstart

```bash
uv venv .venv
uv pip install --python .venv/bin/python inspect-ai pytest
uv pip install --python .venv/bin/python --no-deps -e .

# Run unit & integration tests
.venv/bin/pytest

# Run deterministic regression gate (24 invariants)
.venv/bin/python -m agy_eval regression

# Run per-rule prompt ROI sweep across K=5 trials
.venv/bin/python -m agy_eval sweep --k 5 --json

# Calibrate local blind judge & JEV tau table
.venv/bin/python -m agy_eval calibrate --json
```

## Configuration (Environment & CLI Overrides)

| Setting | CLI Flag | Environment Variable | Default |
| --- | --- | --- | --- |
| Local Model URL | `--model` | `AGY_EVAL_LOCAL_URL` | `http://127.0.0.1:11437/v1` |
| Blind Judge URL | `--judge-url` | `AGY_EVAL_JUDGE_URL` | `http://127.0.0.1:11437/v1` |
| Calibrated Pass Threshold | `--pass-threshold` | `AGY_EVAL_PASS_THRESHOLD` | `0.77` |
| JEV Selective Abstention `tau` | `--tau` | `AGY_EVAL_JEV_TAU` | `0.70` |
| Max Retained `.eval` Logs | `--max-logs` | `AGY_EVAL_MAX_LOGS` | `25` |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
