"""TDD tests for per-rule token ROI sweep (agy-eval sweep)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from agy_eval.metrics import rank_rule_roi_sweep

WRAPPER = Path.home() / ".local" / "bin" / "agy-eval"
CLI_CMD = [str(WRAPPER)] if WRAPPER.is_file() else [sys.executable, "-B", "-m", "agy_eval"]


def test_rank_rule_roi_sweep_orders_by_impact_and_identifies_prune_candidates() -> None:
    baseline = {
        "task": "agy_capability",
        "k": 2,
        "pass_rate": 0.9,
        "pass_at_k": 1.0,
        "pass_pow_k": 0.8,
        "samples": [],
    }
    ablated_runs = [
        (
            "atlas-hygiene-rule",
            54,
            {"task": "agy_capability", "k": 2, "pass_rate": 0.9, "pass_at_k": 1.0, "pass_pow_k": 0.8, "samples": []},
        ),
        (
            "depth-law-rule",
            82,
            {"task": "agy_capability", "k": 2, "pass_rate": 0.6, "pass_at_k": 0.8, "pass_pow_k": 0.4, "samples": []},
        ),
        (
            "tdd-ponytail-rule",
            66,
            {"task": "agy_capability", "k": 2, "pass_rate": 0.9, "pass_at_k": 1.0, "pass_pow_k": 0.8, "samples": []},
        ),
        (
            "json-schema-rule",
            42,
            {"task": "agy_capability", "k": 2, "pass_rate": 0.75, "pass_at_k": 0.9, "pass_pow_k": 0.6, "samples": []},
        ),
    ]

    report = rank_rule_roi_sweep(baseline=baseline, rule_ablations=ablated_runs)
    rows = report["ranked_rules"]
    assert [r["rule"] for r in rows] == [
        "depth-law-rule",
        "json-schema-rule",
        "tdd-ponytail-rule",
        "atlas-hygiene-rule",
    ]
    assert rows[0]["rank"] == 1
    assert rows[0]["verdict"] == "KEEP"
    assert rows[0]["delta_pass_rate"] == pytest.approx(-0.3)
    assert rows[0]["delta_pass_pow_k"] == pytest.approx(-0.4)
    assert rows[0]["tokens_saved"] == 82

    assert rows[1]["verdict"] == "KEEP"
    assert rows[2]["verdict"] == "CANDIDATE_PRUNE"
    assert rows[3]["verdict"] == "CANDIDATE_PRUNE"
    assert report["prune_candidates"] == ["tdd-ponytail-rule", "atlas-hygiene-rule"]
    assert report["total_prunable_tokens_est"] == 120


def test_cli_sweep_mock_json(tmp_path: Path) -> None:
    proc = subprocess.run(  # noqa: S603
        [
            *CLI_CMD,
            "sweep",
            "--trials",
            "1",
            "--model",
            "mockllm/model",
            "--judge-mode",
            "mock",
            "--log-dir",
            str(tmp_path),
            "--json",
        ],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["command"] == "sweep"
    assert data["trials"] == 1
    assert "baseline" in data
    rules = {row["rule"] for row in data["ranked_rules"]}
    assert rules == {
        "depth-law-rule",
        "json-schema-rule",
        "tdd-ponytail-rule",
        "atlas-hygiene-rule",
    }
    for row in data["ranked_rules"]:
        for key in (
            "rank",
            "rule",
            "delta_pass_rate",
            "delta_pass_pow_k",
            "tokens_saved",
            "verdict",
        ):
            assert key in row
