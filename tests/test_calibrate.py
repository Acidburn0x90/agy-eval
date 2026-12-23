"""TDD tests for blind-judge calibration and JEV confidence-threshold (tau) report."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from agy_eval.calibration import (
    DEFAULT_TAUS,
    build_default_golden_set,
    compute_calibration_report,
    load_golden_set,
)

WRAPPER = Path.home() / ".local" / "bin" / "agy-eval"
CLI_CMD = [str(WRAPPER)] if WRAPPER.is_file() else [sys.executable, "-B", "-m", "agy_eval"]


def test_default_golden_set_is_balanced_and_well_formed() -> None:
    items = build_default_golden_set()
    assert len(items) >= 10
    positives = sum(1 for x in items if x["label"] is True)
    negatives = sum(1 for x in items if x["label"] is False)
    assert positives >= 5
    assert negatives >= 5
    for item in items:
        for req in ("id", "task_prompt", "candidate_output", "rubric", "label"):
            assert req in item


def test_compute_calibration_report_metrics_and_jev_tau_table() -> None:
    # 4 labeled predictions:
    # - high-conf TP (p=0.95, y=True)
    # - low-conf FP (p=0.58, y=False) -> misclassified at 0.5, escalated at tau>=0.6!
    # - high-conf TN (p=0.04, y=False)
    # - medium-conf TP (p=0.72, y=True)
    records = [
        {"id": "a", "label": True, "p_pass": 0.95, "judge_mode": "live_logprobs"},
        {"id": "b", "label": False, "p_pass": 0.58, "judge_mode": "live_logprobs"},
        {"id": "c", "label": False, "p_pass": 0.04, "judge_mode": "live_logprobs"},
        {"id": "d", "label": True, "p_pass": 0.72, "judge_mode": "live_logprobs"},
    ]

    report = compute_calibration_report(records, taus=(0.5, 0.6, 0.75, 0.9))
    assert report["total_samples"] == 4
    assert report["accuracy_at_default_0_5"] == pytest.approx(0.75)
    # Optimal pass_threshold separates 0.58 (False) from 0.72 (True) -> 100% accuracy!
    assert report["calibrated_accuracy"] == pytest.approx(1.0)
    assert 0.58 < report["recommended_pass_threshold"] <= 0.72
    assert 0.0 <= report["brier_score"] <= 1.0

    # Check JEV tau sweep properties
    jev_by_tau = {row["tau"]: row for row in report["jev_thresholds"]}
    assert set(jev_by_tau.keys()) == {0.5, 0.6, 0.75, 0.9}

    # At tau=0.5: all 4 accepted, 0 escalated, accepted_accuracy = 0.75
    assert jev_by_tau[0.5]["accept_rate"] == pytest.approx(1.0)
    assert jev_by_tau[0.5]["escalate_rate"] == pytest.approx(0.0)
    assert jev_by_tau[0.5]["accepted_accuracy"] == pytest.approx(0.75)

    # At tau=0.6: 'b' (conf=0.58) is escalated -> 3 accepted, 1 escalated, accepted_accuracy = 1.0!
    assert jev_by_tau[0.6]["accept_rate"] == pytest.approx(0.75)
    assert jev_by_tau[0.6]["escalate_rate"] == pytest.approx(0.25)
    assert jev_by_tau[0.6]["accepted_accuracy"] == pytest.approx(1.0)
    assert jev_by_tau[0.6]["selective_error_rate"] == pytest.approx(0.0)
    assert jev_by_tau[0.6]["oracle_escalated_accuracy"] == pytest.approx(1.0)

    # Monotonic accept_rate non-increasing as tau increases
    accept_rates = [row["accept_rate"] for row in report["jev_thresholds"]]
    assert accept_rates == sorted(accept_rates, reverse=True)
    for row in report["jev_thresholds"]:
        assert row["accept_rate"] + row["escalate_rate"] == pytest.approx(1.0)


def test_load_golden_set_from_custom_file(tmp_path: Path) -> None:
    golden_path = tmp_path / "custom_golden.json"
    sample_data = {
        "items": [
            {
                "id": "g1",
                "task_prompt": "Route task",
                "candidate_output": '{"depth": "D0", "rationale": "typo", "verification_gate": "diff"}',
                "rubric": "Must be D0 JSON",
                "label": True,
                "metadata": {
                    "required_keys": ["depth", "rationale", "verification_gate"],
                    "expected_choice_field": "depth",
                    "expected_choice": "D0",
                },
            },
            {
                "id": "g2",
                "task_prompt": "Route task",
                "candidate_output": "not json",
                "rubric": "Must be D0 JSON",
                "label": False,
                "metadata": {
                    "required_keys": ["depth", "rationale", "verification_gate"],
                    "expected_choice_field": "depth",
                    "expected_choice": "D0",
                },
            },
        ]
    }
    golden_path.write_text(json.dumps(sample_data), encoding="utf-8")
    loaded = load_golden_set(golden_path)
    assert len(loaded) == 2
    assert loaded[0]["id"] == "g1"
    assert loaded[1]["label"] is False


def test_cli_calibrate_mock_and_custom_golden_json(tmp_path: Path) -> None:
    proc = subprocess.run(  # noqa: S603
        [
            *CLI_CMD,
            "calibrate",
            "--judge-mode",
            "mock",
            "--json",
        ],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["command"] == "calibrate"
    assert data["total_samples"] >= 10
    assert data["calibrated_accuracy"] == pytest.approx(1.0)
    assert "recommended_pass_threshold" in data
    assert "recommended_tau" in data
    assert len(data["jev_thresholds"]) == len(DEFAULT_TAUS)

    # Test with explicit --golden path
    golden_file = tmp_path / "golden.json"
    golden_file.write_text(json.dumps(build_default_golden_set()[:4]), encoding="utf-8")
    proc2 = subprocess.run(  # noqa: S603
        [
            *CLI_CMD,
            "calibrate",
            "--golden",
            str(golden_file),
            "--judge-mode",
            "mock",
            "--json",
        ],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    data2 = json.loads(proc2.stdout)
    assert data2["total_samples"] == 4
    assert data2["golden_source"] == str(golden_file.resolve())
