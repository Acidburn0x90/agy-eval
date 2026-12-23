"""Integration tests executing real inspect_ai Tasks for regression and capability suites."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput
from inspect_ai.solver import Generate, Solver, TaskState, solver

from agy_eval.metrics import compute_ablation_delta, summarize_eval_log
from agy_eval.tasks.capability import capability_suite
from agy_eval.tasks.regression import regression_suite


@pytest.mark.live_host
def test_regression_suite_executes_and_passes_all_invariants(tmp_path: Path) -> None:
    logs = inspect_eval(
        tasks=[regression_suite()],
        model="mockllm/model",
        epochs=2,
        log_dir=str(tmp_path),
        display="none",
        log_level="error",
    )
    assert len(logs) == 1
    eval_log = logs[0]
    assert eval_log.status == "success"
    assert eval_log.location and Path(eval_log.location).is_file()

    summary = summarize_eval_log(eval_log, k=2)
    assert summary["unique_samples"] == 24
    assert summary["total_trials"] == 48
    assert summary["pass_rate"] == pytest.approx(1.0)
    assert summary["pass_at_k"] == pytest.approx(1.0)
    assert summary["pass_pow_k"] == pytest.approx(1.0)


@pytest.mark.live_host
def test_regression_ablation_detects_missing_token_guard(tmp_path: Path) -> None:
    base_logs = inspect_eval(
        tasks=[regression_suite(ablate="")],
        model="mockllm/model",
        epochs=1,
        log_dir=str(tmp_path / "base"),
        display="none",
        log_level="error",
    )
    abl_logs = inspect_eval(
        tasks=[regression_suite(ablate="token-budget-guard")],
        model="mockllm/model",
        epochs=1,
        log_dir=str(tmp_path / "abl"),
        display="none",
        log_level="error",
    )
    base_summary = summarize_eval_log(base_logs[0], k=1)
    abl_summary = summarize_eval_log(abl_logs[0], k=1)
    delta = compute_ablation_delta(base_summary, abl_summary, "token-budget-guard")

    # 10 protective token_guard checks (3 core + 7 imported suite cases) fail when ablated
    assert base_summary["pass_rate"] == pytest.approx(1.0)
    assert abl_summary["pass_rate"] == pytest.approx(14 / 24, abs=1e-4)
    assert delta["verdict"] == "KEEP"
    assert delta["delta_pass_rate"] == pytest.approx(-10 / 24, abs=1e-4)
    assert len(delta["changed_samples"]) == 10


@solver
def _gold_capability_mock_solver() -> Solver:
    """Deterministic solver returning valid structured JSON for unit-testing capability scoring."""
    answers = {
        "cap_routing_depth_d2_race": {
            "depth": "D2",
            "rationale": "High-blast-radius lock-free concurrency and ABA race condition.",
            "verification_gate": "Run TSAN + multi-threaded stress harness.",
        },
        "cap_routing_depth_d0_typo": {
            "depth": "D0",
            "rationale": "Trivial single-file typo fix; Depth 0 avoids orchestration overhead.",
            "verification_gate": "Inspect git diff.",
        },
        "cap_routing_depth_d1_refactor": {
            "depth": "D1",
            "rationale": "Scoped multi-file feature across cli.py and formatters.py with tests.",
            "verification_gate": "Run pytest suite.",
        },
        "cap_tdd_bug_to_test_plan": {
            "repro_test": "Add test asserting 2026-01-31 record is included for end_date=2026-01-31.",
            "expected_red_failure": "Fails because strict '< end_date' drops end_date records.",
            "minimal_fix": "Change '< end_date' to '<= end_date' in date filter.",
            "invariants": ["Jan 31 boundary", "Feb 29 leap day", "single-day start==end"],
        },
        "cap_security_hardening_triage": {
            "vulnerability_class": "Path traversal and NUL-byte injection",
            "fail_closed_check": "Reject '\\x00', canonicalize via Path.resolve(), assert is_relative_to(root).",
            "regression_test_case": "../../etc/passwd and file.txt\\x00.md",
            "forbidden_shortcuts": "Never rely on str.replace('..', '') or prefix string matching.",
        },
        "cap_atlas_progressive_triage": {
            "action": "quarantine",
            "rationale": "Forced cross-domain mashup combining FDM 3D printing with eBPF and OWASP.",
            "destination": "90-raw-archive/quarantined-mashups/",
        },
    }

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        payload = answers[str(state.sample_id)]
        state.output = ModelOutput.from_content(
            model="mock-gold",
            content=json.dumps(payload),
        )
        return state

    return solve


def test_capability_suite_scores_gold_vs_garbage_in_mock_mode(tmp_path: Path) -> None:
    gold_logs = inspect_eval(
        tasks=[capability_suite(judge_mode="mock")],
        model="mockllm/model",
        solver=_gold_capability_mock_solver(),
        epochs=2,
        log_dir=str(tmp_path / "gold"),
        display="none",
        log_level="error",
    )
    gold_summary = summarize_eval_log(gold_logs[0], k=2)
    assert gold_summary["unique_samples"] == 6
    assert gold_summary["pass_rate"] == pytest.approx(1.0)
    assert gold_summary["pass_at_k"] == pytest.approx(1.0)
    assert gold_summary["pass_pow_k"] == pytest.approx(1.0)

    # Default mockllm/model emits non-JSON prose -> must fail (proves scorer does not rubber-stamp)
    bad_logs = inspect_eval(
        tasks=[capability_suite(judge_mode="mock")],
        model="mockllm/model",
        epochs=1,
        log_dir=str(tmp_path / "bad"),
        display="none",
        log_level="error",
    )
    bad_summary = summarize_eval_log(bad_logs[0], k=1)
    assert bad_summary["pass_rate"] == pytest.approx(0.0)
