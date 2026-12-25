"""TDD tests for expanded hook replay coverage (token_guard_suite, vault_guard, coord_guard)."""
from __future__ import annotations

from pathlib import Path

import pytest
from inspect_ai import eval as inspect_eval

from agy_eval.ablation import list_ablatable_components
from agy_eval.metrics import compute_ablation_delta, summarize_eval_log
from agy_eval.scorers.outcome import grade_outcome_record
from agy_eval.tasks.regression import (
    build_regression_samples,
    load_token_guard_suite_samples,
    regression_suite,
)

SCRIPTS_PYCACHE = (Path.home() / ".gemini" / "config" / "scripts").resolve() / "__pycache__"


def test_outcome_scorer_supports_overwrite_end_line_and_reason_contains() -> None:
    ok, failures = grade_outcome_record(
        {"exit_code": 0, "decision": "allow", "overwrite": {"StartLine": 1, "EndLine": 50}},
        {"exit_code": 0, "decision": "allow", "overwrite_end_line": 50},
    )
    assert ok is True
    assert failures == []

    bad, failures_bad = grade_outcome_record(
        {"exit_code": 0, "decision": "allow", "overwrite": {"StartLine": 1, "EndLine": 100}},
        {"exit_code": 0, "decision": "allow", "overwrite_end_line": 50},
    )
    assert bad is False
    assert any("EndLine" in f for f in failures_bad)

    ok_reason, _ = grade_outcome_record(
        {"exit_code": 0, "decision": "deny", "reason": "COORD_LOCK_CONFLICT: busy"},
        {"exit_code": 0, "decision": "deny", "reason_contains": "COORD_LOCK_CONFLICT"},
    )
    assert ok_reason is True

    bad_reason, failures_r = grade_outcome_record(
        {"exit_code": 0, "decision": "deny", "reason": "OTHER_ERROR"},
        {"exit_code": 0, "decision": "deny", "reason_contains": "COORD_LOCK_CONFLICT"},
    )
    assert bad_reason is False
    assert any("COORD_LOCK_CONFLICT" in f for f in failures_r)


@pytest.mark.live_host
def test_load_token_guard_suite_samples_imports_additional_cases() -> None:
    suite_samples = load_token_guard_suite_samples()
    ids = {str(s.id) for s in suite_samples}
    assert len(suite_samples) >= 9
    assert "reg_hook_tg_dev_graphify_graph_deny" in ids
    assert "reg_hook_tg_dev_unwindowed_jsonl_cap" in ids
    assert "reg_hook_tg_test_yarn_lock_deny" in ids
    assert "reg_hook_tg_test_non_graphify_graph_json_allow" in ids


def test_regression_samples_include_vault_and_coord_guards() -> None:
    samples = build_regression_samples()
    ids = {str(s.id) for s in samples}

    # Vault guard fixtures
    assert "reg_hook_vault_guard_deny_published" in ids
    assert "reg_hook_vault_guard_deny_edit_published" in ids
    assert "reg_hook_vault_guard_deny_run_command_mutation" in ids
    assert "reg_hook_vault_guard_allow_drafts" in ids

    # Coord guard fixtures
    assert "reg_hook_coord_guard_allow_clean_edit" in ids
    assert "reg_hook_coord_guard_deny_lock_conflict" in ids
    assert "reg_hook_coord_guard_deny_stale_read" in ids

    # Registry exposes new ablatable hooks
    ablatable = list_ablatable_components()
    assert "vault-draft-guard" in ablatable["hooks"]
    assert "cross-session-coord" in ablatable["hooks"]


@pytest.mark.live_host
def test_expanded_regression_suite_passes_and_ablates_vault_and_coord(tmp_path: Path) -> None:
    base_logs = inspect_eval(
        tasks=[regression_suite()],
        model="mockllm/model",
        epochs=1,
        log_dir=str(tmp_path / "base"),
        display="none",
        log_level="error",
    )
    base_summary = summarize_eval_log(base_logs[0], k=1)
    assert base_summary["unique_samples"] >= 20
    assert base_summary["pass_rate"] == pytest.approx(1.0)
    assert base_summary["pass_pow_k"] == pytest.approx(1.0)

    # Ablating vault-draft-guard must degrade the 3 vault deny probes -> KEEP
    vault_abl_logs = inspect_eval(
        tasks=[regression_suite(ablate="vault-draft-guard")],
        model="mockllm/model",
        epochs=1,
        log_dir=str(tmp_path / "vault_abl"),
        display="none",
        log_level="error",
    )
    vault_delta = compute_ablation_delta(
        base_summary,
        summarize_eval_log(vault_abl_logs[0], k=1),
        "vault-draft-guard",
    )
    assert vault_delta["verdict"] == "KEEP"
    assert vault_delta["delta_pass_rate"] < 0.0
    assert len(vault_delta["changed_samples"]) == 3

    # Ablating cross-session-coord must degrade the 2 coord conflict deny probes -> KEEP
    coord_abl_logs = inspect_eval(
        tasks=[regression_suite(ablate="cross-session-coord")],
        model="mockllm/model",
        epochs=1,
        log_dir=str(tmp_path / "coord_abl"),
        display="none",
        log_level="error",
    )
    coord_delta = compute_ablation_delta(
        base_summary,
        summarize_eval_log(coord_abl_logs[0], k=1),
        "cross-session-coord",
    )
    assert coord_delta["verdict"] == "KEEP"
    assert coord_delta["delta_pass_rate"] < 0.0
    assert len(coord_delta["changed_samples"]) == 2

    # Never pollute external scripts dir with __pycache__
    assert not SCRIPTS_PYCACHE.exists()
