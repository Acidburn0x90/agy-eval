"""Unit tests for harness ablation registry and prompt rule stripping."""
from __future__ import annotations

from agy_eval.ablation import (
    HARNESS_RULE_BLOCKS,
    AblationProfile,
    evaluate_budget_matched_gate,
    list_ablatable_components,
)


def test_ablation_profile_strips_rule_and_estimates_tokens() -> None:
    base = "Base prompt."
    all_keys = tuple(HARNESS_RULE_BLOCKS.keys())

    full_prompt, full_saved = AblationProfile.from_spec("").compose_system_prompt(
        base, all_keys
    )
    assert full_saved == 0
    assert "[RULE: depth-law-rule]" in full_prompt
    assert "[RULE: json-schema-rule]" in full_prompt

    stripped_prompt, saved = AblationProfile.from_spec(
        "depth-law-rule"
    ).compose_system_prompt(base, all_keys)
    assert "[RULE: depth-law-rule]" not in stripped_prompt
    assert "[RULE: json-schema-rule]" in stripped_prompt
    assert saved > 20


def test_ablation_group_alias_expands_all_prompt_rules() -> None:
    profile = AblationProfile.from_spec("all-harness-rules")
    for key in HARNESS_RULE_BLOCKS:
        assert profile.is_ablated(key)

    prompt, saved = profile.compose_system_prompt(
        "Base only.", tuple(HARNESS_RULE_BLOCKS.keys())
    )
    assert prompt == "Base only."
    assert saved > 100


def test_list_ablatable_components_structure() -> None:
    info = list_ablatable_components()
    assert "token-budget-guard" in info["hooks"]
    assert "polkit-sudo-rewrite" in info["hooks"]
    assert "depth-law-rule" in info["prompt_rules"]
    assert "all-harness-rules" in info["aliases"]


def _holdout_summary(
    *,
    k: int = 5,
    unique_samples: int = 15,
    pass_rate: float = 0.80,
    pass_pow_k: float = 0.60,
    split: str = "holdout",
    prompt_tokens: int = 1000,
    abstention_rate: float | None = None,
    sample_ids: list[str] | None = None,
) -> dict:
    ids = sample_ids if sample_ids is not None else [f"holdout_{i:02d}" for i in range(1, unique_samples + 1)]
    out: dict = {
        "task": "agy_capability_holdout",
        "split": split,
        "k": k,
        "unique_samples": len(ids),
        "pass_rate": pass_rate,
        "pass_pow_k": pass_pow_k,
        "prompt_tokens": prompt_tokens,
        "samples": [{"id": sid, "pass_rate": pass_rate, "pass_pow_k": pass_pow_k} for sid in ids],
    }
    if abstention_rate is not None:
        out["abstention_rate"] = abstention_rate
    return out


def test_budget_matched_gate_pass_lift() -> None:
    base = _holdout_summary(pass_rate=0.80, pass_pow_k=0.60, prompt_tokens=1000)
    cand = _holdout_summary(pass_rate=0.84, pass_pow_k=0.66, prompt_tokens=1000)
    gate = evaluate_budget_matched_gate(base, cand)
    assert gate["promote"] is True
    assert gate["verdict"] == "PROMOTE"
    assert gate["outcome"] == "pass"
    assert gate["delta_pass_pow_k"] == 0.06
    assert gate["delta_pass_rate"] == 0.04


def test_budget_matched_gate_pass_efficiency() -> None:
    base = _holdout_summary(pass_rate=0.80, pass_pow_k=0.60, prompt_tokens=1000)
    cand = _holdout_summary(pass_rate=0.80, pass_pow_k=0.60, prompt_tokens=840)
    gate = evaluate_budget_matched_gate(base, cand)
    assert gate["promote"] is True
    assert gate["verdict"] == "PROMOTE"
    assert gate["outcome"] == "pass_efficiency"
    assert gate["token_reduction_ratio"] == 0.16


def test_budget_matched_gate_tie_and_insufficient_lift_rejected() -> None:
    base = _holdout_summary(pass_rate=0.80, pass_pow_k=0.60, prompt_tokens=1000)
    tie = evaluate_budget_matched_gate(base, _holdout_summary(pass_rate=0.80, pass_pow_k=0.60, prompt_tokens=1000))
    assert tie["promote"] is False
    assert tie["verdict"] == "REJECT"
    assert tie["outcome"] == "tie"

    small = evaluate_budget_matched_gate(base, _holdout_summary(pass_rate=0.81, pass_pow_k=0.62, prompt_tokens=1000))
    assert small["promote"] is False
    assert small["verdict"] == "REJECT"
    assert small["outcome"] == "insufficient_lift"


def test_budget_matched_gate_regression_rejected() -> None:
    base = _holdout_summary(pass_rate=0.80, pass_pow_k=0.60, prompt_tokens=1000)
    reg_ppk = evaluate_budget_matched_gate(base, _holdout_summary(pass_rate=0.80, pass_pow_k=0.55, prompt_tokens=1000))
    assert reg_ppk["promote"] is False
    assert reg_ppk["verdict"] == "REJECT"
    assert reg_ppk["outcome"] == "regression"

    reg_pr = evaluate_budget_matched_gate(base, _holdout_summary(pass_rate=0.75, pass_pow_k=0.66, prompt_tokens=1000))
    assert reg_pr["promote"] is False
    assert reg_pr["verdict"] == "REJECT"
    assert reg_pr["outcome"] == "regression"


def test_budget_matched_gate_enforces_k_split_size_budget_regression_abstention_and_finite() -> None:
    base = _holdout_summary(pass_rate=0.80, pass_pow_k=0.60, prompt_tokens=1000, abstention_rate=0.05)
    better = _holdout_summary(pass_rate=0.86, pass_pow_k=0.70, prompt_tokens=1000, abstention_rate=0.05)

    assert evaluate_budget_matched_gate(
        _holdout_summary(k=3),
        _holdout_summary(k=3, pass_rate=0.90, pass_pow_k=0.80),
    )["outcome"] == "invalid_budget"

    assert evaluate_budget_matched_gate(base, _holdout_summary(pass_rate=0.90, pass_pow_k=0.80, prompt_tokens=1001))[
        "outcome"
    ] == "invalid_budget"

    assert evaluate_budget_matched_gate(
        _holdout_summary(split="dev"),
        _holdout_summary(split="dev", pass_rate=0.90, pass_pow_k=0.80),
    )["outcome"] == "invalid_split"

    assert evaluate_budget_matched_gate(
        _holdout_summary(unique_samples=10),
        _holdout_summary(unique_samples=10, pass_rate=0.90, pass_pow_k=0.80),
    )["outcome"] == "invalid_split"

    assert evaluate_budget_matched_gate(
        base,
        _holdout_summary(sample_ids=[f"other_{i:02d}" for i in range(1, 16)], pass_rate=0.90, pass_pow_k=0.80),
    )["outcome"] == "invalid_split"

    assert evaluate_budget_matched_gate(base, better, regression_passed=False)["outcome"] == "regression_suite_failed"

    assert evaluate_budget_matched_gate(
        base,
        _holdout_summary(pass_rate=0.90, pass_pow_k=0.80, prompt_tokens=1000, abstention_rate=0.11),
    )["outcome"] == "abstention_spike"

    assert evaluate_budget_matched_gate(
        base,
        _holdout_summary(pass_rate=0.90, pass_pow_k=float("nan"), prompt_tokens=1000),
    )["outcome"] == "invalid_budget"
