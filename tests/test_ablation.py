"""Unit tests for harness ablation registry and prompt rule stripping."""
from __future__ import annotations

from agy_eval.ablation import (
    HARNESS_RULE_BLOCKS,
    AblationProfile,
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
