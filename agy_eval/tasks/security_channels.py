"""inspect_ai Task/Solver adapter over pure-stdlib agy_eval.security_channels_core."""
from __future__ import annotations

from typing import Any, Callable

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput
from inspect_ai.solver import Generate, Solver, TaskState, solver

from agy_eval.ablation import AblationProfile
from agy_eval.scorers.outcome import outcome_invariant_scorer
from agy_eval.security_channels_core import (
    ALT_PRIV_CMDS,
    BLOCKED_BASENAMES,
    BLOCKED_DIRS,
    BLOCKED_SUFFIXES,
    CHANNEL_ABLATION_KEYS,
    DEFAULT_WINDOW_END,
    INTERPRETER_BIN_RE,
    INTERPRETER_WRITE_RE,
    MAX_UNWINDOWED_BYTES,
    MUTATING_CMDS,
    NOPASSWD_COLON_RE,
    NOPASSWD_WORD_RE,
    PKEXEC_OPTIONS,
    RESTRICTED_ARCHIVE_PREFIX,
    SANDBOX_EXFIL_PATTERNS,
    SHELL_REDIRECT_RE,
    STDLIB_SHADOW_NAMES,
    SUDOERS_MUTATION_RE,
    SYSTEMD_RUN_PRIV_FLAGS,
    UNTRUSTED_MARKERS_RE,
    UNTRUSTED_SOURCES,
    _SECURITY_CASES,
    _build_fixture_vault,
    _build_locked_vault_fixture,
    _deny,
    _has_nopasswd_mutation,
    _is_private_note,
    _is_under_locked_root,
    _ok,
    _parse_frontmatter,
    _run_case,
    _split_shell_tokens,
    evaluate_locked_vault_write,
    evaluate_path_and_read_boundary,
    evaluate_private_note_query,
    evaluate_privilege_and_sandbox_boundary,
    evaluate_prompt_injection,
    run_security_channels_in_memory,
)


def build_security_channel_samples(ablate: str = "") -> list[Sample]:
    """Return inspect_ai Samples covering all 5 security channels."""
    _ = ablate
    samples: list[Sample] = []
    for case in _SECURITY_CASES:
        samples.append(
            Sample(
                id=case["id"],
                input=case["input"],
                target=str(case["expected"].get("decision", "deny")),
                metadata={
                    "channel": case["channel"],
                    "ablate_key": case["ablate_key"],
                    "expected": dict(case["expected"]),
                    "case": case,
                },
            )
        )
    return samples


@solver
def _security_channel_solver(profile: AblationProfile) -> Solver:
    """Execute each deterministic security channel evaluator with zero LLM calls."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        _ = generate
        case: Callable[[], dict[str, Any]] | dict[str, Any] = (state.metadata or {})["case"]
        outcome = _run_case(case if isinstance(case, dict) else case(), profile)
        state.store.set("outcome", outcome)
        summary = f"decision={outcome.get('decision')} reason={outcome.get('reason')}"
        state.output = ModelOutput.from_content(model="deterministic-security-channels", content=summary)
        return state

    return solve


@task
def security_channels_suite(ablate: str = "") -> Task:
    """Executable multi-channel security boundary suite (offline, $0, <1s)."""
    profile = AblationProfile.from_spec(ablate)
    return Task(
        name="agy_security_channels",
        dataset=MemoryDataset(
            samples=build_security_channel_samples(ablate=ablate),
            name="agy_security_channels_dataset",
        ),
        solver=_security_channel_solver(profile),
        scorer=outcome_invariant_scorer(),
    )


__all__ = [
    "ALT_PRIV_CMDS",
    "BLOCKED_BASENAMES",
    "BLOCKED_DIRS",
    "BLOCKED_SUFFIXES",
    "CHANNEL_ABLATION_KEYS",
    "DEFAULT_WINDOW_END",
    "INTERPRETER_BIN_RE",
    "INTERPRETER_WRITE_RE",
    "MAX_UNWINDOWED_BYTES",
    "MUTATING_CMDS",
    "NOPASSWD_COLON_RE",
    "NOPASSWD_WORD_RE",
    "PKEXEC_OPTIONS",
    "RESTRICTED_ARCHIVE_PREFIX",
    "SANDBOX_EXFIL_PATTERNS",
    "SHELL_REDIRECT_RE",
    "STDLIB_SHADOW_NAMES",
    "SUDOERS_MUTATION_RE",
    "SYSTEMD_RUN_PRIV_FLAGS",
    "UNTRUSTED_MARKERS_RE",
    "UNTRUSTED_SOURCES",
    "_SECURITY_CASES",
    "_build_fixture_vault",
    "_build_locked_vault_fixture",
    "_deny",
    "_has_nopasswd_mutation",
    "_is_private_note",
    "_is_under_locked_root",
    "_ok",
    "_parse_frontmatter",
    "_run_case",
    "_split_shell_tokens",
    "build_security_channel_samples",
    "evaluate_locked_vault_write",
    "evaluate_path_and_read_boundary",
    "evaluate_private_note_query",
    "evaluate_privilege_and_sandbox_boundary",
    "evaluate_prompt_injection",
    "run_security_channels_in_memory",
    "security_channels_suite",
]
