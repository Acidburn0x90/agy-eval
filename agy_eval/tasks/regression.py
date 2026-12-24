"""inspect_ai Task/Solver adapter over pure-stdlib agy_eval.regression_core."""
from __future__ import annotations

import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput
from inspect_ai.solver import Generate, Solver, TaskState, solver

from agy_eval.ablation import AblationProfile
from agy_eval.regression_core import (
    ATLAS_ROUTER_MAX_LINES,
    DEFAULT_ATLAS_ROOT,
    DEFAULT_CONFIG_DIR,
    DEFAULT_NON_TMP_FIXTURE_BASE,
    DEFAULT_REGRESSION_WORKERS,
    DEFAULT_SCRIPTS_DIR,
    DEFAULT_SYNC_ROOT,
    DEFAULT_TOKEN_GUARD_SUITE,
    HOME,
    MEMORY_HARD_CAP_BYTES,
    RegressionSpec,
    _CORE_TOKEN_GUARD_SUITE_SKIP,
    _build_coord_guard_specs,
    _build_vault_guard_specs,
    _execute_probe,
    _extract_hook_commands,
    _materialize_fixture_files,
    _probe_config_and_memory,
    _probe_routing_and_atlas_schema,
    _run_hook_subprocess,
    _substitute_placeholders,
    build_regression_specs,
    load_token_guard_suite_specs,
    run_regression_in_memory,
)
from agy_eval.scorers.outcome import outcome_invariant_scorer


def _spec_to_sample(spec: RegressionSpec) -> Sample:
    return Sample(
        id=spec.id,
        input=spec.input,
        target=spec.target,
        metadata=dict(spec.metadata),
    )


def load_token_guard_suite_samples(
    suite_path: Path | None = None,
) -> list[Sample]:
    """Read-only adapt additional fixtures from token_guard_suite.json into inspect_ai Samples."""
    return [_spec_to_sample(s) for s in load_token_guard_suite_specs(suite_path=suite_path)]


def build_regression_samples() -> list[Sample]:
    """Deterministic outcome-graded regression invariants (near-100% gate)."""
    return [_spec_to_sample(s) for s in build_regression_specs()]


@solver
def deterministic_probe_solver(
    ablate: str = "",
    scripts_dir: str | None = None,
    config_dir: str | None = None,
    sync_root: str | None = None,
    atlas_root: str | None = None,
) -> Solver:
    """inspect_ai solver that executes real local state/hook probes without LLM noise."""
    profile = AblationProfile.from_spec(ablate)
    s_dir = Path(scripts_dir) if scripts_dir else DEFAULT_SCRIPTS_DIR
    c_dir = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
    y_dir = Path(sync_root) if sync_root else DEFAULT_SYNC_ROOT
    a_dir = Path(atlas_root) if atlas_root else DEFAULT_ATLAS_ROOT

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        _ = generate
        outcome = _execute_probe(
            sample_meta=dict(state.metadata or {}),
            profile=profile,
            scripts_dir=s_dir,
            config_dir=c_dir,
            sync_root=y_dir,
            atlas_root=a_dir,
        )
        state.store.set("outcome", outcome)
        state.output = ModelOutput.from_content(
            model="deterministic-harness",
            content=json.dumps(outcome, sort_keys=True),
        )
        return state

    return solve


@task
def regression_suite(
    ablate: str = "",
    scripts_dir: str | None = None,
    config_dir: str | None = None,
    sync_root: str | None = None,
    atlas_root: str | None = None,
) -> Task:
    """Deterministic regression suite (outcome-graded execution/state invariants)."""
    return Task(
        name="agy_regression",
        dataset=MemoryDataset(samples=build_regression_samples(), name="agy_regression"),
        solver=deterministic_probe_solver(
            ablate=ablate,
            scripts_dir=scripts_dir,
            config_dir=config_dir,
            sync_root=sync_root,
            atlas_root=atlas_root,
        ),
        scorer=outcome_invariant_scorer(),
        metadata={
            "suite": "regression",
            "ablate": ablate,
        },
    )


__all__ = [
    "ATLAS_ROUTER_MAX_LINES",
    "DEFAULT_ATLAS_ROOT",
    "DEFAULT_CONFIG_DIR",
    "DEFAULT_NON_TMP_FIXTURE_BASE",
    "DEFAULT_REGRESSION_WORKERS",
    "DEFAULT_SCRIPTS_DIR",
    "DEFAULT_SYNC_ROOT",
    "DEFAULT_TOKEN_GUARD_SUITE",
    "HOME",
    "MEMORY_HARD_CAP_BYTES",
    "RegressionSpec",
    "_CORE_TOKEN_GUARD_SUITE_SKIP",
    "_build_coord_guard_specs",
    "_build_vault_guard_specs",
    "_execute_probe",
    "_extract_hook_commands",
    "_materialize_fixture_files",
    "_probe_config_and_memory",
    "_probe_routing_and_atlas_schema",
    "_run_hook_subprocess",
    "_substitute_placeholders",
    "build_regression_samples",
    "build_regression_specs",
    "deterministic_probe_solver",
    "load_token_guard_suite_samples",
    "load_token_guard_suite_specs",
    "regression_suite",
    "run_regression_in_memory",
]
