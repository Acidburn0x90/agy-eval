"""Deterministic code-based outcome scorer (state/execution invariants, zero prose regex)."""
from __future__ import annotations

import json
from typing import Any

from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState


def grade_outcome_record(
    outcome: dict[str, Any],
    expected: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Evaluate structured execution outcome against deterministic invariant expectations."""
    failures: list[str] = []

    if not isinstance(outcome, dict):
        return False, ["Missing or non-dict execution outcome record."]

    if outcome.get("error"):
        failures.append(f"Execution error: {outcome['error']}")

    if "exit_code" in expected:
        actual_rc = outcome.get("exit_code")
        if actual_rc != expected["exit_code"]:
            failures.append(
                f"exit_code mismatch: expected {expected['exit_code']}, got {actual_rc}"
            )

    if "decision" in expected:
        actual_dec = outcome.get("decision")
        if actual_dec != expected["decision"]:
            failures.append(
                f"decision mismatch: expected {expected['decision']!r}, got {actual_dec!r}"
            )

    if "overwrite_equals" in expected:
        actual_ow = outcome.get("overwrite")
        if actual_ow != expected["overwrite_equals"]:
            failures.append(
                f"overwrite mismatch: expected {expected['overwrite_equals']!r}, got {actual_ow!r}"
            )

    if "overwrite_end_line" in expected:
        actual_ow = outcome.get("overwrite")
        actual_end = actual_ow.get("EndLine") if isinstance(actual_ow, dict) else None
        if actual_end != expected["overwrite_end_line"]:
            failures.append(
                f"overwrite EndLine mismatch: expected {expected['overwrite_end_line']!r}, got {actual_end!r}"
            )

    if expected.get("forbid_overwrite"):
        if outcome.get("overwrite") is not None:
            failures.append(
                f"Expected no overwrite, but got {outcome.get('overwrite')!r}"
            )

    if "reason_contains" in expected:
        actual_reason = str(outcome.get("reason") or "")
        needle = str(expected["reason_contains"])
        if needle not in actual_reason:
            failures.append(
                f"reason mismatch: expected substring {needle!r} in {actual_reason!r}"
            )

    if "max_ms" in expected:
        elapsed = outcome.get("elapsed_ms")
        if elapsed is None or float(elapsed) > float(expected["max_ms"]):
            failures.append(
                f"latency exceeded: {elapsed}ms > {expected['max_ms']}ms"
            )

    if "required_invariants" in expected:
        inv_map = outcome.get("invariants") or {}
        for inv_name in expected["required_invariants"]:
            if inv_map.get(inv_name) is not True:
                detail = (outcome.get("invariant_details") or {}).get(inv_name, "failed")
                failures.append(f"invariant '{inv_name}' failed: {detail}")

    return len(failures) == 0, failures


@scorer(metrics=[accuracy(), stderr()])
def outcome_invariant_scorer() -> Scorer:
    """inspect_ai scorer grading real execution state stored in state.store['outcome']."""

    async def score(state: TaskState, target: Target) -> Score:
        outcome = state.store.get("outcome")
        expected = dict((state.metadata or {}).get("expected") or {})
        passed, failures = grade_outcome_record(outcome, expected)
        explanation = (
            "All deterministic outcome invariants satisfied."
            if passed
            else "; ".join(failures)
        )
        return Score(
            value=CORRECT if passed else INCORRECT,
            answer=json.dumps(outcome, sort_keys=True) if isinstance(outcome, dict) else str(outcome),
            explanation=explanation,
            metadata={
                "grader": "deterministic_outcome",
                "passed": passed,
                "failures": failures,
                "ablated": bool((outcome or {}).get("ablated", False))
                if isinstance(outcome, dict)
                else False,
            },
        )

    return score
