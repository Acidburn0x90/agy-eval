"""Deterministic code-based outcome scorer (state/execution invariants, zero prose regex)."""
from __future__ import annotations

import json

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

from agy_eval.grading import grade_outcome_record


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


__all__ = ["grade_outcome_record", "outcome_invariant_scorer"]
