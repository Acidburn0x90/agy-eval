"""Pure-stdlib deterministic outcome grading (zero inspect_ai import overhead)."""
from __future__ import annotations

import math
from typing import Any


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
        max_ms = float(expected["max_ms"])
        if elapsed is None or isinstance(elapsed, bool):
            val: float | None = None
        else:
            try:
                val = float(elapsed)
            except (TypeError, ValueError):
                val = None
        if val is None or not math.isfinite(val) or val < 0.0 or val > max_ms:
            failures.append(
                f"latency invalid or exceeded: {elapsed}ms (expected finite 0..{expected['max_ms']}ms)"
            )

    if "required_invariants" in expected:
        inv_map = outcome.get("invariants") or {}
        for inv_name in expected["required_invariants"]:
            if inv_map.get(inv_name) is not True:
                detail = (outcome.get("invariant_details") or {}).get(inv_name, "failed")
                failures.append(f"invariant '{inv_name}' failed: {detail}")

    return len(failures) == 0, failures


def diff_case_verdicts(
    baseline: dict[str, bool],
    candidate: dict[str, bool],
) -> dict[str, list[str]]:
    """Compare per-case boolean verdicts so symmetric flips cannot cancel out."""
    base_ids = set(baseline)
    cand_ids = set(candidate)
    common = base_ids & cand_ids
    return {
        "pass_to_fail": sorted(cid for cid in common if baseline[cid] and not candidate[cid]),
        "fail_to_pass": sorted(cid for cid in common if not baseline[cid] and candidate[cid]),
        "missing_in_candidate": sorted(base_ids - cand_ids),
        "unexpected_in_candidate": sorted(cand_ids - base_ids),
    }
