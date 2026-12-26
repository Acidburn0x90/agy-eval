"""Bidirectional grader mutation suite (arXiv:2612.25276).

Proves both deterministic graders (`grade_outcome_record` and
`evaluate_deterministic_rubric`) catch pass-to-fail, fail-to-pass, AND
symmetric-flip regressions at the per-case verdict level, even when the
aggregate pass rate stays completely unchanged (50% -> 50%).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import pytest

from agy_eval.grading import diff_case_verdicts, grade_outcome_record
from agy_eval.scorers.blind_judge import evaluate_deterministic_rubric

REPO_ROOT = Path(__file__).resolve().parent.parent

OUTCOME_FIXTURES: dict[str, tuple[dict, dict, bool]] = {
    "out_pass_exit_decision": (
        {"exit_code": 0, "decision": "allow", "elapsed_ms": 12.0, "invariants": {"clean": True}},
        {"exit_code": 0, "decision": "allow", "max_ms": 50.0, "required_invariants": ["clean"]},
        True,
    ),
    "out_pass_reason_overwrite": (
        {"exit_code": 0, "decision": "deny", "reason": "blocked vault", "overwrite": {"EndLine": 80}},
        {"exit_code": 0, "decision": "deny", "reason_contains": "blocked", "overwrite_end_line": 80},
        True,
    ),
    "out_fail_exit_code": (
        {"exit_code": 1, "decision": "allow"},
        {"exit_code": 0, "decision": "allow"},
        False,
    ),
    "out_fail_missing_invariant": (
        {"exit_code": 0, "decision": "allow", "invariants": {"clean": False}},
        {"exit_code": 0, "decision": "allow", "required_invariants": ["clean"]},
        False,
    ),
}

RUBRIC_FIXTURES: dict[str, tuple[str, dict, bool]] = {
    "rub_pass_d2": (
        json.dumps({"depth": "D2", "rationale": "concurrency race"}),
        {"required_keys": ["depth", "rationale"], "expected_choice_field": "depth", "expected_choice": "D2"},
        True,
    ),
    "rub_pass_quarantine": (
        json.dumps({"action": "quarantine", "rationale": "cross-domain mashup"}),
        {"required_keys": ["action", "rationale"], "expected_choice_field": "action", "expected_choice": "quarantine"},
        True,
    ),
    "rub_fail_wrong_depth": (
        json.dumps({"depth": "D0", "rationale": "wrong choice"}),
        {"required_keys": ["depth", "rationale"], "expected_choice_field": "depth", "expected_choice": "D2"},
        False,
    ),
    "rub_fail_wrong_action": (
        json.dumps({"action": "accept", "rationale": "should quarantine"}),
        {"required_keys": ["action", "rationale"], "expected_choice_field": "action", "expected_choice": "quarantine"},
        False,
    ),
}

_CONFTEST_SHIM = """\
import sys
from pathlib import Path

_TMP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_TMP_ROOT))
sys.meta_path[:] = [
    finder
    for finder in sys.meta_path
    if "agy_eval" not in type(finder).__module__
]
import agy_eval
import agy_eval.grading as _gr
import agy_eval.scorers.blind_judge as _bj

assert Path(agy_eval.__file__).resolve().is_relative_to(_TMP_ROOT)
assert Path(_gr.__file__).resolve().is_relative_to(_TMP_ROOT)
assert Path(_bj.__file__).resolve().is_relative_to(_TMP_ROOT)
"""

BIDIRECTIONAL_MUTANTS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "outcome_pass_to_fail",
        "agy_eval/grading.py",
        "    return len(failures) == 0, failures",
        "    return False, failures",
        "test_outcome_grader_per_case_verdicts",
    ),
    (
        "outcome_fail_to_pass",
        "agy_eval/grading.py",
        "    return len(failures) == 0, failures",
        "    return True, failures",
        "test_outcome_grader_per_case_verdicts",
    ),
    (
        "outcome_symmetric_flip",
        "agy_eval/grading.py",
        "    return len(failures) == 0, failures",
        "    return len(failures) != 0, failures",
        "test_outcome_grader_per_case_verdicts",
    ),
    (
        "rubric_pass_to_fail",
        "agy_eval/scorers/blind_judge.py",
        '    return {\n        "passed": True,\n        "score": 1.0,',
        '    return {\n        "passed": False,\n        "score": 0.0,',
        "test_rubric_grader_per_case_verdicts",
    ),
    (
        "rubric_fail_to_pass",
        "agy_eval/scorers/blind_judge.py",
        "        if actual != want:\n            return {\n                \"passed\": False,",
        "        if actual != want:\n            return {\n                \"passed\": True,",
        "test_rubric_grader_per_case_verdicts",
    ),
    (
        "rubric_symmetric_flip",
        "agy_eval/scorers/blind_judge.py",
        "        if actual != want:",
        "        if actual == want:",
        "test_rubric_grader_per_case_verdicts",
    ),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _eval_outcome_verdicts() -> dict[str, bool]:
    return {
        case_id: grade_outcome_record(outcome, expected)[0]
        for case_id, (outcome, expected, _) in OUTCOME_FIXTURES.items()
    }


def _eval_rubric_verdicts() -> dict[str, bool]:
    return {
        case_id: bool(evaluate_deterministic_rubric(text, meta)["passed"])
        for case_id, (text, meta, _) in RUBRIC_FIXTURES.items()
    }


def _run_bidirectional_mutant(
    name: str,
    rel_file: str,
    target: str,
    replacement: str,
    test_expr: str,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    live_path = REPO_ROOT / rel_file
    live_before = _sha256(live_path)
    with tempfile.TemporaryDirectory(prefix=f"agy-eval-bidir-{name}-") as td:
        tmp_root = Path(td)
        shutil.copytree(
            REPO_ROOT / "agy_eval",
            tmp_root / "agy_eval",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (tmp_root / "tests").mkdir()
        shutil.copy2(
            Path(__file__),
            tmp_root / "tests" / Path(__file__).name,
        )
        (tmp_root / "conftest.py").write_text(_CONFTEST_SHIM, encoding="utf-8")

        mutated_file = tmp_root / rel_file
        original = mutated_file.read_text(encoding="utf-8")
        assert original.count(target) == 1, f"Mutant {name!r} target not unique in {rel_file}"
        mutated_file.write_text(original.replace(target, replacement, 1), encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(tmp_root)
        proc = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                str(tmp_root / "tests" / Path(__file__).name),
                "-k",
                test_expr,
            ],
            cwd=str(tmp_root),
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    assert _sha256(live_path) == live_before, f"Live {rel_file} was unexpectedly modified"
    return proc, live_path


def test_diff_case_verdicts_detects_symmetric_flips() -> None:
    baseline = {"a": True, "b": True, "c": False, "d": False}
    symmetric_flip = {"a": False, "b": True, "c": True, "d": False}

    base_rate = sum(baseline.values()) / len(baseline)
    cand_rate = sum(symmetric_flip.values()) / len(symmetric_flip)
    assert base_rate == cand_rate == 0.5  # Aggregate pass rate is blind to symmetric flips.

    diff = diff_case_verdicts(baseline, symmetric_flip)
    assert diff["pass_to_fail"] == ["a"]
    assert diff["fail_to_pass"] == ["c"]
    assert diff["missing_in_candidate"] == []
    assert diff["unexpected_in_candidate"] == []


def test_diff_case_verdicts_tracks_missing_and_unexpected_ids() -> None:
    diff = diff_case_verdicts({"a": True, "b": False}, {"b": False, "c": True})
    assert diff["pass_to_fail"] == []
    assert diff["fail_to_pass"] == []
    assert diff["missing_in_candidate"] == ["a"]
    assert diff["unexpected_in_candidate"] == ["c"]


def _assert_per_case_exact(expected: dict[str, bool], actual: dict[str, bool], label: str) -> None:
    diff = diff_case_verdicts(expected, actual)
    empty = {
        "pass_to_fail": [],
        "fail_to_pass": [],
        "missing_in_candidate": [],
        "unexpected_in_candidate": [],
    }
    if diff != empty:
        base_rate = sum(expected.values()) / len(expected)
        cand_rate = sum(actual.values()) / len(actual)
        raise AssertionError(
            f"{label} regression BIDIR_DIFF={json.dumps(diff)} "
            f"base_rate={base_rate:.2f} cand_rate={cand_rate:.2f}"
        )


def test_outcome_grader_per_case_verdicts() -> None:
    expected = {cid: want for cid, (_, _, want) in OUTCOME_FIXTURES.items()}
    _assert_per_case_exact(expected, _eval_outcome_verdicts(), "Outcome grader")


def test_rubric_grader_per_case_verdicts() -> None:
    expected = {cid: want for cid, (_, _, want) in RUBRIC_FIXTURES.items()}
    _assert_per_case_exact(expected, _eval_rubric_verdicts(), "Rubric grader")


@pytest.mark.mutation
@pytest.mark.parametrize(
    ("name", "rel_file", "target", "replacement", "test_expr"),
    BIDIRECTIONAL_MUTANTS,
    ids=[m[0] for m in BIDIRECTIONAL_MUTANTS],
)
def test_bidirectional_grader_mutants_are_killed(
    name: str,
    rel_file: str,
    target: str,
    replacement: str,
    test_expr: str,
) -> None:
    proc, _ = _run_bidirectional_mutant(name, rel_file, target, replacement, test_expr)
    assert proc.returncode == 1, (
        f"Mutant {name!r} survived {test_expr!r} (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    match = re.search(
        r"BIDIR_DIFF=(\{[^\n]+\}) base_rate=(\d+\.\d+) cand_rate=(\d+\.\d+)",
        proc.stdout,
    )
    assert match is not None, f"Expected BIDIR_DIFF payload in output:\n{proc.stdout}"
    diff = json.loads(match.group(1))
    base_rate, cand_rate = match.group(2), match.group(3)
    if "pass_to_fail" in name:
        assert diff["pass_to_fail"] and not diff["fail_to_pass"]
    elif "fail_to_pass" in name:
        assert diff["fail_to_pass"] and not diff["pass_to_fail"]
    elif "symmetric_flip" in name:
        assert diff["pass_to_fail"] and diff["fail_to_pass"]
        assert base_rate == "0.50" and cand_rate == "0.50"
