"""Deterministic fail-closed mutation self-test on an isolated temp copy.

Proves that flipping either the NaN/Inf logprobs guard or the HTTP-500 fail-closed
guard in agy_eval/scorers/blind_judge.py breaks the adversarial test suite, without
ever mutating live repository files in place.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_BLIND_JUDGE = REPO_ROOT / "agy_eval" / "scorers" / "blind_judge.py"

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
import agy_eval.scorers.blind_judge as _bj

assert Path(agy_eval.__file__).resolve().is_relative_to(_TMP_ROOT), (
    f"Mutation isolation broken: imported {agy_eval.__file__}"
)
assert Path(_bj.__file__).resolve().is_relative_to(_TMP_ROOT), (
    f"Mutation isolation broken: imported {_bj.__file__}"
)
"""

MUTANTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "nan_logprob_guard_flipped",
        "    if not math.isfinite(lp) or lp > 1e-6:\n        return None",
        "    if not math.isfinite(lp) or lp > 1e-6:\n        return 1.0",
        "test_parse_calibrated_logprobs_malformed_and_non_finite_fail_closed",
    ),
    (
        "http_500_fail_closed_guard_flipped",
        (
            "            return BlindJudgeResult(\n"
            "                passed=False,\n"
            "                p_pass=0.0,\n"
            '                judge_mode="live_error_fail_closed",'
        ),
        (
            "            return BlindJudgeResult(\n"
            "                passed=True,\n"
            "                p_pass=1.0,\n"
            '                judge_mode="live_error_fail_closed",'
        ),
        "test_http_5xx_fails_closed_in_live_and_auto_modes",
    ),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_mutant_check(name: str, target: str, replacement: str, test_expr: str) -> None:
    """Apply a single mutant to a temp copy and assert pytest catches it (exit 1)."""
    live_before = _sha256(LIVE_BLIND_JUDGE)
    with tempfile.TemporaryDirectory(prefix=f"agy-eval-mutant-{name}-") as td:
        tmp_root = Path(td)
        shutil.copytree(
            REPO_ROOT / "agy_eval",
            tmp_root / "agy_eval",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (tmp_root / "tests").mkdir()
        shutil.copy2(
            REPO_ROOT / "tests" / "test_adversarial_blind_judge_and_regression.py",
            tmp_root / "tests" / "test_adversarial_blind_judge_and_regression.py",
        )
        (tmp_root / "conftest.py").write_text(_CONFTEST_SHIM, encoding="utf-8")

        mutated_file = tmp_root / "agy_eval" / "scorers" / "blind_judge.py"
        original = mutated_file.read_text(encoding="utf-8")
        assert original.count(target) == 1, f"Mutant {name!r} target not unique in blind_judge.py"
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
                str(tmp_root / "tests" / "test_adversarial_blind_judge_and_regression.py"),
                "-k",
                test_expr,
            ],
            cwd=str(tmp_root),
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 1, (
            f"Mutant {name!r} was NOT killed by {test_expr!r} "
            f"(rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert "failed" in proc.stdout.lower(), (
            f"Mutant {name!r} did not produce a test failure:\n{proc.stdout}\n{proc.stderr}"
        )

    assert _sha256(LIVE_BLIND_JUDGE) == live_before, "Live blind_judge.py was unexpectedly modified"


@pytest.mark.mutation
def test_fail_closed_judge_mutants_are_killed() -> None:
    """Both NaN logprob and HTTP-500 fail-closed mutants must break the suite."""
    for name, target, replacement, test_expr in MUTANTS:
        run_mutant_check(name, target, replacement, test_expr)


def main() -> int:
    for name, target, replacement, test_expr in MUTANTS:
        run_mutant_check(name, target, replacement, test_expr)
        print(f"KILLED mutant={name} via {test_expr}")
    print(f"PASS: all {len(MUTANTS)} fail-closed judge mutants killed on temp copy (live repo untouched).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
