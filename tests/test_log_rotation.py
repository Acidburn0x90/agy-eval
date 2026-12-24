"""TDD tests for .eval log rotation (--max-logs / AGY_EVAL_MAX_LOGS) and CLI ergonomics."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agy_eval.cli import DEFAULT_MAX_LOGS, resolve_max_logs, rotate_eval_logs

WRAPPER = Path.home() / ".local" / "bin" / "agy-eval"
CLI_CMD = [str(WRAPPER)] if WRAPPER.is_file() else [sys.executable, "-B", "-m", "agy_eval"]


def _touch_eval(directory: Path, name: str, mtime_sec: float) -> Path:
    path = directory / name
    path.write_text("dummy eval log", encoding="utf-8")
    os.utime(path, (mtime_sec, mtime_sec))
    return path


def test_rotate_eval_logs_keeps_newest_default_25_and_ignores_non_eval(tmp_path: Path) -> None:
    assert DEFAULT_MAX_LOGS == 25
    base_ts = 1_700_000_000.0
    created = [
        _touch_eval(tmp_path, f"run_{i:02d}.eval", base_ts + i * 10)
        for i in range(30)
    ]
    keep_txt = tmp_path / "notes.txt"
    keep_txt.write_text("keep", encoding="utf-8")
    subdir = tmp_path / "nested.eval"
    subdir.mkdir()

    removed = rotate_eval_logs(tmp_path)
    assert len(removed) == 5
    assert {p.name for p in removed} == {f"run_{i:02d}.eval" for i in range(5)}

    remaining_evals = sorted(p.name for p in tmp_path.glob("*.eval") if p.is_file())
    assert remaining_evals == [f"run_{i:02d}.eval" for i in range(5, 30)]
    assert keep_txt.is_file()
    assert subdir.is_dir()
    assert len(created) == 30


def test_rotate_eval_logs_env_explicit_zero_and_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_ts = 1_700_000_000.0
    for i in range(7):
        _touch_eval(tmp_path, f"log_{i:02d}.eval", base_ts + i * 10)

    monkeypatch.setenv("AGY_EVAL_MAX_LOGS", "4")
    assert resolve_max_logs(None) == 4
    removed = rotate_eval_logs(tmp_path)
    assert len(removed) == 3
    assert len(list(tmp_path.glob("*.eval"))) == 4

    # Explicit override beats env var
    assert resolve_max_logs(2) == 2
    removed2 = rotate_eval_logs(tmp_path, max_logs=2)
    assert len(removed2) == 2
    assert sorted(p.name for p in tmp_path.glob("*.eval")) == ["log_05.eval", "log_06.eval"]

    # 0 disables pruning
    assert rotate_eval_logs(tmp_path, max_logs=0) == []
    assert len(list(tmp_path.glob("*.eval"))) == 2

    # Negative values fail closed
    with pytest.raises(ValueError, match="max_logs"):
        resolve_max_logs(-1)


def test_rotate_eval_logs_rejects_symlinked_log_dir(tmp_path: Path) -> None:
    real_dir = tmp_path / "real_logs"
    real_dir.mkdir()
    base_ts = 1_700_000_000.0
    for i in range(4):
        _touch_eval(real_dir, f"keep_{i:02d}.eval", base_ts + i * 10)

    sym_dir = tmp_path / "symlink_logs"
    sym_dir.symlink_to(real_dir)

    with pytest.raises(ValueError, match="symlink"):
        rotate_eval_logs(sym_dir, max_logs=1)

    assert len(list(real_dir.glob("*.eval"))) == 4


def test_cli_and_rotate_reject_symlinked_log_dir_and_ancestors_before_resolve(tmp_path: Path) -> None:
    from agy_eval import cli

    real_parent = tmp_path / "real_parent"
    real_logs = real_parent / "nested"
    real_logs.mkdir(parents=True)
    base_ts = 1_700_000_000.0
    for i in range(4):
        _touch_eval(real_logs, f"keep_{i:02d}.eval", base_ts + i * 10)

    sym_logs = tmp_path / "sym_logs"
    sym_logs.symlink_to(real_logs)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_parent)
    via_sym_ancestor = sym_parent / "nested"

    # 1. rotate_eval_logs rejects symlinked ancestor directories too
    with pytest.raises(ValueError, match="symlink"):
        rotate_eval_logs(via_sym_ancestor, max_logs=1)

    # 2. cmd_run rejects both direct symlink and symlinked ancestor BEFORE .resolve()
    for bad_dir in (sym_logs, via_sym_ancestor):
        rc_run = cli.main(
            [
                "run",
                "--suite",
                "security-channels",
                "--log-dir",
                str(bad_dir),
                "--max-logs",
                "1",
                "--json",
            ]
        )
        assert rc_run == 2, f"Expected cmd_run exit 2 for symlink log_dir {bad_dir}"

    # 3. cmd_sweep (ablate sweep) rejects both direct symlink and symlinked ancestor BEFORE .resolve()
    for bad_dir in (sym_logs, via_sym_ancestor):
        rc_sweep = cli.main(
            [
                "sweep",
                "--k",
                "1",
                "--rules",
                "json-schema-rule",
                "--model",
                "mockllm/model",
                "--judge-mode",
                "mock",
                "--max-logs",
                "1",
                "--log-dir",
                str(bad_dir),
                "--json",
            ]
        )
        assert rc_sweep == 2, f"Expected cmd_sweep exit 2 for symlink log_dir {bad_dir}"

    assert len(list(real_logs.glob("*.eval"))) == 4



@pytest.mark.live_host
def test_cli_regression_shorthand_and_sweep_k_max_logs_and_thresholds(tmp_path: Path) -> None:
    # Seed 4 stale logs; running regression with --max-logs 2 should keep newest 2 including new run
    base_ts = 1_700_000_000.0
    for i in range(4):
        _touch_eval(tmp_path, f"old_{i:02d}.eval", base_ts + i * 10)

    proc = subprocess.run(  # noqa: S603
        [
            *CLI_CMD,
            "regression",
            "--log-dir",
            str(tmp_path),
            "--max-logs",
            "2",
            "--json",
        ],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["suite"] == "regression"
    assert data["runs"][0]["total_passed"] == 24
    assert data["runs"][0]["total_trials"] == 24
    assert len(list(tmp_path.glob("*.eval"))) == 2
    assert Path(data["runs"][0]["log_location"]).is_file()

    # Sweep with --k alias, calibrated overrides, and --max-logs 1
    sweep_dir = tmp_path / "sweep"
    proc2 = subprocess.run(  # noqa: S603
        [
            *CLI_CMD,
            "sweep",
            "--k",
            "1",
            "--rules",
            "json-schema-rule",
            "--model",
            "mockllm/model",
            "--judge-mode",
            "mock",
            "--pass-threshold",
            "0.81",
            "--tau",
            "0.75",
            "--max-logs",
            "1",
            "--log-dir",
            str(sweep_dir),
            "--json",
        ],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    sdata = json.loads(proc2.stdout)
    assert sdata["trials"] == 1
    assert sdata["pass_threshold"] == pytest.approx(0.81)
    assert sdata["tau"] == pytest.approx(0.75)
    assert len(list(sweep_dir.glob("*.eval"))) == 1
