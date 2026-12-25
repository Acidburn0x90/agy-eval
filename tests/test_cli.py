"""CLI end-to-end tests invoking ~/.local/bin/agy-eval from an unrelated cwd."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

WRAPPER = Path.home() / ".local" / "bin" / "agy-eval"
CLI_CMD = [str(WRAPPER)] if WRAPPER.is_file() else [sys.executable, "-B", "-m", "agy_eval"]
SCRIPTS_PYCACHE = (Path.home() / ".gemini" / "config" / "scripts").resolve() / "__pycache__"


def test_cli_list_json(tmp_path: Path) -> None:
    proc = subprocess.run(  # noqa: S603
        [*CLI_CMD, "list", "--json"],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    suite_names = {s["name"] for s in data["suites"]}
    assert suite_names == {"regression", "security-channels", "capability"}
    assert "token-budget-guard" in data["ablatable"]["hooks"]


@pytest.mark.live_host
def test_cli_run_regression_ablation_json_and_zero_pycache(tmp_path: Path) -> None:
    proc = subprocess.run(  # noqa: S603
        [
            *CLI_CMD,
            "run",
            "--suite",
            "regression",
            "--trials",
            "2",
            "--ablate",
            "polkit-sudo-rewrite",
            "--log-dir",
            str(tmp_path),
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
    assert data["trials"] == 2
    base_run = data["runs"][0]
    assert base_run["pass_rate"] == 1.0
    assert base_run["pass_at_k"] == 1.0
    assert base_run["pass_pow_k"] == 1.0
    assert Path(base_run["log_location"]).is_file()

    delta = data["ablation"]["deltas"][0]
    assert delta["ablated_component"] == "polkit-sudo-rewrite"
    assert delta["verdict"] == "KEEP"
    assert delta["delta_pass_rate"] == round(-2 / base_run["unique_samples"], 4)
    assert len(delta["changed_samples"]) == 2

    # Zero pollution invariant on resolved external scripts/__pycache__
    assert not SCRIPTS_PYCACHE.exists()


def test_cli_view_dry_run(tmp_path: Path) -> None:
    proc = subprocess.run(  # noqa: S603
        [*CLI_CMD, "view", "--log-dir", str(tmp_path), "--dry-run"],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "inspect view --log-dir" in proc.stdout
