"""TDD tests for zero-inspect_ai agy_eval.regression_core fast path & parity."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from agy_eval import cli


def _build_hermetic_regression_env(tmp_path: Path) -> dict[str, Path]:
    scripts_dir = tmp_path / "scripts"
    evals_dir = scripts_dir / "evals"
    evals_dir.mkdir(parents=True)

    # Minimal deterministic mock hook script handling token_guard / polkit_guard / vault_guard / coord_guard
    mock_hook = (
        "import json, sys\n"
        "data = json.load(sys.stdin)\n"
        "args = (data.get('toolCall') or {}).get('args') or {}\n"
        "path = str(args.get('Path') or '')\n"
        "cmd = str(args.get('CommandLine') or '')\n"
        "if 'package-lock' in path or '.venv' in path:\n"
        "    print(json.dumps({'decision': 'deny', 'reason': 'blocked'}))\n"
        "elif 'large_module' in path:\n"
        "    print(json.dumps({'decision': 'allow', 'overwrite': {'StartLine': 1, 'EndLine': 100}}))\n"
        "elif 'sudo -S' in cmd:\n"
        "    print(json.dumps({'decision': 'deny', 'reason': 'sudo -S blocked'}))\n"
        "elif cmd == 'sudo id':\n"
        "    print(json.dumps({'decision': 'allow', 'overwrite': {'CommandLine': 'pkexec id'}}))\n"
        "elif 'published/' in path or 'published/' in cmd:\n"
        "    print(json.dumps({'decision': 'deny', 'reason': 'locked published vault'}))\n"
        "else:\n"
        "    print(json.dumps({'decision': 'allow', 'reason': 'ok'}))\n"
    )
    for name in ("token_guard.py", "polkit_guard.py", "vault_guard.py", "coord_guard.py"):
        (scripts_dir / name).write_text(mock_hook, encoding="utf-8")

    router_items = [
        {"id": f"r_{lbl}_{i}", "label": lbl, "tier": "fast", "task": "demo"}
        for lbl in ("D0", "D1", "D2")
        for i in range(20)
    ]
    (evals_dir / "router_eval_set.json").write_text(json.dumps(router_items), encoding="utf-8")

    atlas_root = tmp_path / "atlas"
    atlas_root.mkdir()
    (atlas_root / "00-ATLAS.md").write_text(
        "---\nid: atlas-root\nlayer: L0\nstatus: active\n---\n# Atlas Root\n",
        encoding="utf-8",
    )

    sync_root = tmp_path / "sync"
    sync_root.mkdir()
    (sync_root / "hooks.json").write_text(
        json.dumps(
            {
                "token-guard": {
                    "enabled": True,
                    "PreToolUse": [{"command": f"{scripts_dir / 'token_guard.py'}"}],
                }
            }
        ),
        encoding="utf-8",
    )
    (sync_root / "GEMINI.md").write_text("# Directives\n* Clean rule.\n", encoding="utf-8")

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "hooks.json").symlink_to(sync_root / "hooks.json")
    (config_dir / "GEMINI.md").symlink_to(sync_root / "GEMINI.md")

    return {
        "scripts_dir": scripts_dir,
        "config_dir": config_dir,
        "sync_root": sync_root,
        "atlas_root": atlas_root,
    }


def test_run_regression_in_memory_hermetic_schema_and_parallel_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agy_eval.regression_core as reg_core

    env_dirs = _build_hermetic_regression_env(tmp_path)
    # Exclude coord_guard lock/stale conflict probes from simplified mock hook
    specs = [
        s
        for s in reg_core.build_regression_specs(suite_path=tmp_path / "none.json")
        if not s.id.startswith("reg_hook_coord_guard_deny_")
    ]
    monkeypatch.setattr(reg_core, "build_regression_specs", lambda: specs)

    payload = reg_core.run_regression_in_memory(
        trials=2,
        max_workers=4,
        **env_dirs,
    )
    assert payload["suite"] == "regression"
    assert payload["trials"] == 2
    assert len(payload["runs"]) == 1
    run = payload["runs"][0]
    assert run["task"] == "agy_regression"
    assert run["status"] == "success"
    assert run["suite"] == "regression"
    assert run["model"] == "mockllm/model"
    assert run["model_resolution"] == "deterministic_no_llm"
    assert run["unique_samples"] == len(specs)
    assert run["total_trials"] == len(specs) * 2
    assert run["total_passed"] == len(specs) * 2
    assert run["pass_rate"] == pytest.approx(1.0)
    assert run["pass_at_k"] == pytest.approx(1.0)
    assert run["pass_pow_k"] == pytest.approx(1.0)
    assert [s["id"] for s in run["samples"]] == [s.id for s in specs]


def test_run_regression_in_memory_fails_closed_on_empty_specs_and_uncaught_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agy_eval.regression_core as reg_core

    # 1. Empty specs -> status="error" and non-zero CLI exit even with --fail-below 0.0
    monkeypatch.setattr(reg_core, "build_regression_specs", lambda: [])
    empty_payload = reg_core.run_regression_in_memory(trials=1, max_workers=2)
    assert empty_payload["runs"][0]["status"] == "error"
    assert empty_payload["runs"][0]["pass_rate"] == pytest.approx(0.0)
    assert reg_core.main_regression(["--no-log", "--fail-below", "0.0", "--json"]) == 1

    # 2. Uncaught sample exception -> status="error" and non-zero CLI exit even with --fail-below 0.0
    fake_spec = reg_core.RegressionSpec(
        id="boom_spec",
        input="boom",
        target="pass",
        metadata={"probe_kind": "config_memory_contract", "expected": {"exit_code": 0}},
    )
    monkeypatch.setattr(reg_core, "build_regression_specs", lambda: [fake_spec])

    def _boom(**kwargs: object) -> dict[str, object]:
        raise RuntimeError("simulated probe crash")

    monkeypatch.setattr(reg_core, "_execute_probe", _boom)
    err_payload = reg_core.run_regression_in_memory(trials=1, max_workers=2)
    assert err_payload["runs"][0]["status"] == "error"
    assert err_payload["runs"][0]["total_passed"] == 0
    assert reg_core.main_regression(["--no-log", "--fail-below", "0.0", "--json"]) == 1


def test_regression_no_log_cold_dispatch_does_not_import_inspect_ai(tmp_path: Path) -> None:
    probe = tmp_path / "cold_regression_probe.py"
    probe.write_text(
        "import sys\n"
        "import agy_eval.regression_core as rc\n"
        "rc.build_regression_specs = lambda: [\n"
        "    rc.RegressionSpec(\n"
        "        id='cold_ok',\n"
        "        input='probe',\n"
        "        target='0',\n"
        "        metadata={'probe_kind': 'fake', 'expected': {'exit_code': 0}},\n"
        "    )\n"
        "]\n"
        "rc._execute_probe = lambda **kw: {'exit_code': 0}\n"
        "sys.argv = ['agy-eval', 'regression', '--trials', '1', '--fail-below', '1.0', '--no-log', '--json']\n"
        "from agy_eval.__main__ import _main\n"
        "code = _main()\n"
        "assert 'inspect_ai' not in sys.modules, 'inspect_ai was imported on regression --no-log fast path!'\n"
        "raise SystemExit(code)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-B", str(probe)],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["runs"][0]["status"] == "success"
    assert parsed["runs"][0]["pass_rate"] == pytest.approx(1.0)


def test_admit_regression_cold_cli_does_not_import_inspect_ai(tmp_path: Path) -> None:
    cand = tmp_path / "cand.md"
    cand.write_text("# Directives\n* Clean candidate rule.\n", encoding="utf-8")
    probe = tmp_path / "cold_admit_reg.py"
    probe.write_text(
        "import sys\n"
        "import agy_eval.regression_core as rc\n"
        "rc.build_regression_specs = lambda: [\n"
        "    rc.RegressionSpec(\n"
        "        id='cold_ok',\n"
        "        input='probe',\n"
        "        target='0',\n"
        "        metadata={'probe_kind': 'fake', 'expected': {'exit_code': 0}},\n"
        "    )\n"
        "]\n"
        "rc._execute_probe = lambda **kw: {'exit_code': 0}\n"
        "from agy_eval.admit import main_admit\n"
        "code = main_admit(['--candidate', sys.argv[1], '--suite', 'regression', '--json'])\n"
        "assert 'inspect_ai' not in sys.modules, 'inspect_ai imported during admit --suite regression!'\n"
        "raise SystemExit(code)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-B", str(probe), str(cand)],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["admitted"] is True
    assert parsed["suite_pass_rate"] == pytest.approx(1.0)


def test_cli_p_reg_supports_no_log_and_workers_without_writing_eval_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import agy_eval.regression_core as reg_core

    fake_spec = reg_core.RegressionSpec(
        id="cli_reg_ok",
        input="probe",
        target="0",
        metadata={"probe_kind": "fake", "expected": {"exit_code": 0}},
    )
    monkeypatch.setattr(reg_core, "build_regression_specs", lambda: [fake_spec])
    monkeypatch.setattr(reg_core, "_execute_probe", lambda **kw: {"exit_code": 0})

    log_dir = tmp_path / "logs"
    rc = cli.main(
        [
            "regression",
            "--trials",
            "1",
            "--fail-below",
            "1.0",
            "--no-log",
            "--workers",
            "2",
            "--log-dir",
            str(log_dir),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["runs"][0]["pass_rate"] == pytest.approx(1.0)
    assert not list(log_dir.glob("*.eval")) if log_dir.exists() else True


@pytest.mark.live_host
def test_live_host_regression_fast_path_parity_with_inspect_eval_and_cold_no_inspect(
    tmp_path: Path,
) -> None:
    from inspect_ai import eval as inspect_eval

    import agy_eval.regression_core as reg_core
    from agy_eval.metrics import summarize_eval_log
    from agy_eval.tasks.regression import regression_suite

    fast_payload = reg_core.run_regression_in_memory(trials=1, max_workers=4)
    fast_run = fast_payload["runs"][0]

    eval_logs = inspect_eval(
        tasks=[regression_suite()],
        model="mockllm/model",
        epochs=1,
        log_dir=str(tmp_path / "inspect_logs"),
        display="none",
        log_level="error",
    )
    inspect_run = summarize_eval_log(eval_logs[0], k=1)

    assert fast_run["task"] == inspect_run["task"] == "agy_regression"
    assert fast_run["status"] == inspect_run["status"] == "success"
    assert fast_run["unique_samples"] == inspect_run["unique_samples"] >= 24
    assert fast_run["total_trials"] == inspect_run["total_trials"]
    assert fast_run["total_passed"] == inspect_run["total_passed"]
    assert fast_run["pass_rate"] == pytest.approx(inspect_run["pass_rate"]) == pytest.approx(1.0)
    assert fast_run["pass_at_k"] == pytest.approx(inspect_run["pass_at_k"]) == pytest.approx(1.0)
    assert fast_run["pass_pow_k"] == pytest.approx(inspect_run["pass_pow_k"]) == pytest.approx(1.0)

    fast_by_id = {s["id"]: s for s in fast_run["samples"]}
    insp_by_id = {s["id"]: s for s in inspect_run["samples"]}
    assert set(fast_by_id) == set(insp_by_id)
    for sid, fast_s in fast_by_id.items():
        insp_s = insp_by_id[sid]
        assert fast_s["trials"] == insp_s["trials"]
        assert fast_s["passed"] == insp_s["passed"]
        assert fast_s["pass_rate"] == pytest.approx(insp_s["pass_rate"])
        assert fast_s["pass_at_k"] == pytest.approx(insp_s["pass_at_k"])
        assert fast_s["pass_pow_k"] == pytest.approx(insp_s["pass_pow_k"])

    # Cold-start subprocess check on live host: zero inspect_ai in sys.modules!
    cold_probe = tmp_path / "live_cold_check.py"
    cold_probe.write_text(
        "import sys\n"
        "sys.argv = ['agy-eval', 'regression', '--trials', '1', '--fail-below', '1.0', '--no-log', '--json']\n"
        "from agy_eval.__main__ import _main\n"
        "rc = _main()\n"
        "assert 'inspect_ai' not in sys.modules, f'inspect_ai leaked into sys.modules!'\n"
        "raise SystemExit(rc)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-B", str(cold_probe)],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    live_json = json.loads(proc.stdout)
    assert live_json["runs"][0]["status"] == "success"
    assert live_json["runs"][0]["pass_rate"] == pytest.approx(1.0)


def test_r2a11_stage_candidate_config_resolves_relative_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agy_eval.regression_core as reg_core

    env = _build_hermetic_regression_env(tmp_path)
    monkeypatch.chdir(tmp_path)
    rel_config = env["config_dir"].relative_to(tmp_path)
    rel_sync = env["sync_root"].relative_to(tmp_path)

    staged_dir = tmp_path / "staged_out"
    staged_c, staged_y = reg_core._stage_candidate_config(
        staged_dir,
        rel_config,
        rel_sync,
        "# Directives\n* Clean candidate memory.\n",
    )
    assert (staged_y / "hooks.json").exists(), "relative sync_root symlink broke!"
    assert (staged_c / "hooks.json").exists(), "relative config_dir hooks.json symlink broke!"
    probe = reg_core._probe_config_and_memory(staged_c, staged_y)
    assert probe["invariants"]["symlink_contracts"] is True
    assert probe["invariants"]["hooks_json_valid"] is True
    assert probe["invariants"]["enabled_hook_scripts_exist"] is True

