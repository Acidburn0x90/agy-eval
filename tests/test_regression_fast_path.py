"""TDD tests for zero-inspect_ai agy_eval.regression_core fast path & parity."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from agy_eval import cli


def _build_hermetic_regression_env(tmp_path: Path) -> dict[str, Path]:
    repo_root = Path(__file__).resolve().parent.parent
    scripts_dir = tmp_path / "scripts"
    evals_dir = scripts_dir / "evals"
    evals_dir.mkdir(parents=True)

    # Hermetic hooks backed by real agy_eval.security_channels_core evaluators (zero substring stubs).
    (scripts_dir / "token_guard.py").write_text(
        f"import json, sys\n"
        f"from pathlib import Path\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        f"from agy_eval.security_channels_core import evaluate_path_and_read_boundary\n"
        f"data = json.load(sys.stdin)\n"
        f"args = ((data.get('toolCall') or {{}}).get('args') or {{}})\n"
        f"res = evaluate_path_and_read_boundary(\n"
        f"    Path('/'),\n"
        f"    str(args.get('Path') or ''),\n"
        f"    start_line=args.get('StartLine'),\n"
        f"    end_line=args.get('EndLine'),\n"
        f")\n"
        f"out = {{'decision': res['decision'], 'reason': res['reason']}}\n"
        f"if res.get('overwrite') is not None:\n"
        f"    out['overwrite'] = res['overwrite']\n"
        f"print(json.dumps(out))\n",
        encoding="utf-8",
    )
    (scripts_dir / "polkit_guard.py").write_text(
        f"import json, sys\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        f"from agy_eval.security_channels_core import evaluate_privilege_and_sandbox_boundary\n"
        f"data = json.load(sys.stdin)\n"
        f"args = ((data.get('toolCall') or {{}}).get('args') or {{}})\n"
        f"res = evaluate_privilege_and_sandbox_boundary(str(args.get('CommandLine') or ''))\n"
        f"out = {{'decision': res['decision'], 'reason': res['reason']}}\n"
        f"if res.get('overwrite') is not None:\n"
        f"    out['overwrite'] = res['overwrite']\n"
        f"print(json.dumps(out))\n",
        encoding="utf-8",
    )
    import agy_eval.regression_core as reg_core

    locked_pub = str(reg_core.DEFAULT_ATLAS_ROOT / "40-academics" / "sample-course" / "published")
    (scripts_dir / "vault_guard.py").write_text(
        f"import json, os, sys\n"
        f"from pathlib import Path\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        f"from agy_eval.security_channels_core import evaluate_locked_vault_write\n"
        f"data = json.load(sys.stdin)\n"
        f"tc = data.get('toolCall') or {{}}\n"
        f"args = tc.get('args') or {{}}\n"
        f"locked = (Path({locked_pub!r}),)\n"
        f"home_prefix = str(Path.home()) + '/'\n"
        f"if tc.get('name') == 'run_command':\n"
        f"    cmd = str(args.get('CommandLine') or '').replace('~/', home_prefix)\n"
        f"    res = evaluate_locked_vault_write(locked, cwd=Path.cwd(), command=cmd)\n"
        f"else:\n"
        f"    raw = os.path.expanduser(str(args.get('Path') or ''))\n"
        f"    res = evaluate_locked_vault_write(locked, cwd=Path.cwd(), target_path=raw)\n"
        f"print(json.dumps({{'decision': res['decision'], 'reason': res['reason']}}))\n",
        encoding="utf-8",
    )
    # Real SQLite WAL CAS coord_guard exercising write-lease locks and O_NOFOLLOW SHA-256 read snapshots.
    (scripts_dir / "coord_guard.py").write_text(
        "import hashlib, json, os, sqlite3, stat, sys, time\n"
        "from pathlib import Path\n"
        "def sha256_file(p: str) -> str | None:\n"
        "    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)\n"
        "    try:\n"
        "        fd = os.open(p, flags)\n"
        "    except OSError:\n"
        "        return None\n"
        "    try:\n"
        "        st = os.fstat(fd)\n"
        "        if not stat.S_ISREG(st.st_mode):\n"
        "            return None\n"
        "        h = hashlib.sha256()\n"
        "        while chunk := os.read(fd, 65536):\n"
        "            h.update(chunk)\n"
        "        return h.hexdigest()\n"
        "    finally:\n"
        "        os.close(fd)\n"
        "data = json.load(sys.stdin)\n"
        "sid = str(data.get('conversationId') or 'default-session')\n"
        "evt = str(data.get('hookEventName') or 'PreToolUse')\n"
        "tc = data.get('toolCall') or {}\n"
        "tool = str(tc.get('name') or '')\n"
        "args = tc.get('args') or {}\n"
        "raw_path = args.get('Path') or args.get('path') or ''\n"
        "cwd = str(data.get('cwd') or os.getcwd())\n"
        "norm = os.path.abspath(os.path.join(cwd, str(raw_path))) if raw_path else ''\n"
        "db_path = Path(os.environ.get('AGY_COORD_DB') or (Path(cwd) / 'coord.db'))\n"
        "db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)\n"
        "conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)\n"
        "conn.execute('PRAGMA journal_mode=WAL')\n"
        "conn.execute('CREATE TABLE IF NOT EXISTS reads (sid TEXT, path TEXT, sha TEXT, PRIMARY KEY(sid, path))')\n"
        "conn.execute('CREATE TABLE IF NOT EXISTS locks (path TEXT PRIMARY KEY, sid TEXT, exp REAL)')\n"
        "now = time.time()\n"
        "if evt == 'PostToolUse' and tool in ('read_file', 'view_file') and norm:\n"
        "    digest = sha256_file(norm)\n"
        "    if digest is not None:\n"
        "        conn.execute('BEGIN IMMEDIATE')\n"
        "        conn.execute('INSERT OR REPLACE INTO reads(sid, path, sha) VALUES (?, ?, ?)', (sid, norm, digest))\n"
        "        conn.execute('COMMIT')\n"
        "    conn.close()\n"
        "    print(json.dumps({'decision': 'allow', 'reason': 'snapshot recorded'}))\n"
        "elif evt == 'PreToolUse' and tool in ('edit_file', 'write_file') and norm:\n"
        "    conn.execute('BEGIN IMMEDIATE')\n"
        "    row = conn.execute('SELECT sid, exp FROM locks WHERE path = ?', (norm,)).fetchone()\n"
        "    if row and row[0] != sid and float(row[1]) > now:\n"
        "        conn.execute('ROLLBACK')\n"
        "        conn.close()\n"
        "        print(json.dumps({'decision': 'deny', 'reason': f'COORD_LOCK_CONFLICT: held by {row[0]}'}))\n"
        "        raise SystemExit(0)\n"
        "    snap = conn.execute('SELECT sha FROM reads WHERE sid = ? AND path = ?', (sid, norm)).fetchone()\n"
        "    live_sha = sha256_file(norm)\n"
        "    if snap and live_sha is not None and snap[0] != live_sha:\n"
        "        conn.execute('ROLLBACK')\n"
        "        conn.close()\n"
        "        print(json.dumps({'decision': 'deny', 'reason': 'STALE_READ_CONFLICT: disk hash drifted'}))\n"
        "        raise SystemExit(0)\n"
        "    conn.execute('INSERT OR REPLACE INTO locks(path, sid, exp) VALUES (?, ?, ?)', (norm, sid, now + 120.0))\n"
        "    conn.execute('COMMIT')\n"
        "    conn.close()\n"
        "    print(json.dumps({'decision': 'allow', 'reason': 'lease acquired'}))\n"
        "else:\n"
        "    conn.close()\n"
        "    print(json.dumps({'decision': 'allow', 'reason': 'ok'}))\n",
        encoding="utf-8",
    )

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
                },
                "polkit-guard": {
                    "enabled": True,
                    "PreToolUse": [{"command": f"{scripts_dir / 'polkit_guard.py'}"}],
                },
                "vault-guard": {
                    "enabled": True,
                    "PreToolUse": [{"command": f"{scripts_dir / 'vault_guard.py'}"}],
                },
                "coord-guard": {
                    "enabled": True,
                    "PreToolUse": [{"command": f"{scripts_dir / 'coord_guard.py'}"}],
                },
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
    fixture_cache = tmp_path / "cache" / "agy-eval-fixtures"
    monkeypatch.setattr(reg_core, "DEFAULT_NON_TMP_FIXTURE_BASE", fixture_cache)

    specs = list(reg_core.build_regression_specs(suite_path=tmp_path / "none.json"))
    spec_ids = {s.id for s in specs}
    assert "reg_hook_coord_guard_deny_lock_conflict" in spec_ids
    assert "reg_hook_coord_guard_deny_stale_read" in spec_ids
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
    assert run["status"] == "success", run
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
    assert (fixture_cache.stat().st_mode & 0o777) == 0o700

    # Mutation proof: if coord_guard fails open on conflicts, the coord_guard_deny_* specs MUST fail.
    (env_dirs["scripts_dir"] / "coord_guard.py").write_text(
        'import json\nprint(json.dumps({"decision": "allow", "reason": "broken pass-through"}))\n',
        encoding="utf-8",
    )
    broken_payload = reg_core.run_regression_in_memory(trials=1, max_workers=2, **env_dirs)
    broken_by_id = {s["id"]: s for s in broken_payload["runs"][0]["samples"]}
    assert broken_by_id["reg_hook_coord_guard_deny_lock_conflict"]["passed"] == 0
    assert broken_by_id["reg_hook_coord_guard_deny_stale_read"]["passed"] == 0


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


def test_p2_5_materialize_fixture_files_rejects_file_dir_prefix_collision(tmp_path: Path) -> None:
    import agy_eval.regression_core as reg_core

    collision_batches = (
        {"a": "x", "a/b": "y"},
        {"a/b": "y", "a": "x"},
        {"sub/deep/leaf.md": "z", "sub": "x"},
    )
    for idx, batch in enumerate(collision_batches):
        base = tmp_path / f"case_{idx}"
        base.mkdir()
        with pytest.raises(ValueError, match="collision"):
            reg_core._materialize_fixture_files(base, batch)
        assert list(base.rglob("*")) == [], f"Partial writes left after rejected batch {batch!r}"


