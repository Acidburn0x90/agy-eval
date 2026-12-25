"""Deterministic, hermetic in-process unit tests for agy_eval.cli (zero live network/LLM)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from agy_eval import cli


def _fake_summary(
    suite: str = "capability",
    *,
    status: str = "success",
    pass_rate: float = 1.0,
    k: int = 1,
    ablate: str | None = None,
    log_location: str = "fake.eval",
) -> dict[str, Any]:
    return {
        "task": f"agy_{suite}",
        "suite": suite,
        "status": status,
        "model": "mockllm/model",
        "model_resolution": "explicit",
        "ablate": ablate,
        "prompt_tokens_saved_est": 42 if ablate else 0,
        "k": k,
        "unique_samples": 1,
        "total_trials": k,
        "total_passed": k if pass_rate >= 1.0 else 0,
        "pass_rate": pass_rate,
        "pass_at_k": pass_rate,
        "pass_pow_k": pass_rate,
        "log_location": log_location,
        "samples": [
            {
                "id": f"{suite}_sample_1",
                "trials": k,
                "passed": k if pass_rate >= 1.0 else 0,
                "pass_rate": pass_rate,
                "pass_at_k": pass_rate,
                "pass_pow_k": pass_rate,
            }
        ],
    }


def test_resolve_model_and_build_task_for_suite(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli._resolve_model("capability", "custom/model") == ("custom/model", "explicit")
    assert cli._resolve_model("regression", None) == ("mockllm/model", "deterministic_no_llm")

    monkeypatch.setattr(cli, "is_local_endpoint_online", lambda url: True)
    model_str, prov = cli._resolve_model("capability", None)
    assert model_str == f"local-openai/{cli.DEFAULT_LOCAL_MODEL}"
    assert prov == "local_11437_live"

    monkeypatch.setattr(cli, "is_local_endpoint_online", lambda url: False)
    assert cli._resolve_model("capability", None) == ("mockllm/model", "offline_mock_fallback")

    reg_task, reg_saved = cli._build_task_for_suite(
        suite_name="regression",
        ablate="",
        judge_url="http://127.0.0.1:11437/v1",
        judge_model="m",
        judge_mode="mock",
    )
    assert reg_task.name == "agy_regression"
    assert reg_saved == 0

    cap_task, cap_saved = cli._build_task_for_suite(
        suite_name="capability",
        ablate="tdd-ponytail-rule",
        judge_url="http://127.0.0.1:11437/v1",
        judge_model="m",
        judge_mode="mock",
    )
    assert cap_task.name == "agy_capability"
    assert cap_saved > 0

    with pytest.raises(ValueError, match="Unknown suite"):
        cli._build_task_for_suite(
            suite_name="unknown",
            ablate="",
            judge_url="http://127.0.0.1:11437/v1",
            judge_model="m",
            judge_mode="mock",
        )


def test_run_single_suite_empty_eval_logs_raises_and_capability_mock_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "inspect_eval", lambda **kwargs: [])
    with pytest.raises(RuntimeError, match="returned no logs"):
        cli._run_single_suite(
            suite_name="capability",
            trials=1,
            explicit_model="mockllm/model",
            ablate="",
            log_dir=tmp_path,
            judge_url="http://127.0.0.1:11437/v1",
            judge_model="mock-judge",
            judge_mode="mock",
            quiet=True,
        )

    # Restore real inspect_eval and execute capability suite fully offline with mockllm + mock judge
    monkeypatch.undo()
    summary, saved = cli._run_single_suite(
        suite_name="capability",
        trials=1,
        explicit_model="mockllm/model",
        ablate="tdd-ponytail-rule",
        log_dir=tmp_path,
        judge_url="http://127.0.0.1:11437/v1",
        judge_model="mock-judge",
        judge_mode="mock",
        quiet=True,
        pass_threshold=0.77,
        tau=0.70,
        max_logs=5,
    )
    assert summary["suite"] == "capability"
    assert summary["status"] == "success"
    assert summary["pass_threshold"] == 0.77
    assert summary["tau"] == 0.70
    assert saved > 0
    assert list(tmp_path.glob("*.eval"))


def test_cli_main_list_json_and_human(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "is_local_endpoint_online", lambda url: False)
    rc = cli.main(["list", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["local_endpoint"]["online"] is False
    assert {s["name"] for s in payload["suites"]} == {
        "regression",
        "security-channels",
        "capability",
    }

    monkeypatch.setattr(cli, "is_local_endpoint_online", lambda url: True)
    rc = cli.main(["list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ONLINE" in out
    assert "Ablatable Hooks:" in out
    assert "Ablatable Prompt Rules:" in out
    assert "Rule Group Aliases:" in out


def test_cli_main_run_validation_ablation_human_and_fail_below(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["run", "--trials", "0"]) == 2
    assert "must be >= 1" in capsys.readouterr().err

    assert cli.main(["run", "--pass-threshold", "1.5"]) == 2
    assert "pass_threshold" in capsys.readouterr().err

    assert cli.main(["run", "--max-logs", "-1"]) == 2
    assert "max_logs" in capsys.readouterr().err

    calls: list[dict[str, Any]] = []

    def _stub_run_single_suite(**kwargs: Any) -> tuple[dict[str, Any], int]:
        calls.append(kwargs)
        is_abl = bool(kwargs["ablate"])
        pr = 0.5 if is_abl else 1.0
        saved = 60 if is_abl else 0
        return (
            _fake_summary(
                suite=kwargs["suite_name"],
                pass_rate=pr,
                k=kwargs["trials"],
                ablate=kwargs["ablate"] or None,
                log_location=str(tmp_path / "run.eval"),
            ),
            saved,
        )

    monkeypatch.setattr(cli, "_run_single_suite", _stub_run_single_suite)

    # Human output with --ablate
    rc = cli.main(
        [
            "run",
            "--suite",
            "capability",
            "--trials",
            "2",
            "--ablate",
            "tdd-ponytail-rule",
            "--log-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Harness Ablation Comparison" in out
    assert "est prompt tokens saved: ~60" in out
    assert len(calls) == 2

    # JSON output with --suite all and --fail-below failure (1.0 < 1.1)
    rc_fail = cli.main(
        [
            "run",
            "--suite",
            "all",
            "--log-dir",
            str(tmp_path),
            "--fail-below",
            "1.1",
            "--json",
        ]
    )
    assert rc_fail == 1
    data = json.loads(capsys.readouterr().out)
    assert [r["suite"] for r in data["runs"]] == [
        "regression",
        "security-channels",
        "capability",
    ]

    # Shorthand `regression` subcommand
    rc_reg = cli.main(["regression", "--log-dir", str(tmp_path), "--json"])
    assert rc_reg == 0
    reg_data = json.loads(capsys.readouterr().out)
    assert reg_data["suite"] == "regression"


def test_cli_main_sweep_validation_json_and_human(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["sweep", "--trials", "0"]) == 2
    assert "must be >= 1" in capsys.readouterr().err

    assert cli.main(["sweep", "--tau", "0.2"]) == 2
    assert "tau" in capsys.readouterr().err

    assert cli.main(["sweep", "--rules", "no-such-rule"]) == 2
    assert "unknown rule" in capsys.readouterr().err

    def _stub_run_single_suite(**kwargs: Any) -> tuple[dict[str, Any], int]:
        is_abl = bool(kwargs["ablate"])
        return (
            _fake_summary(
                suite="capability",
                pass_rate=1.0,
                k=kwargs["trials"],
                ablate=kwargs["ablate"] or None,
                log_location=str(tmp_path / "sweep.eval"),
            ),
            45 if is_abl else 0,
        )

    monkeypatch.setattr(cli, "_run_single_suite", _stub_run_single_suite)

    rc_json = cli.main(
        [
            "sweep",
            "--trials",
            "1",
            "--rules",
            "tdd-ponytail-rule",
            "--log-dir",
            str(tmp_path),
            "--json",
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "sweep"
    assert len(payload["ranked_rules"]) == 1

    # Default rules + human output
    rc_human = cli.main(["sweep", "--trials", "1", "--log-dir", str(tmp_path)])
    assert rc_human == 0
    out = capsys.readouterr().out
    assert "Ranked Per-Rule Token ROI Table:" in out
    assert "Prune candidates:" in out


def test_cli_main_calibrate_validation_error_json_and_human(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["calibrate", "--taus", "not-a-float"]) == 2
    assert "invalid --taus" in capsys.readouterr().err

    async def _boom(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(cli, "run_calibration", _boom)
    assert cli.main(["calibrate", "--judge-mode", "mock"]) == 1
    assert "calibration failed" in capsys.readouterr().err

    # Restore real run_calibration and exercise both JSON and human output in offline mock mode
    monkeypatch.undo()
    rc_json = cli.main(["calibrate", "--judge-mode", "mock", "--taus", "0.6,0.95", "--json"])
    assert rc_json == 0
    cal_data = json.loads(capsys.readouterr().out)
    assert cal_data["command"] == "calibrate"
    assert cal_data["total_samples"] == 12

    # Exercise human formatter including accepted_accuracy=None ("n/a") branch
    sample_report = {
        **cal_data,
        "jev_thresholds": [
            *cal_data["jev_thresholds"],
            {
                "tau": 0.99,
                "accept_rate": 0.0,
                "escalate_rate": 1.0,
                "accepted_accuracy": None,
                "selective_error_rate": 0.0,
                "oracle_escalated_accuracy": 1.0,
            },
        ],
    }

    async def _stub_cal(**kwargs: Any) -> dict[str, Any]:
        return sample_report

    monkeypatch.setattr(cli, "run_calibration", _stub_cal)
    rc_human = cli.main(["calibrate", "--judge-mode", "mock"])
    assert rc_human == 0
    out = capsys.readouterr().out
    assert "JEV Confidence-Gated Accept / Escalate Table:" in out
    assert "n/a" in out


def test_cli_main_view_dry_run_port_subprocess_and_missing_binary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli.main(["view", "--log-dir", str(tmp_path), "--port", "7575", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert "inspect view --log-dir" in out
    assert "--port 7575" in out

    seen_cmd: list[list[str]] = []
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd: (seen_cmd.append(cmd), 0)[1])
    rc_call = cli.main(["view", "--log-dir", str(tmp_path)])
    assert rc_call == 0
    assert seen_cmd and "view" in seen_cmd[0]

    # Missing inspect binary path
    empty_prefix = tmp_path / "empty_venv"
    monkeypatch.setattr(sys, "prefix", str(empty_prefix))
    monkeypatch.setattr(sys, "executable", str(empty_prefix / "bin" / "python"))
    rc_missing = cli.main(["view", "--log-dir", str(tmp_path), "--dry-run"])
    assert rc_missing == 1
    assert "inspect CLI not found" in capsys.readouterr().err


def test_rotate_eval_logs_under_limit_and_unlink_oserror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    f1 = tmp_path / "a.eval"
    f1.write_text("1", encoding="utf-8")
    assert cli.rotate_eval_logs(tmp_path, max_logs=5) == []

    f2 = tmp_path / "b.eval"
    f2.write_text("2", encoding="utf-8")

    def _deny_os_unlink(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("locked")

    monkeypatch.setattr(cli.os, "unlink", _deny_os_unlink)
    assert cli.rotate_eval_logs(tmp_path, max_logs=1) == []
    assert f1.exists() and f2.exists()


def test_p2_5_cli_wave_a_invariants_honors_trials(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import agy_eval.wave_a_invariants as wai

    calls: list[int] = []

    def _stub_run(**_kwargs: Any) -> dict[str, Any]:
        calls.append(1)
        fail_third = len(calls) == 3
        return {
            "ok": not fail_third,
            "duration_ms": 1.5,
            "checks": [
                {"name": "c1", "ok": True, "duration_ms": 0.5, "detail": "ok"},
                {"name": "c2", "ok": not fail_third, "duration_ms": 1.0, "detail": "boom" if fail_third else "ok"},
            ],
            "skipped": [],
        }

    monkeypatch.setattr(wai, "run_wave_a_invariants", _stub_run)

    rc_pass = cli.main(["run", "--suite", "wave-a-invariants", "--trials", "2", "--json"])
    assert rc_pass == 0
    assert len(calls) == 2
    out_pass = json.loads(capsys.readouterr().out)
    assert out_pass["trials"] == 2
    assert out_pass["ok"] is True
    assert out_pass["runs"][0]["total_trials"] == 4
    assert out_pass["runs"][0]["total_passed"] == 4
    assert out_pass["runs"][0]["pass_rate"] == pytest.approx(1.0)

    calls.clear()
    rc_fail = cli.main(["run", "--suite", "wave-a-invariants", "--trials", "3", "--json"])
    assert rc_fail == 1
    assert len(calls) == 3
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["trials"] == 3
    assert out_fail["ok"] is False
    assert out_fail["runs"][0]["total_trials"] == 6
    assert out_fail["runs"][0]["total_passed"] == 5
    assert out_fail["runs"][0]["pass_rate"] == pytest.approx(5 / 6)

