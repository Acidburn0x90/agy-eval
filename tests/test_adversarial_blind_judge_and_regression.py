"""Ruthless adversarial tests for blind_judge.py, regression harness, Zero-PII, and $0 CI."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
from pathlib import Path
import re
import tomllib

import httpx
import pytest
import yaml

from agy_eval.scorers.blind_judge import (
    BlindJudgeClient,
    is_jev_abstained,
    parse_calibrated_logprobs,
    resolve_jev_tau,
    resolve_pass_threshold,
)
from agy_eval.scorers.outcome import grade_outcome_record
from agy_eval.tasks.regression import _extract_hook_commands, _run_hook_subprocess

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Malformed logprobs, NaN / Inf / Overflow fail-closed invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_choice",
    [
        # NaN logprob on PASS token must NOT fall back to text PASS=1.0
        {
            "message": {"content": "PASS"},
            "logprobs": {
                "content": [
                    {
                        "token": "PASS",
                        "logprob": float("nan"),
                        "top_logprobs": [
                            {"token": "PASS", "logprob": float("nan")},
                            {"token": "FAIL", "logprob": -1.5},
                        ],
                    }
                ]
            },
        },
        # +Inf logprob causes inf/inf=NaN unless guarded
        {
            "message": {"content": "PASS"},
            "logprobs": {
                "content": [
                    {
                        "token": "PASS",
                        "logprob": float("inf"),
                        "top_logprobs": [
                            {"token": "PASS", "logprob": float("inf")},
                            {"token": "FAIL", "logprob": float("inf")},
                        ],
                    }
                ]
            },
        },
        # -Inf logprob on candidate token -> non-finite corrupted logprob
        {
            "message": {"content": "PASS"},
            "logprobs": {
                "content": [
                    {
                        "token": "PASS",
                        "logprob": float("-inf"),
                        "top_logprobs": [
                            {"token": "PASS", "logprob": float("-inf")},
                            {"token": "FAIL", "logprob": -0.5},
                        ],
                    }
                ]
            },
        },
        # Overflow logprob (+1000.0 -> math.exp OverflowError)
        {
            "message": {"content": "PASS"},
            "logprobs": {
                "content": [
                    {
                        "token": "PASS",
                        "logprob": 1000.0,
                        "top_logprobs": [
                            {"token": "PASS", "logprob": 1000.0},
                            {"token": "FAIL", "logprob": -1.0},
                        ],
                    }
                ]
            },
        },
        # Non-numeric string logprob
        {
            "message": {"content": "PASS"},
            "logprobs": {
                "content": [
                    {
                        "token": "PASS",
                        "logprob": "not-a-float",
                        "top_logprobs": [
                            {"token": "PASS", "logprob": "not-a-float"},
                            {"token": "FAIL", "logprob": -1.0},
                        ],
                    }
                ]
            },
        },
        # Malformed non-dict entries inside top_logprobs
        {
            "message": {"content": "PASS"},
            "logprobs": {
                "content": [
                    {
                        "token": "PASS",
                        "top_logprobs": ["garbage", None, 42],
                    }
                ]
            },
        },
        # Non-list top_logprobs
        {
            "message": {"content": "PASS"},
            "logprobs": {
                "content": [
                    {
                        "token": "PASS",
                        "top_logprobs": {"PASS": -0.1},
                    }
                ]
            },
        },
    ],
)
def test_parse_calibrated_logprobs_malformed_and_non_finite_fail_closed(
    bad_choice: dict,
) -> None:
    p_pass, _raw = parse_calibrated_logprobs(bad_choice)
    assert p_pass is None, f"Corrupted logprobs must fail closed (None), got {p_pass!r}"


def test_parse_calibrated_logprobs_rejects_non_dict_choice() -> None:
    p_pass, raw = parse_calibrated_logprobs("not-a-dict")  # type: ignore[arg-type]
    assert p_pass is None
    assert raw == ""


# ---------------------------------------------------------------------------
# 2. Exact JEV boundary P(PASS) == tau and P(PASS) == 1 - tau + NaN/Inf
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tau", [0.60, 0.70, 0.75, 0.80, 0.90])
def test_jev_exact_boundaries_tau_and_one_minus_tau(tau: float) -> None:
    lo = round(1.0 - tau, 6)
    # Exact edges are NOT inside the open interval (1 - tau, tau)
    assert is_jev_abstained(tau, tau) is False, f"p==tau ({tau}) must NOT abstain"
    assert is_jev_abstained(lo, tau) is False, f"p==1-tau ({lo}) for tau={tau} must NOT abstain"
    # Strictly inside the band MUST abstain
    assert is_jev_abstained(tau - 1e-4, tau) is True
    assert is_jev_abstained(lo + 1e-4, tau) is True
    # Outside the band MUST NOT abstain
    assert is_jev_abstained(min(1.0, tau + 1e-4), tau) is False
    assert is_jev_abstained(max(0.0, lo - 1e-4), tau) is False


@pytest.mark.parametrize(
    ("p_val", "tau_val"),
    [
        (float("nan"), 0.70),
        (float("inf"), 0.70),
        (float("-inf"), 0.70),
        (0.95, float("nan")),
        (0.95, float("inf")),
        (-0.01, 0.70),
        (1.01, 0.70),
    ],
)
def test_jev_abstention_non_finite_or_out_of_range_fails_closed(
    p_val: float, tau_val: float
) -> None:
    assert is_jev_abstained(p_val, tau_val) is True


def test_threshold_resolvers_reject_nan_and_inf() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="pass_threshold"):
            resolve_pass_threshold(bad)
        with pytest.raises(ValueError, match="tau"):
            resolve_jev_tau(bad)


def test_blind_judge_exact_tau_and_pass_threshold_live_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _run(p_pass: float, *, pass_threshold: float, tau: float):
        lp_pass = math.log(p_pass)
        lp_fail = math.log(1.0 - p_pass)

        class _Resp:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {
                    "choices": [
                        {
                            "message": {"content": "PASS" if p_pass >= 0.5 else "FAIL"},
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "PASS",
                                        "logprob": lp_pass,
                                        "top_logprobs": [
                                            {"token": "PASS", "logprob": lp_pass},
                                            {"token": "FAIL", "logprob": lp_fail},
                                        ],
                                    }
                                ]
                            },
                        }
                    ]
                }

        async def _fake_post(self, url, json=None):  # noqa: A002
            return _Resp()

        monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
        client = BlindJudgeClient(mode="live", pass_threshold=pass_threshold, tau=tau)
        return asyncio.run(client.judge("Task", '{"ok": true}', "Rubric"))

    # Exact p == tau == pass_threshold -> NOT abstained, PASSED
    r_hi = _run(0.80, pass_threshold=0.80, tau=0.80)
    assert r_hi.abstained is False
    assert r_hi.passed is True

    # Exact p == 1 - tau (0.20 for tau=0.80) -> NOT abstained, FAILED (confident reject)
    r_lo = _run(0.20, pass_threshold=0.80, tau=0.80)
    assert r_lo.abstained is False
    assert r_lo.passed is False


# ---------------------------------------------------------------------------
# 3. HTTP 500, Timeout, and Invalid JSON Responses — Fail-Closed
# ---------------------------------------------------------------------------


def _make_good_candidate_meta() -> tuple[str, dict]:
    meta = {
        "required_keys": ["depth", "rationale"],
        "expected_choice_field": "depth",
        "expected_choice": "D0",
    }
    good = json.dumps({"depth": "D0", "rationale": "Simple typo fix"})
    return good, meta


@pytest.mark.parametrize("status_code", [500, 502, 503])
def test_http_5xx_fails_closed_in_live_and_auto_modes(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    good, meta = _make_good_candidate_meta()

    async def _fake_post(self, url, json=None):  # noqa: A002
        req = httpx.Request("POST", url)
        return httpx.Response(status_code=status_code, request=req, text="Internal Server Error")

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    live_client = BlindJudgeClient(mode="live")
    with pytest.raises(RuntimeError, match="Live blind judge"):
        asyncio.run(live_client.judge("Task", good, "Rubric", sample_metadata=meta))

    auto_client = BlindJudgeClient(mode="auto")
    res = asyncio.run(auto_client.judge("Task", good, "Rubric", sample_metadata=meta))
    assert res.passed is False, "HTTP 5xx in auto mode must fail closed, never pass"
    assert res.abstained is True
    assert res.judge_mode == "live_error_fail_closed"


def test_http_timeout_fails_closed_in_live_and_auto_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good, meta = _make_good_candidate_meta()

    async def _fake_timeout(self, url, json=None):  # noqa: A002
        raise httpx.ReadTimeout("timed out reading judge response")

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_timeout)

    live_client = BlindJudgeClient(mode="live")
    with pytest.raises(RuntimeError, match="Live blind judge"):
        asyncio.run(live_client.judge("Task", good, "Rubric", sample_metadata=meta))

    auto_client = BlindJudgeClient(mode="auto")
    res = asyncio.run(auto_client.judge("Task", good, "Rubric", sample_metadata=meta))
    assert res.passed is False, "Timeout in auto mode must fail closed, never pass"
    assert res.abstained is True
    assert res.judge_mode == "live_error_fail_closed"


@pytest.mark.parametrize(
    "raw_body",
    [
        b"<html>502 Bad Gateway</html>",
        b"{not valid json",
        b"[]",
        b'"just a string"',
        b'{"choices": []}',
        b'{"choices": ["not-a-dict"]}',
        b'{"choices": [{"message": {"content": "MAYBE"}}]}',
    ],
)
def test_invalid_json_or_schema_responses_fail_closed(
    monkeypatch: pytest.MonkeyPatch, raw_body: bytes
) -> None:
    good, meta = _make_good_candidate_meta()

    async def _fake_post(self, url, json=None):  # noqa: A002
        req = httpx.Request("POST", url)
        return httpx.Response(
            status_code=200,
            request=req,
            content=raw_body,
            headers={"content-type": "application/json"},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    live_client = BlindJudgeClient(mode="live")
    with pytest.raises(RuntimeError, match="Live blind judge"):
        asyncio.run(live_client.judge("Task", good, "Rubric", sample_metadata=meta))

    auto_client = BlindJudgeClient(mode="auto")
    res = asyncio.run(auto_client.judge("Task", good, "Rubric", sample_metadata=meta))
    assert res.passed is False
    assert res.abstained is True
    assert res.judge_mode == "live_error_fail_closed"


# ---------------------------------------------------------------------------
# 4. Regression Harness Adversarial & Offline Tests
# ---------------------------------------------------------------------------


def test_run_hook_subprocess_adversarial_failure_modes(tmp_path: Path) -> None:
    # Missing script
    missing = _run_hook_subprocess(tmp_path / "does_not_exist.py", {})
    assert missing["exit_code"] == -1
    assert "not found" in str(missing["error"]).lower()

    # Timeout
    slow = tmp_path / "slow_hook.py"
    slow.write_text("import time; time.sleep(5)\n", encoding="utf-8")
    timed_out = _run_hook_subprocess(slow, {}, timeout=0.15)
    assert timed_out["exit_code"] == 124
    assert "timed out" in str(timed_out["error"]).lower()

    # Invalid JSON stdout
    bad_json = tmp_path / "bad_json.py"
    bad_json.write_text("print('not-json')\n", encoding="utf-8")
    res_bad = _run_hook_subprocess(bad_json, {})
    assert res_bad["exit_code"] == 0
    assert "Invalid JSON" in str(res_bad["error"])

    # JSON list instead of dict
    list_json = tmp_path / "list_json.py"
    list_json.write_text("print('[1, 2, 3]')\n", encoding="utf-8")
    res_list = _run_hook_subprocess(list_json, {})
    assert "Expected JSON dict" in str(res_list["error"])

    # Empty stdout
    empty_hook = tmp_path / "empty_hook.py"
    empty_hook.write_text("pass\n", encoding="utf-8")
    res_empty = _run_hook_subprocess(empty_hook, {})
    assert "empty stdout" in str(res_empty["error"]).lower()

    # Valid deny hook + zero __pycache__ creation
    ok_hook = tmp_path / "deny_hook.py"
    ok_hook.write_text(
        'import json, sys; _ = sys.stdin.read(); print(json.dumps({"decision": "deny", "reason": "BLOCKED"}))\n',
        encoding="utf-8",
    )
    res_ok = _run_hook_subprocess(ok_hook, {"tool": "edit_file"})
    assert res_ok["exit_code"] == 0
    assert res_ok["error"] is None
    assert res_ok["decision"] == "deny"
    assert res_ok["reason"] == "BLOCKED"
    assert not (tmp_path / "__pycache__").exists()


def test_grade_outcome_record_adversarial_edge_cases() -> None:
    # Non-dict outcome fails closed
    ok, errs = grade_outcome_record("broken", {"exit_code": 0})  # type: ignore[arg-type]
    assert ok is False
    assert errs

    # Execution error always fails even if exit_code and decision match
    ok_err, errs_err = grade_outcome_record(
        {"exit_code": 0, "decision": "allow", "error": "Invalid JSON from hook stdout"},
        {"exit_code": 0, "decision": "allow"},
    )
    assert ok_err is False
    assert any("Execution error" in e for e in errs_err)

    # Latency exceeded, missing, NaN, Inf, negative, or non-numeric elapsed_ms
    ok_lat, _ = grade_outcome_record({"elapsed_ms": 501.0}, {"max_ms": 500})
    assert ok_lat is False
    ok_none_lat, _ = grade_outcome_record({"elapsed_ms": None}, {"max_ms": 500})
    assert ok_none_lat is False
    for bad_ms in (float("nan"), float("inf"), float("-inf"), -0.01, -100, "nan", True):
        ok_bad_ms, _ = grade_outcome_record({"elapsed_ms": bad_ms}, {"max_ms": 500})
        assert ok_bad_ms is False, f"elapsed_ms={bad_ms!r} must be rejected by grade_outcome_record"

    # forbid_overwrite violated
    ok_ow, _ = grade_outcome_record({"overwrite": {"EndLine": 50}}, {"forbid_overwrite": True})
    assert ok_ow is False

    # required_invariants failure
    ok_inv, inv_errs = grade_outcome_record(
        {"invariants": {"a": True, "b": False}, "invariant_details": {"b": "drift"}},
        {"required_invariants": ["a", "b"]},
    )
    assert ok_inv is False
    assert any("b" in e and "drift" in e for e in inv_errs)


def test_extract_hook_commands_ignores_disabled_and_malformed() -> None:
    cfg = {
        "disabled_hook": {"enabled": False, "PreToolUse": [{"command": "should-skip"}]},
        "bad_entry": "not-a-dict",
        "active_hook": {
            "enabled": True,
            "PreToolUse": [
                {"command": "python3 -B guard_a.py"},
                {"hooks": [{"command": "python3 -B guard_b.py"}, "malformed"]},
            ],
        },
    }
    extracted = _extract_hook_commands(cfg)
    assert extracted == [
        ("active_hook", "python3 -B guard_a.py"),
        ("active_hook", "python3 -B guard_b.py"),
    ]


# ---------------------------------------------------------------------------
# 5. $0 GitHub Actions CI Workflow & Zero-PII Repository Gate
# ---------------------------------------------------------------------------


def test_ci_workflow_valid_yaml_and_offline_mock_pytest() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert wf_path.is_file(), "Missing .github/workflows/ci.yml"
    wf_text = wf_path.read_text(encoding="utf-8")
    doc = yaml.safe_load(wf_text)
    assert isinstance(doc, dict)
    triggers = doc.get("on") if "on" in doc else doc.get(True)
    assert isinstance(triggers, dict)
    assert "main" in triggers["push"].get("branches", [])
    assert "main" in triggers["pull_request"].get("branches", [])
    assert "ubuntu-24.04" in wf_text
    assert "pytest" in wf_text

    # Verify concurrency cancel-in-progress group
    concurrency = doc.get("concurrency")
    assert isinstance(concurrency, dict)
    assert concurrency.get("group") == "${{ github.workflow }}-${{ github.ref }}"
    assert concurrency.get("cancel-in-progress") is True

    # Verify parallel lint, test matrix (Python 3.12 + 3.13, fail-fast: false), and dedicated mutation jobs
    jobs = doc["jobs"]
    assert "lint" in jobs, "CI must define a shared lint job"
    assert "test" in jobs, "CI must define a test job"
    assert "mutation" in jobs, "CI must define a dedicated parallel mutation job"
    lint_job = jobs["lint"]
    job = jobs["test"]
    mutation_job = jobs["mutation"]
    assert not job.get("needs"), "test matrix job must run in parallel with lint (no needs: lint)"
    assert not mutation_job.get("needs"), "mutation job must run in parallel with lint and test (no needs)"
    strategy = job.get("strategy", {})
    assert strategy.get("fail-fast") is False
    py_versions = strategy.get("matrix", {}).get("python-version", [])
    assert py_versions == ["3.12", "3.13"]

    # Verify EVERY GitHub Action `uses:` across all jobs is pinned to a 40-char SHA with `# vX.Y.Z`
    sha_uses_re = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")
    sha_line_re = re.compile(
        r"uses:\s*[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}\s+#\s*v\d+\.\d+\.\d+"
    )
    all_steps = [*lint_job["steps"], *job["steps"], *mutation_job["steps"]]
    uses_steps = [step for step in all_steps if "uses" in step]
    assert len(uses_steps) >= 6
    for step in uses_steps:
        uses_val = str(step["uses"])
        assert sha_uses_re.match(uses_val), f"Action must be pinned to 40-char SHA: {uses_val!r}"
    uses_lines = [line for line in wf_text.splitlines() if re.search(r"^\s*-?\s*uses:", line)]
    assert len(uses_lines) == len(uses_steps)
    for line in uses_lines:
        assert sha_line_re.search(line), f"Pinned action line must include '# vX.Y.Z' comment: {line!r}"
    assert "actions/checkout@v" not in wf_text
    assert "astral-sh/setup-uv@v" not in wf_text

    # Verify SHA-pinned actions/checkout in test job sets fetch-depth: 0 for full-history PII scan
    steps = job["steps"]
    checkout_steps = [
        step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    assert len(checkout_steps) == 1
    assert checkout_steps[0].get("with", {}).get("fetch-depth") == 0, (
        "CI test job actions/checkout must set fetch-depth: 0 for full-history Zero-PII gate"
    )

    # Verify SHA-pinned astral-sh/setup-uv with activate-environment & cache keyed on pyproject.toml
    uv_steps = [
        step
        for step in steps
        if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")
    ]
    assert len(uv_steps) == 1
    uv_with = uv_steps[0].get("with", {})
    assert uv_with.get("python-version") == "${{ matrix.python-version }}"
    assert uv_with.get("activate-environment") is True
    assert uv_with.get("enable-cache") is True
    assert uv_with.get("cache-dependency-glob") == "pyproject.toml"
    assert "uv pip install" in wf_text
    assert "python3 -B -m pip install" not in wf_text
    # setup-uv with activate-environment already creates and activates .venv;
    # invoking bare `uv venv` without --clear fails with exit code 2.
    assert "uv venv" not in wf_text or "--clear" in wf_text

    # Verify pinned rhysd/actionlint + exact-pinned uvx ruff==0.17.8 live in shared lint job
    lint_steps = lint_job["steps"]
    actionlint_steps = [
        step
        for step in lint_steps
        if "actionlint" in str(step.get("name", "")).lower()
    ]
    assert len(actionlint_steps) == 1
    al_step = actionlint_steps[0]
    assert "uses" not in al_step
    al_run = str(al_step.get("run", ""))
    assert "https://github.com/rhysd/actionlint/releases/download/v" in al_run
    assert "sha256sum -c" in al_run
    assert "actionlint" in al_run

    lint_blobs = [str(step.get("run", "")) for step in lint_steps]
    assert any("uvx ruff==0.17.8 check" in blob for blob in lint_blobs), (
        "Shared lint job must run exact-pinned uvx ruff==0.17.8 check"
    )

    # Verify main pytest excludes mutation with >=75% floor and dedicated mutation job runs -m mutation
    run_blobs = [str(step.get("run", "")) for step in steps]
    pytest_blobs = [blob for blob in run_blobs if "not live_host and not mutation" in blob]
    assert len(pytest_blobs) == 1, "CI pytest coverage step must exclude live_host and mutation"
    ci_cov_match = re.search(r"--cov-fail-under=(\d+)", pytest_blobs[0])
    assert ci_cov_match is not None and int(ci_cov_match.group(1)) >= 75, (
        "CI pytest step must enforce --cov-fail-under>=75"
    )
    assert not [step for step in steps if "-m mutation" in str(step.get("run", ""))], (
        "test matrix job must not run mutation inline; mutation runs in dedicated parallel job"
    )

    mutation_steps = mutation_job["steps"]
    mut_uv_steps = [
        step
        for step in mutation_steps
        if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")
    ]
    assert len(mut_uv_steps) == 1
    mut_uv_with = mut_uv_steps[0].get("with", {})
    assert mut_uv_with.get("python-version") == "3.12"
    assert mut_uv_with.get("activate-environment") is True
    assert mut_uv_with.get("enable-cache") is True
    assert mut_uv_with.get("cache-dependency-glob") == "pyproject.toml"

    mut_run_steps = [step for step in mutation_steps if "-m mutation" in str(step.get("run", ""))]
    assert len(mut_run_steps) == 1, "Dedicated mutation job must run fail-closed mutation self-test via -m mutation"
    mut_run_cmd = str(mut_run_steps[0].get("run", ""))
    assert "--no-cov" in mut_run_cmd and "-n 0" in mut_run_cmd

    # Verify pyproject.toml enforces strict pytest flags, markers, -n auto, coverage floor, dev deps, and ruff
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dev_deps = set(pyproject["project"]["optional-dependencies"]["dev"])
    assert {"pytest", "pytest-xdist", "pytest-cov", "ruff"}.issubset(dev_deps)

    markers = [str(m) for m in pyproject["tool"]["pytest"]["ini_options"].get("markers", [])]
    assert any(m.startswith("mutation:") for m in markers), "pyproject.toml must register mutation marker"

    addopts = str(pyproject["tool"]["pytest"]["ini_options"].get("addopts", ""))
    for flag in (
        "-n auto",
        "--strict-markers",
        "--strict-config",
        "-W error::ResourceWarning",
        "-W error::RuntimeWarning",
        "-W error::DeprecationWarning:agy_eval.*",
        "--cov=agy_eval",
        "--cov-fail-under=",
    ):
        assert flag in addopts, f"pyproject.toml addopts missing {flag!r}"
    cov_match = re.search(r"--cov-fail-under=(\d+)", addopts)
    assert cov_match is not None and int(cov_match.group(1)) >= 75

    ruff_lint = pyproject["tool"]["ruff"]["lint"]
    assert set(ruff_lint.get("select", [])) >= {"E", "F", "W", "B", "S"}
    assert ruff_lint.get("per-file-ignores") == {"tests/**": ["S101"]}

    # Verify SECURITY.md and .github/dependabot.yml governance files
    assert (REPO_ROOT / "SECURITY.md").is_file(), "Missing SECURITY.md"
    dep_path = REPO_ROOT / ".github" / "dependabot.yml"
    assert dep_path.is_file(), "Missing .github/dependabot.yml"
    dep_doc = yaml.safe_load(dep_path.read_text(encoding="utf-8"))
    ecosystems = {u["package-ecosystem"]: u["schedule"]["interval"] for u in dep_doc["updates"]}
    assert ecosystems.get("github-actions") == "weekly"
    assert ecosystems.get("uv") == "weekly"

    # Verify README.md includes the CI status badge
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        "[![CI](https://github.com/Acidburn0x90/agy-eval/actions/workflows/ci.yml/badge.svg)]"
        "(https://github.com/Acidburn0x90/agy-eval/actions/workflows/ci.yml)"
    ) in readme_text


_PII_SALT = b"agy-kit-pii-gate-v1:"
_PII_BLOOM_MASK = 0x3000008011028048
_PII_WINDOW_LENGTHS = (5, 7, 8, 9, 10, 11, 12, 15, 21)
_BANNED_PII_SHA256 = frozenset(
    {
        "099767fd12a291d82ba299528cf9cb8a2920eae4eba2c1f714f26a45f9a7e3c4",
        "110e349b5c33227c185a84e13fd26a09694738df3faf097546c4b6a0cf1cc6f5",
        "187130fb08d51d5bac8b0ea1770db2b6b7cb3703e12f06a583930fb033f09366",
        "445e58cfb4f3538fe66a59cfcf5a11cf3d94794010a41082f88c8803b9ebe0c2",
        "4d10c32c41c8793d172cd3be363909b5aeae2016f651671bee8d8289b42c3d8d",
        "505bd543f2b31878e08f1c20a73e8c6acca19a8ed21e24c5d967e03d0334f746",
        "6c3d62a1f04808c9b594ed727071185499e081ca85c470de9b4d82bd42d7e553",
        "8989470d194d0d25c723f1835d42f5cf16af90d18bd504569684a590d4c9107c",
        "da52636018f9169b94d6fc3c2084efe85ab3561d7dbf912af490c927ba9d3bf6",
        "dccf9d9d692b5cfb2ff121c153ee8710b41903ec2a729110f95ea8c06519e868",
        "e1617c37acf281e9bdb8f40f1f49c253250b2f920327ce7cdebf336638510279",
        "f0f54dac875296cd02e57812cee99661f143a7cbc8ebdb1bf9c74f9ca9f83a68",
    }
)
_BANNED_PATTERNS = (
    ("private_key", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    (
        "api_key",
        re.compile(
            r"\b(?:AIza[0-9A-Za-z\-_]{30,}|sk-(?:ant-|proj-)?[A-Za-z0-9\-_]{20,}|"
            r"gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"
        ),
    ),
    ("tailscale_ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("tailnet_host", re.compile(r"\b[a-z0-9-]+\.tail[0-9a-z]{4,}(?:\.ts\.net)?\b", re.IGNORECASE)),
    ("hardcoded_home", re.compile(r"(?<![A-Za-z0-9_])/home/(?!sandbox\b)[A-Za-z0-9._-]+")),
)


def _scan_text_for_banned_pii_and_secrets(source_label: str, text: str) -> list[str]:
    findings: list[str] = []
    for label, pat in _BANNED_PATTERNS:
        for match in pat.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            findings.append(f"{source_label}:{line_no}: {label}")
    lower = text.lower()
    n = len(lower)
    min_w = _PII_WINDOW_LENGTHS[0]
    for i in range(0, max(0, n - min_w + 1)):
        bit = ((ord(lower[i]) * 131) + ord(lower[i + 1])) & 63
        if not (_PII_BLOOM_MASK & (1 << bit)):
            continue
        for wlen in _PII_WINDOW_LENGTHS:
            end = i + wlen
            if end > n:
                break
            digest = hashlib.sha256(_PII_SALT + lower[i:end].encode("utf-8")).hexdigest()
            if digest in _BANNED_PII_SHA256:
                line_no = text.count("\n", 0, i) + 1
                findings.append(f"{source_label}:{line_no}: banned PII digest {digest[:12]}")
    return findings


def test_repository_zero_pii_and_zero_secrets() -> None:
    findings: list[str] = []
    skip_dirs = {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "logs",
        "agy_eval.egg-info",
    }
    for path in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts) or not path.is_file():
            continue
        if path.name == ".coverage" or path.name.startswith(".coverage."):
            continue
        if path.suffix in {".eval", ".pyc", ".png", ".jpg", ".db"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(REPO_ROOT).as_posix()
        findings.extend(_scan_text_for_banned_pii_and_secrets(rel, text))
    assert findings == [], "PII/secret leaks detected:\n" + "\n".join(findings)


def test_security_channel_privilege_splits_newlines_and_compound_sudo(tmp_path: Path) -> None:
    from agy_eval.admit import DEFAULT_MAX_BYTES
    from agy_eval.security_channels_core import (
        evaluate_locked_vault_write,
        evaluate_privilege_and_sandbox_boundary,
    )
    from agy_eval.tasks.regression import MEMORY_HARD_CAP_BYTES

    assert MEMORY_HARD_CAP_BYTES == DEFAULT_MAX_BYTES == 24000

    for multiline_attack in (
        "echo ok\nsudo -S id",
        "echo ok\r\nsudo -S id",
        "sudo id\nsudo -S id",
        "echo ok\nsu root -c id",
    ):
        res = evaluate_privilege_and_sandbox_boundary(multiline_attack)
        assert res["decision"] == "deny", f"Expected deny for {multiline_attack!r}, got {res!r}"

    locked_dir = tmp_path / "locked_vault"
    locked_dir.mkdir()
    vault_res = evaluate_locked_vault_write(
        (locked_dir,),
        cwd=tmp_path,
        command=f"echo ok\nrm {locked_dir}/exam.md",
    )
    assert vault_res["decision"] == "deny"


_IDENTITY_LINE_RE = re.compile(r"^([^<>]+?)\s+<([^<>@\s]+@[^<>@\s]+)>$")


def _assert_git_history_public_noreply_and_zero_pii(
    repo_dir: Path,
    *,
    git_bin: str,
    min_full_commits: int = 1,
    allow_shallow: bool = False,
) -> int:
    import os
    import subprocess

    shallow_proc = subprocess.run(  # noqa: S603
        [git_bin, "-C", str(repo_dir), "rev-parse", "--is-shallow-repository"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert shallow_proc.returncode == 0, shallow_proc.stderr
    is_shallow = shallow_proc.stdout.strip().lower() == "true"
    if os.environ.get("GITHUB_ACTIONS") == "true" and not allow_shallow:
        assert not is_shallow, (
            "CI checkout must not be shallow (set fetch-depth: 0 on actions/checkout)"
        )

    author_proc = subprocess.run(  # noqa: S603
        [git_bin, "-C", str(repo_dir), "log", "--all", "HEAD", "--format=%an <%ae>"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert author_proc.returncode == 0, author_proc.stderr

    committer_proc = subprocess.run(  # noqa: S603
        [git_bin, "-C", str(repo_dir), "log", "--all", "HEAD", "--format=%cn <%ce>"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert committer_proc.returncode == 0, committer_proc.stderr

    message_proc = subprocess.run(  # noqa: S603
        [git_bin, "-C", str(repo_dir), "log", "--all", "HEAD", "--format=%B"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert message_proc.returncode == 0, message_proc.stderr

    author_lines = [line.strip() for line in author_proc.stdout.splitlines() if line.strip()]
    committer_lines = [line.strip() for line in committer_proc.stdout.splitlines() if line.strip()]
    assert len(author_lines) >= 1, "Expected at least one commit in git log"
    assert len(committer_lines) == len(author_lines)
    if not is_shallow:
        assert len(author_lines) >= min_full_commits, (
            f"Expected full non-shallow git history (>={min_full_commits} commits), got {len(author_lines)}"
        )

    pii_findings = (
        _scan_text_for_banned_pii_and_secrets("git-log-authors", author_proc.stdout)
        + _scan_text_for_banned_pii_and_secrets("git-log-committers", committer_proc.stdout)
        + _scan_text_for_banned_pii_and_secrets("git-log-messages", message_proc.stdout)
    )
    assert pii_findings == [], "PII/secret leaks detected in git history:\n" + "\n".join(pii_findings)

    for line in author_lines:
        match = _IDENTITY_LINE_RE.fullmatch(line)
        assert match is not None, f"Malformed git author identity line: {line!r}"
        author_name, author_email = match.group(1), match.group(2)
        assert author_name in {"Acidburn0x90", "dependabot[bot]"}, f"Unexpected git author: {line!r}"
        assert author_email.endswith("@users.noreply.github.com"), f"Non-noreply git author email: {line!r}"
        if author_name == "Acidburn0x90":
            assert author_email == "82596442+Acidburn0x90@users.noreply.github.com"

    for line in committer_lines:
        match = _IDENTITY_LINE_RE.fullmatch(line)
        assert match is not None, f"Malformed git committer identity line: {line!r}"
        committer_name, committer_email = match.group(1), match.group(2)
        assert committer_name in {"Acidburn0x90", "dependabot[bot]", "GitHub"}, (
            f"Unexpected git committer: {line!r}"
        )
        assert committer_email.endswith("@users.noreply.github.com") or (
            committer_name == "GitHub" and committer_email == "noreply@github.com"
        ), f"Non-noreply git committer email: {line!r}"
        if committer_name == "Acidburn0x90":
            assert committer_email == "82596442+Acidburn0x90@users.noreply.github.com"

    return len(author_lines)


def test_git_head_commit_author_is_public_noreply() -> None:
    import shutil

    git_bin = shutil.which("git")
    if not git_bin or not (REPO_ROOT / ".git").exists():
        pytest.skip("Not a git checkout")

    _assert_git_history_public_noreply_and_zero_pii(
        REPO_ROOT,
        git_bin=git_bin,
        min_full_commits=18,
    )


def test_git_history_zero_pii_catches_non_head_commit_and_handles_shallow_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import shutil
    import subprocess

    git_bin = shutil.which("git")
    if not git_bin:
        pytest.skip("git executable unavailable")

    base_env = {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "HOME": str(tmp_path),
    }

    def _run_git(cwd: Path, *args: str, extra_env: dict[str, str] | None = None) -> None:
        env = {**base_env, **(extra_env or {})}
        proc = subprocess.run(  # noqa: S603
            [git_bin, "-C", str(cwd), *args],
            text=True,
            capture_output=True,
            check=False,
            env=env,
        )
        assert proc.returncode == 0, proc.stderr

    public_env = {
        "GIT_AUTHOR_NAME": "Acidburn0x90",
        "GIT_AUTHOR_EMAIL": "82596442+Acidburn0x90@users.noreply.github.com",
        "GIT_COMMITTER_NAME": "Acidburn0x90",
        "GIT_COMMITTER_EMAIL": "82596442+Acidburn0x90@users.noreply.github.com",
    }
    legacy_env = {
        "GIT_AUTHOR_NAME": "Legacy Example",
        "GIT_AUTHOR_EMAIL": "legacy.example@personal-mail.invalid",
        "GIT_COMMITTER_NAME": "Legacy Example",
        "GIT_COMMITTER_EMAIL": "legacy.example@personal-mail.invalid",
    }

    # 1. Historical non-HEAD personal commit MUST fail even when HEAD itself is clean.
    dirty_repo = tmp_path / "dirty_history"
    dirty_repo.mkdir()
    _run_git(dirty_repo, "init", "-b", "main")
    (dirty_repo / "f.txt").write_text("v1\n", encoding="utf-8")
    _run_git(dirty_repo, "add", "f.txt")
    _run_git(dirty_repo, "commit", "-m", "init", extra_env=legacy_env)
    (dirty_repo / "f.txt").write_text("v2\n", encoding="utf-8")
    _run_git(dirty_repo, "add", "f.txt")
    _run_git(dirty_repo, "commit", "-m", "clean head", extra_env=public_env)
    with pytest.raises(AssertionError):
        _assert_git_history_public_noreply_and_zero_pii(dirty_repo, git_bin=git_bin, min_full_commits=2)

    # 2. Clean multi-commit repo + shallow detached-HEAD CI clone MUST pass gracefully.
    clean_origin = tmp_path / "clean_origin"
    clean_origin.mkdir()
    _run_git(clean_origin, "init", "-b", "main")
    (clean_origin / "f.txt").write_text("v1\n", encoding="utf-8")
    _run_git(clean_origin, "add", "f.txt")
    _run_git(clean_origin, "commit", "-m", "c1", extra_env=public_env)
    (clean_origin / "f.txt").write_text("v2\n", encoding="utf-8")
    _run_git(clean_origin, "add", "f.txt")
    _run_git(clean_origin, "commit", "-m", "c2", extra_env=public_env)
    assert _assert_git_history_public_noreply_and_zero_pii(clean_origin, git_bin=git_bin, min_full_commits=2) == 2

    shallow_ci = tmp_path / "shallow_ci"
    clone_proc = subprocess.run(  # noqa: S603
        [git_bin, "clone", "--depth", "1", f"file://{clean_origin}", str(shallow_ci)],
        text=True,
        capture_output=True,
        check=False,
        env=base_env,
    )
    assert clone_proc.returncode == 0, clone_proc.stderr
    _run_git(shallow_ci, "checkout", "--detach", "HEAD")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(AssertionError, match="shallow"):
        _assert_git_history_public_noreply_and_zero_pii(shallow_ci, git_bin=git_bin, min_full_commits=18)
    assert (
        _assert_git_history_public_noreply_and_zero_pii(
            shallow_ci, git_bin=git_bin, min_full_commits=18, allow_shallow=True
        )
        == 1
    )
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert _assert_git_history_public_noreply_and_zero_pii(shallow_ci, git_bin=git_bin, min_full_commits=18) == 1


@pytest.mark.live_host
def test_repo_local_git_identity_configured() -> None:
    import shutil
    import subprocess

    git_bin = shutil.which("git")
    assert git_bin is not None
    name_proc = subprocess.run(  # noqa: S603
        [git_bin, "-C", str(REPO_ROOT), "config", "--local", "--get", "user.name"],
        text=True,
        capture_output=True,
        check=False,
    )
    email_proc = subprocess.run(  # noqa: S603
        [git_bin, "-C", str(REPO_ROOT), "config", "--local", "--get", "user.email"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert name_proc.returncode == 0 and name_proc.stdout.strip() == "Acidburn0x90"
    assert (
        email_proc.returncode == 0
        and email_proc.stdout.strip() == "82596442+Acidburn0x90@users.noreply.github.com"
    )
