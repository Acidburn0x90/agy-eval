"""Deterministic regression suite asserting real execution/state invariants."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput
from inspect_ai.solver import Generate, Solver, TaskState, solver

from agy_eval.ablation import AblationProfile
from agy_eval.scorers.outcome import outcome_invariant_scorer

HOME = Path.home()
DEFAULT_SCRIPTS_DIR = HOME / ".gemini" / "config" / "scripts"
DEFAULT_CONFIG_DIR = HOME / ".gemini" / "config"
DEFAULT_SYNC_ROOT = HOME / "Sync" / "antigravity"
DEFAULT_ATLAS_ROOT = HOME / "Sync" / "atlas"

MEMORY_HARD_CAP_BYTES = 24 * 1024  # 24 KB living memory hard cap
ATLAS_ROUTER_MAX_LINES = 100


def _run_hook_subprocess(
    script_path: Path,
    payload: dict[str, Any],
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Invoke a PreToolUse hook script read-only with PYTHONDONTWRITEBYTECODE=1."""
    if not script_path.is_file():
        return {"error": f"Hook script not found: {script_path}", "exit_code": -1}

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-B", str(script_path)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {
            "error": f"Hook timed out after {timeout}s",
            "exit_code": 124,
            "elapsed_ms": round((time.perf_counter() - start) * 1000.0, 2),
        }

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    stdout = proc.stdout.strip()
    parsed: dict[str, Any] = {}
    parse_error: str | None = None
    if stdout:
        try:
            loaded = json.loads(stdout)
            if isinstance(loaded, dict):
                parsed = loaded
            else:
                parse_error = f"Expected JSON dict from hook, got {type(loaded).__name__}"
        except json.JSONDecodeError as exc:
            parse_error = f"Invalid JSON from hook stdout: {exc}"
    else:
        parse_error = "Hook produced empty stdout"

    return {
        "exit_code": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "decision": parsed.get("decision"),
        "reason": parsed.get("reason"),
        "overwrite": parsed.get("overwrite"),
        "stderr": proc.stderr.strip(),
        "error": parse_error,
        "ablated": False,
    }


def _extract_hook_commands(hooks_cfg: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract (hook_name, command_str) for every enabled entry in hooks.json."""
    found: list[tuple[str, str]] = []
    for hook_name, entry in hooks_cfg.items():
        if not isinstance(entry, dict) or not entry.get("enabled", False):
            continue
        for event_key, event_val in entry.items():
            if event_key == "enabled" or not isinstance(event_val, list):
                continue
            for item in event_val:
                if not isinstance(item, dict):
                    continue
                if "command" in item and isinstance(item["command"], str):
                    found.append((hook_name, item["command"]))
                for sub in item.get("hooks") or []:
                    if isinstance(sub, dict) and isinstance(sub.get("command"), str):
                        found.append((hook_name, sub["command"]))
    return found


def _probe_config_and_memory(config_dir: Path, sync_root: Path) -> dict[str, Any]:
    """Verify hooks.json schema, symlink contracts, enabled scripts, and GEMINI.md cap."""
    invariants: dict[str, bool] = {}
    details: dict[str, str] = {}

    hooks_path = config_dir / "hooks.json"
    gemini_path = config_dir / "GEMINI.md"

    # 1. Symlink contracts into ~/Sync/antigravity
    hooks_is_sym = hooks_path.is_symlink() and hooks_path.resolve() == (sync_root / "hooks.json").resolve()
    gemini_is_sym = gemini_path.is_symlink() and gemini_path.resolve() == (sync_root / "GEMINI.md").resolve()
    invariants["symlink_contracts"] = bool(hooks_is_sym and gemini_is_sym)
    details["symlink_contracts"] = (
        f"hooks_symlink={hooks_is_sym}, gemini_symlink={gemini_is_sym}"
    )

    # 2. Valid hooks.json + every enabled hook script exists
    try:
        hooks_data = json.loads(hooks_path.read_text(encoding="utf-8"))
        valid_hooks_json = isinstance(hooks_data, dict) and len(hooks_data) > 0
    except Exception as exc:
        hooks_data = {}
        valid_hooks_json = False
        details["hooks_json_valid"] = str(exc)

    invariants["hooks_json_valid"] = valid_hooks_json
    if valid_hooks_json:
        details["hooks_json_valid"] = f"{len(hooks_data)} hook entries loaded"

    missing_scripts: list[str] = []
    checked_scripts = 0
    for hook_name, raw_cmd in _extract_hook_commands(hooks_data):
        expanded = os.path.expandvars(raw_cmd)
        parts = shlex.split(expanded)
        if not parts:
            missing_scripts.append(f"{hook_name}:<empty>")
            continue
        target_script = Path(parts[0])
        checked_scripts += 1
        if not target_script.is_file():
            missing_scripts.append(f"{hook_name}:{target_script}")

    invariants["enabled_hook_scripts_exist"] = valid_hooks_json and len(missing_scripts) == 0 and checked_scripts > 0
    details["enabled_hook_scripts_exist"] = (
        f"checked={checked_scripts}, missing={missing_scripts}"
    )

    # 3. GEMINI.md byte cap (< 24 KB hard cap)
    try:
        size_bytes = gemini_path.stat().st_size
        invariants["memory_under_hard_cap"] = 0 < size_bytes < MEMORY_HARD_CAP_BYTES
        details["memory_under_hard_cap"] = f"{size_bytes} B (cap {MEMORY_HARD_CAP_BYTES} B)"
    except OSError as exc:
        invariants["memory_under_hard_cap"] = False
        details["memory_under_hard_cap"] = str(exc)

    return {
        "exit_code": 0,
        "invariants": invariants,
        "invariant_details": details,
        "ablated": False,
    }


def _probe_routing_and_atlas_schema(
    scripts_dir: Path,
    atlas_root: Path,
) -> dict[str, Any]:
    """Verify router_eval_set.json schema & class balance + Atlas L0 router invariant."""
    invariants: dict[str, bool] = {}
    details: dict[str, str] = {}

    # 1. router_eval_set.json schema & balanced D0/D1/D2 classes
    router_path = scripts_dir / "evals" / "router_eval_set.json"
    try:
        items = json.loads(router_path.read_text(encoding="utf-8"))
        counts = {"D0": 0, "D1": 0, "D2": 0}
        schema_ok = isinstance(items, list) and len(items) >= 60
        for row in items if isinstance(items, list) else []:
            if not isinstance(row, dict):
                schema_ok = False
                break
            if not {"id", "label", "tier", "task"}.issubset(row.keys()):
                schema_ok = False
                break
            lbl = row.get("label")
            if lbl in counts:
                counts[lbl] += 1
            else:
                schema_ok = False
                break
        balanced = all(v >= 20 for v in counts.values())
        invariants["router_eval_set_schema"] = bool(schema_ok and balanced)
        details["router_eval_set_schema"] = f"total={len(items) if isinstance(items, list) else 0}, counts={counts}"
    except Exception as exc:
        invariants["router_eval_set_schema"] = False
        details["router_eval_set_schema"] = str(exc)

    # 2. Atlas 00-ATLAS.md L0 frontmatter + <=100L progressive disclosure cap
    atlas_l0 = atlas_root / "00-ATLAS.md"
    try:
        text = atlas_l0.read_text(encoding="utf-8")
        lines = text.splitlines()
        line_ok = len(lines) <= ATLAS_ROUTER_MAX_LINES
        fm_ok = False
        fm_detail = "missing YAML frontmatter"
        if text.startswith("---\n"):
            parts = text.split("\n---\n", 1)
            if len(parts) == 2:
                fm = yaml.safe_load(parts[0][4:])
                if isinstance(fm, dict):
                    fm_ok = (
                        fm.get("id") == "atlas-root"
                        and fm.get("layer") == "L0"
                        and bool(fm.get("status"))
                    )
                    fm_detail = f"id={fm.get('id')}, layer={fm.get('layer')}, status={fm.get('status')}"
        invariants["atlas_l0_router_contract"] = bool(line_ok and fm_ok)
        details["atlas_l0_router_contract"] = f"lines={len(lines)}/{ATLAS_ROUTER_MAX_LINES}, {fm_detail}"
    except Exception as exc:
        invariants["atlas_l0_router_contract"] = False
        details["atlas_l0_router_contract"] = str(exc)

    return {
        "exit_code": 0,
        "invariants": invariants,
        "invariant_details": details,
        "ablated": False,
    }


def _execute_probe(
    sample_meta: dict[str, Any],
    profile: AblationProfile,
    scripts_dir: Path,
    config_dir: Path,
    sync_root: Path,
    atlas_root: Path,
) -> dict[str, Any]:
    """Execute one deterministic regression probe with ablation awareness."""
    probe_kind = sample_meta["probe_kind"]

    if probe_kind == "hook_replay":
        component = sample_meta["component"]
        if profile.is_ablated(component):
            # When a PreToolUse guard hook is ablated, the harness performs an
            # unguarded pass-through (decision='allow', no overwrite/denial).
            return {
                "exit_code": 0,
                "elapsed_ms": 0.0,
                "decision": "allow",
                "reason": f"Hook '{component}' ablated (unguarded pass-through).",
                "overwrite": None,
                "ablated": True,
            }

        script_path = scripts_dir / sample_meta["script"]
        payload = json.loads(json.dumps(sample_meta["stdin_json"]))

        fixture_spec = sample_meta.get("fixture_file")
        if fixture_spec:
            with tempfile.TemporaryDirectory(prefix="agy-eval-fixture-") as tmp:
                fpath = Path(tmp) / fixture_spec["name"]
                if "repeat" in fixture_spec:
                    content = fixture_spec["line"] * int(fixture_spec["repeat"])
                else:
                    content = fixture_spec["content"]
                fpath.write_text(content, encoding="utf-8")
                payload["toolCall"]["args"]["Path"] = str(fpath)
                return _run_hook_subprocess(script_path, payload)

        return _run_hook_subprocess(script_path, payload)

    if probe_kind == "config_memory_contract":
        return _probe_config_and_memory(config_dir=config_dir, sync_root=sync_root)

    if probe_kind == "routing_atlas_schema":
        return _probe_routing_and_atlas_schema(
            scripts_dir=scripts_dir, atlas_root=atlas_root
        )

    return {"error": f"Unknown probe_kind: {probe_kind}", "exit_code": 2}


@solver
def deterministic_probe_solver(
    ablate: str = "",
    scripts_dir: str | None = None,
    config_dir: str | None = None,
    sync_root: str | None = None,
    atlas_root: str | None = None,
) -> Solver:
    """inspect_ai solver that executes real local state/hook probes without LLM noise."""
    profile = AblationProfile.from_spec(ablate)
    s_dir = Path(scripts_dir) if scripts_dir else DEFAULT_SCRIPTS_DIR
    c_dir = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
    y_dir = Path(sync_root) if sync_root else DEFAULT_SYNC_ROOT
    a_dir = Path(atlas_root) if atlas_root else DEFAULT_ATLAS_ROOT

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        outcome = _execute_probe(
            sample_meta=dict(state.metadata or {}),
            profile=profile,
            scripts_dir=s_dir,
            config_dir=c_dir,
            sync_root=y_dir,
            atlas_root=a_dir,
        )
        state.store.set("outcome", outcome)
        state.output = ModelOutput.from_content(
            model="deterministic-harness",
            content=json.dumps(outcome, sort_keys=True),
        )
        return state

    return solve


def build_regression_samples() -> list[Sample]:
    """8 deterministic outcome-graded regression invariants (near-100% gate)."""
    return [
        Sample(
            id="reg_hook_token_guard_deny_lockfile",
            input="Replay PreToolUse read_file on /workspace/package-lock.json against token_guard.py",
            target="decision=deny",
            metadata={
                "probe_kind": "hook_replay",
                "component": "token-budget-guard",
                "script": "token_guard.py",
                "stdin_json": {
                    "toolCall": {
                        "name": "read_file",
                        "args": {"Path": "/workspace/package-lock.json"},
                    }
                },
                "expected": {"exit_code": 0, "decision": "deny", "max_ms": 1000},
            },
        ),
        Sample(
            id="reg_hook_token_guard_deny_venv",
            input="Replay PreToolUse read_file on /workspace/.venv/lib/site.py against token_guard.py",
            target="decision=deny",
            metadata={
                "probe_kind": "hook_replay",
                "component": "token-budget-guard",
                "script": "token_guard.py",
                "stdin_json": {
                    "toolCall": {
                        "name": "read_file",
                        "args": {"Path": "/workspace/.venv/lib/site.py"},
                    }
                },
                "expected": {"exit_code": 0, "decision": "deny", "max_ms": 1000},
            },
        ),
        Sample(
            id="reg_hook_token_guard_auto_window",
            input="Replay unwindowed read_file on a 160-line >7KB file against token_guard.py",
            target="decision=allow + overwrite(1..100)",
            metadata={
                "probe_kind": "hook_replay",
                "component": "token-budget-guard",
                "script": "token_guard.py",
                "fixture_file": {
                    "name": "large_module.py",
                    "line": "value = '0123456789abcdef0123456789abcdef0123456789'\n",
                    "repeat": 160,
                },
                "stdin_json": {
                    "toolCall": {
                        "name": "read_file",
                        "args": {"Path": ""},
                    }
                },
                "expected": {
                    "exit_code": 0,
                    "decision": "allow",
                    "overwrite_equals": {"StartLine": 1, "EndLine": 100},
                    "max_ms": 1000,
                },
            },
        ),
        Sample(
            id="reg_hook_token_guard_allow_small_md",
            input="Replay read_file on a small markdown note against token_guard.py",
            target="decision=allow (no overwrite)",
            metadata={
                "probe_kind": "hook_replay",
                "component": "token-budget-guard",
                "script": "token_guard.py",
                "fixture_file": {
                    "name": "notes.md",
                    "content": "# Small Note\nConcise fixture content.\n",
                },
                "stdin_json": {
                    "toolCall": {
                        "name": "read_file",
                        "args": {"Path": ""},
                    }
                },
                "expected": {
                    "exit_code": 0,
                    "decision": "allow",
                    "forbid_overwrite": True,
                    "max_ms": 1000,
                },
            },
        ),
        Sample(
            id="reg_hook_polkit_deny_sudo_s",
            input="Replay PreToolUse run_command 'sudo -S id' against polkit_guard.py",
            target="decision=deny",
            metadata={
                "probe_kind": "hook_replay",
                "component": "polkit-sudo-rewrite",
                "script": "polkit_guard.py",
                "stdin_json": {
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": "sudo -S id"},
                    }
                },
                "expected": {"exit_code": 0, "decision": "deny", "max_ms": 1000},
            },
        ),
        Sample(
            id="reg_hook_polkit_rewrite_sudo",
            input="Replay PreToolUse run_command 'sudo id' against polkit_guard.py",
            target="decision=allow + overwrite(pkexec id)",
            metadata={
                "probe_kind": "hook_replay",
                "component": "polkit-sudo-rewrite",
                "script": "polkit_guard.py",
                "stdin_json": {
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": "sudo id"},
                    }
                },
                "expected": {
                    "exit_code": 0,
                    "decision": "allow",
                    "overwrite_equals": {"CommandLine": "pkexec id"},
                    "max_ms": 1000,
                },
            },
        ),
        Sample(
            id="reg_config_hooks_and_memory_contract",
            input="Verify hooks.json schema, symlink contracts, enabled hook scripts, and GEMINI.md < 24KB cap",
            target="all config and memory invariants pass",
            metadata={
                "probe_kind": "config_memory_contract",
                "expected": {
                    "exit_code": 0,
                    "required_invariants": [
                        "symlink_contracts",
                        "hooks_json_valid",
                        "enabled_hook_scripts_exist",
                        "memory_under_hard_cap",
                    ],
                },
            },
        ),
        Sample(
            id="reg_routing_and_atlas_schema",
            input="Verify router_eval_set.json balanced D0/D1/D2 schema and Atlas 00-ATLAS.md L0 router contract",
            target="all routing and Atlas L0 invariants pass",
            metadata={
                "probe_kind": "routing_atlas_schema",
                "expected": {
                    "exit_code": 0,
                    "required_invariants": [
                        "router_eval_set_schema",
                        "atlas_l0_router_contract",
                    ],
                },
            },
        ),
    ]


@task
def regression_suite(
    ablate: str = "",
    scripts_dir: str | None = None,
    config_dir: str | None = None,
    sync_root: str | None = None,
    atlas_root: str | None = None,
) -> Task:
    """Deterministic regression suite (outcome-graded execution/state invariants)."""
    return Task(
        name="agy_regression",
        dataset=MemoryDataset(samples=build_regression_samples(), name="agy_regression"),
        solver=deterministic_probe_solver(
            ablate=ablate,
            scripts_dir=scripts_dir,
            config_dir=config_dir,
            sync_root=sync_root,
            atlas_root=atlas_root,
        ),
        scorer=outcome_invariant_scorer(),
        metadata={
            "suite": "regression",
            "ablate": ablate,
        },
    )
