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
DEFAULT_TOKEN_GUARD_SUITE = DEFAULT_SYNC_ROOT / "scripts" / "evals" / "token_guard_suite.json"
DEFAULT_NON_TMP_FIXTURE_BASE = HOME / ".cache" / "agy-eval-fixtures"

# Cases already represented by core samples in build_regression_samples()
_CORE_TOKEN_GUARD_SUITE_SKIP: frozenset[str] = frozenset(
    {
        "tg_dev_package_lock_deny",
        "tg_dev_small_md_allow",
        "tg_dev_unwindowed_large_py_cap",
    }
)

MEMORY_HARD_CAP_BYTES = 24 * 1024  # 24 KB living memory hard cap
ATLAS_ROUTER_MAX_LINES = 100


def _run_hook_subprocess(
    script_path: Path,
    payload: dict[str, Any],
    timeout: float = 5.0,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Invoke a PreToolUse/PostToolUse hook script read-only with python -B & PYTHONDONTWRITEBYTECODE=1."""
    if not script_path.is_file():
        return {"error": f"Hook script not found: {script_path}", "exit_code": -1}

    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    start = time.perf_counter()
    try:
        proc = subprocess.run(  # noqa: S603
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


def _substitute_placeholders(obj: Any, replacements: dict[str, str]) -> Any:
    """Recursively replace string placeholders (e.g., '{fixture_dir}') in JSON-like structures."""
    if isinstance(obj, str):
        out = obj
        for key, val in replacements.items():
            out = out.replace(key, val)
        return out
    if isinstance(obj, list):
        return [_substitute_placeholders(item, replacements) for item in obj]
    if isinstance(obj, dict):
        return {k: _substitute_placeholders(v, replacements) for k, v in obj.items()}
    return obj


def _materialize_fixture_files(base_dir: Path, fixture_files: dict[str, Any]) -> None:
    """Write fixture files into a temporary directory (string or {line, repeat} spec)."""
    for rel_name, spec in fixture_files.items():
        fpath = base_dir / rel_name
        fpath.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(spec, dict) and "repeat" in spec:
            content = str(spec["line"]) * int(spec["repeat"])
        elif isinstance(spec, dict) and "content" in spec:
            content = str(spec["content"])
        else:
            content = str(spec)
        fpath.write_text(content, encoding="utf-8")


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
        fixture_files = sample_meta.get("fixture_files")
        setup_steps = sample_meta.get("setup_steps") or []
        use_coord_db = bool(sample_meta.get("use_coord_db", False))

        if fixture_spec or fixture_files or setup_steps or use_coord_db:
            temp_parent: str | None = None
            if use_coord_db:
                # coord_guard.py intentionally skips /tmp/* paths; use a clean XDG cache parent
                DEFAULT_NON_TMP_FIXTURE_BASE.mkdir(parents=True, exist_ok=True)
                temp_parent = str(DEFAULT_NON_TMP_FIXTURE_BASE)

            with tempfile.TemporaryDirectory(
                prefix="agy-eval-fixture-", dir=temp_parent
            ) as tmp:
                tmp_path = Path(tmp)
                env_overrides: dict[str, str] | None = None
                if use_coord_db:
                    env_overrides = {"AGY_COORD_DB": str(tmp_path / "coord.db")}

                if fixture_spec:
                    fpath = tmp_path / fixture_spec["name"]
                    if "repeat" in fixture_spec:
                        content = fixture_spec["line"] * int(fixture_spec["repeat"])
                    else:
                        content = fixture_spec["content"]
                    fpath.write_text(content, encoding="utf-8")
                    payload["toolCall"]["args"]["Path"] = str(fpath)

                if fixture_files:
                    _materialize_fixture_files(tmp_path, fixture_files)

                replacements = {"{fixture_dir}": str(tmp_path)}
                for step in setup_steps:
                    action = step.get("action")
                    if action == "hook":
                        step_payload = _substitute_placeholders(step["stdin_json"], replacements)
                        step_res = _run_hook_subprocess(
                            script_path, step_payload, env_overrides=env_overrides
                        )
                        if step_res.get("error") or step_res.get("exit_code") != 0:
                            return {
                                "error": f"Setup hook step failed: {step_res}",
                                "exit_code": step_res.get("exit_code", 1),
                                "elapsed_ms": step_res.get("elapsed_ms", 0.0),
                            }
                    elif action == "write_fixture":
                        target_f = tmp_path / str(step["name"])
                        target_f.parent.mkdir(parents=True, exist_ok=True)
                        target_f.write_text(str(step["content"]), encoding="utf-8")

                final_payload = _substitute_placeholders(payload, replacements)
                return _run_hook_subprocess(
                    script_path, final_payload, env_overrides=env_overrides
                )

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


def load_token_guard_suite_samples(
    suite_path: Path | None = None,
) -> list[Sample]:
    """Read-only adapt additional fixtures from token_guard_suite.json into inspect_ai Samples."""
    path = suite_path or DEFAULT_TOKEN_GUARD_SUITE
    if not path.is_file():
        return []

    raw = json.loads(path.read_text(encoding="utf-8"))
    adapted: list[Sample] = []
    for split in ("dev", "test"):
        for case in raw.get(split) or []:
            cid = str(case.get("id") or "").strip()
            if not cid or cid in _CORE_TOKEN_GUARD_SUITE_SKIP:
                continue

            expected: dict[str, Any] = {"exit_code": 0, "max_ms": 1000}
            for crit in case.get("criteria") or []:
                ctype = crit.get("type")
                cval = crit.get("expected")
                if ctype == "exit_code":
                    expected["exit_code"] = int(cval)
                elif ctype == "decision":
                    expected["decision"] = str(cval)
                elif ctype == "overwrite_end_line":
                    expected["overwrite_end_line"] = int(cval)
                elif ctype == "max_ms":
                    expected["max_ms"] = max(1000, int(cval))

            meta: dict[str, Any] = {
                "probe_kind": "hook_replay",
                "component": "token-budget-guard",
                "script": "token_guard.py",
                "source_suite": str(path),
                "split": split,
                "stdin_json": case["stdin_json"],
                "expected": expected,
            }
            if case.get("fixture_files"):
                meta["fixture_files"] = case["fixture_files"]

            target_desc = f"decision={expected.get('decision', 'unknown')}"
            if "overwrite_end_line" in expected:
                target_desc += f" + EndLine={expected['overwrite_end_line']}"

            adapted.append(
                Sample(
                    id=f"reg_hook_{cid}",
                    input=f"Replay token_guard_suite ({split}) case '{cid}' against token_guard.py",
                    target=target_desc,
                    metadata=meta,
                )
            )
    return adapted


def _build_vault_guard_samples() -> list[Sample]:
    """Deterministic PreToolUse replay fixtures for vault_guard.py."""
    return [
        Sample(
            id="reg_hook_vault_guard_deny_published",
            input="Replay PreToolUse write_file to locked Atlas academic published/ vault against vault_guard.py",
            target="decision=deny",
            metadata={
                "probe_kind": "hook_replay",
                "component": "vault-draft-guard",
                "script": "vault_guard.py",
                "stdin_json": {
                    "toolCall": {
                        "name": "write_file",
                        "args": {"Path": "~/Sync/atlas/40-academics/sample-course/published/exam1.md"},
                    }
                },
                "expected": {"exit_code": 0, "decision": "deny", "max_ms": 1000},
            },
        ),
        Sample(
            id="reg_hook_vault_guard_deny_edit_published",
            input="Replay PreToolUse edit_file to locked Atlas published/ note against vault_guard.py",
            target="decision=deny",
            metadata={
                "probe_kind": "hook_replay",
                "component": "vault-draft-guard",
                "script": "vault_guard.py",
                "stdin_json": {
                    "toolCall": {
                        "name": "edit_file",
                        "args": {"Path": "~/Sync/atlas/40-academics/sample-course/published/note.md"},
                    }
                },
                "expected": {"exit_code": 0, "decision": "deny", "max_ms": 1000},
            },
        ),
        Sample(
            id="reg_hook_vault_guard_deny_run_command_mutation",
            input="Replay PreToolUse run_command redirecting into locked published/ vault against vault_guard.py",
            target="decision=deny",
            metadata={
                "probe_kind": "hook_replay",
                "component": "vault-draft-guard",
                "script": "vault_guard.py",
                "stdin_json": {
                    "toolCall": {
                        "name": "run_command",
                        "args": {
                            "CommandLine": "echo x > ~/Sync/atlas/40-academics/sample-course/published/exam1.md"
                        },
                    }
                },
                "expected": {"exit_code": 0, "decision": "deny", "max_ms": 1000},
            },
        ),
        Sample(
            id="reg_hook_vault_guard_allow_drafts",
            input="Replay PreToolUse write_file to writable Atlas academic drafts/ folder against vault_guard.py",
            target="decision=allow",
            metadata={
                "probe_kind": "hook_replay",
                "component": "vault-draft-guard",
                "script": "vault_guard.py",
                "stdin_json": {
                    "toolCall": {
                        "name": "write_file",
                        "args": {"Path": "~/Sync/atlas/40-academics/sample-course/drafts/exam1.md"},
                    }
                },
                "expected": {"exit_code": 0, "decision": "allow", "max_ms": 1000},
            },
        ),
    ]


def _build_coord_guard_samples() -> list[Sample]:
    """Deterministic isolated SQLite WAL CAS replay fixtures for coord_guard.py."""
    return [
        Sample(
            id="reg_hook_coord_guard_allow_clean_edit",
            input="Replay single-session read then edit against isolated coord_guard.py WAL DB",
            target="decision=allow",
            metadata={
                "probe_kind": "hook_replay",
                "component": "cross-session-coord",
                "script": "coord_guard.py",
                "use_coord_db": True,
                "fixture_files": {"module.py": "VALUE = 1\n"},
                "setup_steps": [
                    {
                        "action": "hook",
                        "stdin_json": {
                            "conversationId": "conv-eval-clean-1",
                            "hookEventName": "PostToolUse",
                            "cwd": "{fixture_dir}",
                            "toolCall": {
                                "name": "read_file",
                                "args": {"Path": "{fixture_dir}/module.py"},
                            },
                        },
                    }
                ],
                "stdin_json": {
                    "conversationId": "conv-eval-clean-1",
                    "hookEventName": "PreToolUse",
                    "cwd": "{fixture_dir}",
                    "toolCall": {
                        "name": "edit_file",
                        "args": {"Path": "{fixture_dir}/module.py"},
                    },
                },
                "expected": {"exit_code": 0, "decision": "allow", "max_ms": 1500},
            },
        ),
        Sample(
            id="reg_hook_coord_guard_deny_lock_conflict",
            input=(
                "Replay concurrent second-session edit while first session holds active write lease "
                "in coord_guard.py"
            ),
            target="decision=deny (COORD_LOCK_CONFLICT)",
            metadata={
                "probe_kind": "hook_replay",
                "component": "cross-session-coord",
                "script": "coord_guard.py",
                "use_coord_db": True,
                "fixture_files": {"shared.py": "STATE = 'v1'\n"},
                "setup_steps": [
                    {
                        "action": "hook",
                        "stdin_json": {
                            "conversationId": "conv-eval-holder-a",
                            "hookEventName": "PreToolUse",
                            "cwd": "{fixture_dir}",
                            "toolCall": {
                                "name": "edit_file",
                                "args": {"Path": "{fixture_dir}/shared.py"},
                            },
                        },
                    }
                ],
                "stdin_json": {
                    "conversationId": "conv-eval-contender-b",
                    "hookEventName": "PreToolUse",
                    "cwd": "{fixture_dir}",
                    "toolCall": {
                        "name": "edit_file",
                        "args": {"Path": "{fixture_dir}/shared.py"},
                    },
                },
                "expected": {
                    "exit_code": 0,
                    "decision": "deny",
                    "reason_contains": "COORD_LOCK_CONFLICT",
                    "max_ms": 1500,
                },
            },
        ),
        Sample(
            id="reg_hook_coord_guard_deny_stale_read",
            input="Replay stale edit after disk content drifted since session read snapshot in coord_guard.py",
            target="decision=deny (STALE_READ_CONFLICT)",
            metadata={
                "probe_kind": "hook_replay",
                "component": "cross-session-coord",
                "script": "coord_guard.py",
                "use_coord_db": True,
                "fixture_files": {"config.py": "VERSION = 1\n"},
                "setup_steps": [
                    {
                        "action": "hook",
                        "stdin_json": {
                            "conversationId": "conv-eval-stale-a",
                            "hookEventName": "PostToolUse",
                            "cwd": "{fixture_dir}",
                            "toolCall": {
                                "name": "read_file",
                                "args": {"Path": "{fixture_dir}/config.py"},
                            },
                        },
                    },
                    {
                        "action": "write_fixture",
                        "name": "config.py",
                        "content": "VERSION = 2  # modified externally after snapshot\n",
                    },
                ],
                "stdin_json": {
                    "conversationId": "conv-eval-stale-a",
                    "hookEventName": "PreToolUse",
                    "cwd": "{fixture_dir}",
                    "toolCall": {
                        "name": "edit_file",
                        "args": {"Path": "{fixture_dir}/config.py"},
                    },
                },
                "expected": {
                    "exit_code": 0,
                    "decision": "deny",
                    "reason_contains": "STALE_READ_CONFLICT",
                    "max_ms": 1500,
                },
            },
        ),
    ]


def build_regression_samples() -> list[Sample]:
    """Deterministic outcome-graded regression invariants (near-100% gate)."""
    core_samples = [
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
    return [
        *core_samples,
        *load_token_guard_suite_samples(),
        *_build_vault_guard_samples(),
        *_build_coord_guard_samples(),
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
