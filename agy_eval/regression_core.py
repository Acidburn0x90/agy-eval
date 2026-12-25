"""Pure-stdlib (+ PyYAML) deterministic regression runner with zero inspect_ai imports."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from math import comb
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

import yaml

from agy_eval import __version__
from agy_eval.ablation import AblationProfile
from agy_eval.grading import grade_outcome_record

HOME = Path.home()
DEFAULT_SCRIPTS_DIR = HOME / ".gemini" / "config" / "scripts"
DEFAULT_CONFIG_DIR = HOME / ".gemini" / "config"


def _default_sync_root() -> Path:
    env_sync = os.environ.get("AGY_SYNC_ROOT", "").strip()
    if env_sync:
        return Path(env_sync).expanduser()
    env_scripts = os.environ.get("AGY_EXTERNAL_SCRIPTS_DIR", "").strip()
    if env_scripts:
        return Path(env_scripts).expanduser().parent
    hooks_link = DEFAULT_CONFIG_DIR / "hooks.json"
    if hooks_link.is_symlink():
        return hooks_link.resolve().parent
    return DEFAULT_CONFIG_DIR


def _default_atlas_root(sync_root: Path) -> Path:
    env_atlas = os.environ.get("AGY_ATLAS_ROOT", "").strip()
    if env_atlas:
        return Path(env_atlas).expanduser()
    sibling = sync_root.parent / "atlas"
    if sibling.is_dir():
        return sibling
    return DEFAULT_CONFIG_DIR / "atlas"


DEFAULT_SYNC_ROOT = _default_sync_root()
DEFAULT_ATLAS_ROOT = _default_atlas_root(DEFAULT_SYNC_ROOT)
DEFAULT_TOKEN_GUARD_SUITE = DEFAULT_SCRIPTS_DIR / "evals" / "token_guard_suite.json"
DEFAULT_NON_TMP_FIXTURE_BASE = HOME / ".cache" / "agy-eval-fixtures"

# Cases already represented by core samples in build_regression_specs()
_CORE_TOKEN_GUARD_SUITE_SKIP: frozenset[str] = frozenset(
    {
        "tg_dev_package_lock_deny",
        "tg_dev_small_md_allow",
        "tg_dev_unwindowed_large_py_cap",
    }
)

MEMORY_HARD_CAP_BYTES = 24000  # 24 KB living memory hard cap (aligned with admit DEFAULT_MAX_BYTES)
ATLAS_ROUTER_MAX_LINES = 100
DEFAULT_REGRESSION_WORKERS = 4


@dataclass(frozen=True)
class RegressionSpec:
    """Pure-stdlib regression sample specification (attribute-compatible with inspect_ai Sample)."""

    id: str
    input: str
    target: str
    metadata: dict[str, Any]


def _pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - (comb(n - c, k) / comb(n, k))


def _pass_pow_k(n: int, c: int, k: int) -> float:
    if c < k:
        return 0.0
    return comb(c, k) / comb(n, k)


def _binomial_pass_pow_k(n: int, c: int, k: int) -> float:
    return (c / n) ** k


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

    # 1. Symlink contracts into sync_root
    hooks_is_sym = hooks_path.is_symlink() and hooks_path.resolve() == (sync_root / "hooks.json").resolve()
    gemini_is_sym = gemini_path.is_symlink() and gemini_path.resolve() == (sync_root / "GEMINI.md").resolve()
    invariants["symlink_contracts"] = bool(hooks_is_sym and gemini_is_sym)
    details["symlink_contracts"] = f"hooks_symlink={hooks_is_sym}, gemini_symlink={gemini_is_sym}"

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

    invariants["enabled_hook_scripts_exist"] = (
        valid_hooks_json and len(missing_scripts) == 0 and checked_scripts > 0
    )
    details["enabled_hook_scripts_exist"] = f"checked={checked_scripts}, missing={missing_scripts}"

    # 3. GEMINI.md byte cap (<= 24000 B hard cap, aligned with agy-eval admit)
    try:
        size_bytes = gemini_path.stat().st_size
        invariants["memory_under_hard_cap"] = 0 < size_bytes <= MEMORY_HARD_CAP_BYTES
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
        details["router_eval_set_schema"] = (
            f"total={len(items) if isinstance(items, list) else 0}, counts={counts}"
        )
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


def _resolve_contained_fixture_path(base_dir: Path, rel_name: Any) -> Path:
    """Resolve a fixture-relative path strictly inside base_dir, rejecting traversal/symlink escapes."""
    if not isinstance(rel_name, str) or not rel_name or "\x00" in rel_name:
        raise ValueError(f"Invalid fixture path name: {rel_name!r}")
    norm = rel_name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"Absolute fixture path not allowed: {rel_name!r}")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"Fixture path escapes base_dir via '..': {rel_name!r}")

    base_real = base_dir.resolve()
    cur = base_real
    for part in parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink component not allowed in fixture path: {rel_name!r}")
    target = cur / parts[-1]
    if target.is_symlink():
        raise ValueError(f"Symlink target file not allowed in fixture path: {rel_name!r}")
    resolved = target.resolve()
    if not resolved.is_relative_to(base_real) or resolved == base_real:
        raise ValueError(f"Fixture path escapes base_dir: {rel_name!r}")
    return target


def _materialize_fixture_files(base_dir: Path, fixture_files: dict[str, Any]) -> None:
    """Write fixture files into a temporary directory (string or {line, repeat} spec)."""
    # Pre-validate all targets before any filesystem write (zero partial writes on traversal/collision).
    base_real = base_dir.resolve()
    prepared: list[tuple[Path, str]] = []
    file_paths: set[Path] = set()
    dir_prefixes: set[Path] = set()
    for rel_name, spec in fixture_files.items():
        fpath = _resolve_contained_fixture_path(base_dir, rel_name)
        if fpath.is_dir():
            raise ValueError(f"Fixture file path collision with existing directory: {rel_name!r}")
        ancestors: list[Path] = []
        cur = fpath.parent
        while cur != base_real:
            if cur.is_file():
                raise ValueError(f"Fixture directory prefix collision with existing file: {rel_name!r}")
            ancestors.append(cur)
            cur = cur.parent
        if fpath in dir_prefixes or any(anc in file_paths for anc in ancestors):
            raise ValueError(f"Fixture file/directory prefix collision: {rel_name!r}")
        file_paths.add(fpath)
        dir_prefixes.update(ancestors)
        if isinstance(spec, dict) and "repeat" in spec:
            content = str(spec["line"]) * int(spec["repeat"])
        elif isinstance(spec, dict) and "content" in spec:
            content = str(spec["content"])
        else:
            content = str(spec)
        prepared.append((fpath, content))
    for fpath, content in prepared:
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")


def _ensure_secure_fixture_base(base_dir: Path) -> Path:
    """Ensure non-tmp fixture cache directory is a real 0700 directory (never a symlink)."""
    if base_dir.is_symlink():
        raise RuntimeError(f"Refusing symlink fixture cache directory: {base_dir}")
    base_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(base_dir)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Refusing symlink or non-directory fixture cache: {base_dir}")
    os.chmod(base_dir, 0o700)
    return base_dir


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
                temp_parent = str(_ensure_secure_fixture_base(DEFAULT_NON_TMP_FIXTURE_BASE))

            with tempfile.TemporaryDirectory(
                prefix="agy-eval-fixture-", dir=temp_parent
            ) as tmp:
                tmp_path = Path(tmp)
                # Pre-validate single fixture_spec and setup write targets before any write or hook runs.
                fixture_target: Path | None = (
                    _resolve_contained_fixture_path(tmp_path, fixture_spec["name"])
                    if fixture_spec
                    else None
                )
                setup_targets = {
                    idx: _resolve_contained_fixture_path(tmp_path, step.get("name"))
                    for idx, step in enumerate(setup_steps)
                    if step.get("action") == "write_fixture"
                }

                env_overrides: dict[str, str] | None = None
                if use_coord_db:
                    env_overrides = {"AGY_COORD_DB": str(tmp_path / "coord.db")}

                if fixture_files:
                    _materialize_fixture_files(tmp_path, fixture_files)

                if fixture_spec and fixture_target is not None:
                    fpath = fixture_target
                    if "repeat" in fixture_spec:
                        content = fixture_spec["line"] * int(fixture_spec["repeat"])
                    else:
                        content = fixture_spec["content"]
                    fpath.parent.mkdir(parents=True, exist_ok=True)
                    fpath.write_text(content, encoding="utf-8")
                    payload["toolCall"]["args"]["Path"] = str(fpath)

                replacements = {"{fixture_dir}": str(tmp_path)}
                for idx, step in enumerate(setup_steps):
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
                        target_f = setup_targets[idx]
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


def load_token_guard_suite_specs(
    suite_path: Path | None = None,
) -> list[RegressionSpec]:
    """Read-only adapt additional fixtures from token_guard_suite.json into RegressionSpecs."""
    path = suite_path or DEFAULT_TOKEN_GUARD_SUITE
    if not path.is_file():
        return []

    raw = json.loads(path.read_text(encoding="utf-8"))
    adapted: list[RegressionSpec] = []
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
                RegressionSpec(
                    id=f"reg_hook_{cid}",
                    input=f"Replay token_guard_suite ({split}) case '{cid}' against token_guard.py",
                    target=target_desc,
                    metadata=meta,
                )
            )
    return adapted


def _build_vault_guard_specs(atlas_root: Path | None = None) -> list[RegressionSpec]:
    """Deterministic PreToolUse replay fixtures for vault_guard.py."""
    course_dir = (atlas_root or DEFAULT_ATLAS_ROOT) / "40-academics" / "sample-course"
    pub_exam = str(course_dir / "published" / "exam1.md")
    pub_note = str(course_dir / "published" / "note.md")
    draft_exam = str(course_dir / "drafts" / "exam1.md")
    return [
        RegressionSpec(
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
                        "args": {"Path": pub_exam},
                    }
                },
                "expected": {"exit_code": 0, "decision": "deny", "max_ms": 1000},
            },
        ),
        RegressionSpec(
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
                        "args": {"Path": pub_note},
                    }
                },
                "expected": {"exit_code": 0, "decision": "deny", "max_ms": 1000},
            },
        ),
        RegressionSpec(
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
                            "CommandLine": f"echo x > {shlex.quote(pub_exam)}"
                        },
                    }
                },
                "expected": {"exit_code": 0, "decision": "deny", "max_ms": 1000},
            },
        ),
        RegressionSpec(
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
                        "args": {"Path": draft_exam},
                    }
                },
                "expected": {"exit_code": 0, "decision": "allow", "max_ms": 1000},
            },
        ),
    ]


def _build_coord_guard_specs() -> list[RegressionSpec]:
    """Deterministic isolated SQLite WAL CAS replay fixtures for coord_guard.py."""
    return [
        RegressionSpec(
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
        RegressionSpec(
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
        RegressionSpec(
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


def build_regression_specs(suite_path: Path | None = None) -> list[RegressionSpec]:
    """Deterministic outcome-graded regression specs (zero inspect_ai overhead)."""
    core_specs = [
        RegressionSpec(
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
        RegressionSpec(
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
        RegressionSpec(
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
        RegressionSpec(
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
        RegressionSpec(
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
        RegressionSpec(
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
        RegressionSpec(
            id="reg_config_hooks_and_memory_contract",
            input="Verify hooks.json schema, symlink contracts, enabled hook scripts, and GEMINI.md <= 24000B cap",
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
        RegressionSpec(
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
        *core_specs,
        *load_token_guard_suite_specs(suite_path=suite_path),
        *_build_vault_guard_specs(),
        *_build_coord_guard_specs(),
    ]


def _stage_candidate_config(
    tmp_root: Path,
    config_dir: Path,
    sync_root: Path,
    candidate_memory_text: str,
) -> tuple[Path, Path]:
    """Stage `candidate_memory_text` into a temp config/sync mirror preserving sibling files & symlink state."""
    config_dir = config_dir.resolve()
    sync_root = sync_root.resolve()
    staged_config = tmp_root / "config"
    staged_sync = tmp_root / "sync"
    staged_config.mkdir(parents=True, exist_ok=True)
    staged_sync.mkdir(parents=True, exist_ok=True)

    staged_sync_gemini = staged_sync / "GEMINI.md"
    staged_sync_gemini.write_text(candidate_memory_text, encoding="utf-8")

    if sync_root.is_dir():
        for entry in sync_root.iterdir():
            if entry.name == "GEMINI.md":
                continue
            (staged_sync / entry.name).symlink_to(entry)

    orig_sync_gemini = sync_root / "GEMINI.md"
    orig_sync_hooks = sync_root / "hooks.json"
    if config_dir.is_dir():
        for entry in config_dir.iterdir():
            if entry.name == "GEMINI.md":
                if (
                    entry.is_symlink()
                    and orig_sync_gemini.exists()
                    and entry.resolve() == orig_sync_gemini.resolve()
                ):
                    (staged_config / "GEMINI.md").symlink_to(staged_sync_gemini)
                else:
                    (staged_config / "GEMINI.md").write_text(candidate_memory_text, encoding="utf-8")
            elif entry.name == "hooks.json":
                if (
                    entry.is_symlink()
                    and orig_sync_hooks.exists()
                    and entry.resolve() == orig_sync_hooks.resolve()
                    and (staged_sync / "hooks.json").exists()
                ):
                    (staged_config / "hooks.json").symlink_to(staged_sync / "hooks.json")
                elif entry.is_file():
                    shutil.copy2(entry, staged_config / "hooks.json")
            else:
                (staged_config / entry.name).symlink_to(entry)

    return staged_config, staged_sync


def run_regression_in_memory(
    *,
    ablate: str = "",
    scripts_dir: Path | None = None,
    config_dir: Path | None = None,
    sync_root: Path | None = None,
    atlas_root: Path | None = None,
    trials: int = 1,
    max_workers: int = DEFAULT_REGRESSION_WORKERS,
    candidate_memory_text: str | None = None,
) -> dict[str, Any]:
    """Execute deterministic regression probes directly in memory without inspect_ai overhead."""
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    s_dir = Path(scripts_dir) if scripts_dir is not None else DEFAULT_SCRIPTS_DIR
    c_dir = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
    y_dir = Path(sync_root) if sync_root is not None else DEFAULT_SYNC_ROOT
    a_dir = Path(atlas_root) if atlas_root is not None else DEFAULT_ATLAS_ROOT

    specs = list(build_regression_specs())
    if not specs:
        error_run: dict[str, Any] = {
            "task": "agy_regression",
            "status": "error",
            "suite": "regression",
            "model": "mockllm/model",
            "model_resolution": "deterministic_no_llm",
            "ablate": ablate or None,
            "prompt_tokens_saved_est": 0,
            "log_location": None,
            "k": trials,
            "unique_samples": 0,
            "total_trials": 0,
            "total_passed": 0,
            "pass_rate": 0.0,
            "pass_at_k": 0.0,
            "pass_pow_k": 0.0,
            "binomial_pass_pow_k": 0.0,
            "samples": [],
            "error": "Invariant suite 'regression' produced no samples.",
        }
        return {
            "version": __version__,
            "suite": "regression",
            "trials": trials,
            "log_dir": None,
            "max_logs": 0,
            "runs": [error_run],
        }

    profile = AblationProfile.from_spec(ablate)

    def _run_with_dirs(eff_config_dir: Path, eff_sync_root: Path) -> tuple[list[dict[str, Any]], bool]:
        work_items: list[tuple[int, int, Any]] = [
            (spec_idx, epoch_idx, spec)
            for spec_idx, spec in enumerate(specs)
            for epoch_idx in range(1, trials + 1)
        ]

        def _exec_one(item: tuple[int, int, Any]) -> tuple[int, int, bool, dict[str, Any], bool]:
            spec_idx, epoch_idx, spec = item
            meta = dict(getattr(spec, "metadata", None) or {})
            expected = dict(meta.get("expected") or {})
            try:
                outcome = _execute_probe(
                    sample_meta=meta,
                    profile=profile,
                    scripts_dir=s_dir,
                    config_dir=eff_config_dir,
                    sync_root=eff_sync_root,
                    atlas_root=a_dir,
                )
                ok, failures = grade_outcome_record(outcome, expected)
                uncaught = False
            except Exception as exc:
                outcome = {"error": str(exc), "ablated": False}
                ok = False
                failures = [f"uncaught exception: {exc}"]
                uncaught = True

            explanation = (
                "All deterministic outcome invariants satisfied."
                if ok
                else "; ".join(failures)
            )
            epoch_detail = {
                "epoch": epoch_idx,
                "passed": ok,
                "scorer": "outcome_invariant_scorer",
                "value": "C" if ok else "I",
                "explanation": explanation,
                "metadata": {
                    "grader": "deterministic_outcome",
                    "passed": ok,
                    "failures": failures,
                    "ablated": bool(outcome.get("ablated", False)) if isinstance(outcome, dict) else False,
                },
            }
            return spec_idx, epoch_idx, ok, epoch_detail, uncaught

        if max_workers == 1 or len(work_items) <= 1:
            raw_results = [_exec_one(it) for it in work_items]
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(work_items))) as pool:
                raw_results = list(pool.map(_exec_one, work_items))

        raw_results.sort(key=lambda r: (r[0], r[1]))
        grouped_ok: list[list[bool]] = [[] for _ in specs]
        grouped_epochs: list[list[dict[str, Any]]] = [[] for _ in specs]
        had_uncaught = False
        for spec_idx, _epoch_idx, ok, epoch_detail, uncaught in raw_results:
            grouped_ok[spec_idx].append(ok)
            grouped_epochs[spec_idx].append(epoch_detail)
            if uncaught:
                had_uncaught = True

        per_sample: list[dict[str, Any]] = []
        for spec_idx, spec in enumerate(specs):
            sid = str(getattr(spec, "id", f"sample_{spec_idx}"))
            outcomes = grouped_ok[spec_idx]
            n = len(outcomes)
            c = sum(1 for v in outcomes if v)
            sample_k = min(trials, n)
            per_sample.append(
                {
                    "id": sid,
                    "trials": n,
                    "passed": c,
                    "pass_rate": round(c / n, 4),
                    "pass_at_k": round(_pass_at_k(n, c, sample_k), 4),
                    "pass_pow_k": round(_pass_pow_k(n, c, sample_k), 4),
                    "binomial_pass_pow_k": round(_binomial_pass_pow_k(n, c, sample_k), 4),
                    "epochs": grouped_epochs[spec_idx],
                }
            )
        return per_sample, had_uncaught

    if candidate_memory_text is not None:
        with tempfile.TemporaryDirectory(prefix="agy-eval-cand-cfg-") as td:
            staged_c, staged_y = _stage_candidate_config(Path(td), c_dir, y_dir, candidate_memory_text)
            per_sample, had_uncaught = _run_with_dirs(staged_c, staged_y)
    else:
        per_sample, had_uncaught = _run_with_dirs(c_dir, y_dir)

    num_unique = len(per_sample)
    total_trials = sum(item["trials"] for item in per_sample)
    total_passed = sum(item["passed"] for item in per_sample)
    avg_pass_rate = round(sum(s["pass_rate"] for s in per_sample) / num_unique, 4)
    avg_pass_at_k = round(sum(s["pass_at_k"] for s in per_sample) / num_unique, 4)
    avg_pass_pow_k = round(sum(s["pass_pow_k"] for s in per_sample) / num_unique, 4)
    avg_binom_pow_k = round(sum(s["binomial_pass_pow_k"] for s in per_sample) / num_unique, 4)

    run_summary: dict[str, Any] = {
        "task": "agy_regression",
        "status": "error" if had_uncaught else "success",
        "suite": "regression",
        "model": "mockllm/model",
        "model_resolution": "deterministic_no_llm",
        "ablate": ablate or None,
        "prompt_tokens_saved_est": 0,
        "log_location": None,
        "k": trials,
        "unique_samples": num_unique,
        "total_trials": total_trials,
        "total_passed": total_passed,
        "pass_rate": avg_pass_rate,
        "pass_at_k": avg_pass_at_k,
        "pass_pow_k": avg_pass_pow_k,
        "binomial_pass_pow_k": avg_binom_pow_k,
        "samples": per_sample,
    }
    return {
        "version": __version__,
        "suite": "regression",
        "trials": trials,
        "log_dir": None,
        "max_logs": 0,
        "runs": [run_summary],
    }


def print_human_regression(result: dict[str, Any]) -> None:
    """Format regression run output identically to `agy-eval run`."""
    print(f"agy-eval run | suite={result['suite']} | trials={result['trials']}")
    for entry in result["runs"]:
        print(
            f"\n[{entry['suite']}] status={entry['status']} model={entry['model']} "
            f"({entry['model_resolution']})"
        )
        print(
            f"  passed={entry['total_passed']}/{entry['total_trials']} "
            f"pass_rate={entry['pass_rate']:.2%} "
            f"pass@{entry['k']}={entry['pass_at_k']:.2%} "
            f"pass^{entry['k']}={entry['pass_pow_k']:.2%}"
        )
        for s in entry["samples"]:
            mark = "PASS" if s["passed"] == s["trials"] else "FAIL"
            print(
                f"    [{mark}] {s['id']:38s} "
                f"{s['passed']}/{s['trials']} "
                f"(pass@{entry['k']}={s['pass_at_k']:.2f}, pass^{entry['k']}={s['pass_pow_k']:.2f})"
            )


def main_regression(argv: Sequence[str] | None = None) -> int:
    """Zero-inspect_ai CLI entry point for `agy-eval regression --no-log`."""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    parser = argparse.ArgumentParser(
        prog="agy-eval regression",
        description="Run deterministic regression invariants in memory without inspect_ai overhead.",
    )
    parser.add_argument(
        "--trials",
        "--k",
        "-k",
        dest="trials",
        type=int,
        default=1,
        help="Number of trials/epochs K per sample (default: 1).",
    )
    parser.add_argument(
        "--fail-below",
        type=float,
        default=1.0,
        help="Minimum pass_rate gate (default: 1.0).",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Run directly in memory without inspect_ai .eval log files.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_REGRESSION_WORKERS,
        help=f"Parallel worker threads for isolated hook probes (default: {DEFAULT_REGRESSION_WORKERS}).",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional log directory flag (ignored when --no-log is active).",
    )
    parser.add_argument(
        "--max-logs",
        type=int,
        default=None,
        help="Optional max retained logs flag (ignored when --no-log is active).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit clean machine-readable JSON on stdout.",
    )
    args = parser.parse_args(argv)
    if args.trials < 1:
        print("Error: --trials must be >= 1", file=sys.stderr)
        return 2
    if args.workers < 1:
        print("Error: --workers must be >= 1", file=sys.stderr)
        return 2

    payload = run_regression_in_memory(
        trials=args.trials,
        max_workers=args.workers,
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print_human_regression(payload)

    runs = payload.get("runs") or []
    all_ok = bool(runs) and all(r.get("status") == "success" for r in runs)
    if args.fail_below is not None:
        all_ok = all_ok and all(float(r.get("pass_rate", 0.0)) >= args.fail_below for r in runs)
    return 0 if all_ok else 1
