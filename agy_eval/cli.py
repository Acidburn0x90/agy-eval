"""Thin CLI for agy-eval built on UK AISI inspect_ai."""
from __future__ import annotations

import argparse
import asyncio
import errno
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from inspect_ai import eval as inspect_eval

from agy_eval import __version__
from agy_eval.ablation import HARNESS_RULE_BLOCKS, list_ablatable_components
from agy_eval.admit import (
    add_admit_arguments,
    run_admit_namespace,
)
from agy_eval.calibration import DEFAULT_TAUS, run_calibration
from agy_eval.local_model import (
    DEFAULT_LOCAL_BASE_URL,
    DEFAULT_LOCAL_MODEL,
    is_local_endpoint_online,
)
from agy_eval.metrics import (
    compute_ablation_delta,
    rank_rule_roi_sweep,
    summarize_eval_log,
)
from agy_eval.scorers.blind_judge import (
    DEFAULT_JEV_TAU,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_URL,
    DEFAULT_PASS_THRESHOLD,
    resolve_jev_tau,
    resolve_pass_threshold,
)
from agy_eval.tasks.capability import (
    CAPABILITY_RULE_KEYS,
    DEFAULT_HOLDOUT_DIR,
    VALID_SPLITS,
    build_capability_samples,
    capability_suite,
    get_capability_system_prompt,
)
from agy_eval.tasks.regression import build_regression_samples, regression_suite
from agy_eval.tasks.security_channels import (
    build_security_channel_samples,
    security_channels_suite,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = REPO_ROOT / "logs"
DEFAULT_MAX_LOGS: int = 25


def resolve_max_logs(explicit: int | None = None) -> int:
    """Resolve maximum retained .eval log count (explicit > AGY_EVAL_MAX_LOGS > 25; 0 disables)."""
    if explicit is not None:
        val = int(explicit)
    else:
        raw = os.environ.get("AGY_EVAL_MAX_LOGS")
        val = int(raw) if raw not in (None, "") else DEFAULT_MAX_LOGS
    if val < 0:
        raise ValueError(f"max_logs must be >= 0, got {val}")
    return val


def _reject_symlink_path_or_ancestors(raw_path: Path) -> None:
    """Reject `raw_path` if it or any prefix/ancestor component is a symlink."""
    expanded = raw_path.expanduser()
    probes: list[Path] = []
    if not expanded.is_absolute():
        acc = Path()
        for part in expanded.parts:
            acc = acc / part if str(acc) != "." else Path(part)
            probes.append(acc)
        joined = Path.cwd() / expanded
    else:
        joined = expanded
    acc_abs = Path(joined.parts[0]) if joined.parts else joined
    probes.append(acc_abs)
    for part in joined.parts[1:]:
        acc_abs = acc_abs / part
        probes.append(acc_abs)
    lexical = Path(os.path.abspath(str(joined)))
    probes.extend([lexical, *lexical.parents])
    for candidate in probes:
        if candidate.is_symlink():
            raise ValueError(f"Refusing symlinked log_dir or ancestor: {candidate}")


def _validate_and_resolve_log_dir(raw_log_dir: str | Path) -> Path:
    raw = Path(raw_log_dir).expanduser()
    _reject_symlink_path_or_ancestors(raw)
    return raw.resolve()


def rotate_eval_logs(log_dir: Path, max_logs: int | None = None) -> list[Path]:
    """Keep only the newest `max_logs` regular *.eval files in `log_dir`."""
    limit = resolve_max_logs(max_logs)
    _reject_symlink_path_or_ancestors(log_dir)
    if limit == 0 or not log_dir.is_dir():
        return []
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        dir_fd = os.open(log_dir, open_flags)
    except OSError as exc:
        if log_dir.is_symlink() or exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing to rotate eval logs in symlinked log_dir: {log_dir}") from exc
        return []
    try:
        entries: list[tuple[int, str]] = []
        for name in os.listdir(dir_fd):
            if not name.endswith(".eval"):
                continue
            try:
                st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            entries.append((st.st_mtime_ns, name))
        if len(entries) <= limit:
            return []
        entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        to_remove = entries[limit:]
        removed: list[Path] = []
        file_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        for _mtime_ns, name in to_remove:
            _reject_symlink_path_or_ancestors(log_dir)
            try:
                st_now = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                if not stat.S_ISREG(st_now.st_mode):
                    continue
                probe_fd = os.open(name, file_flags, dir_fd=dir_fd)
                os.close(probe_fd)
                os.unlink(name, dir_fd=dir_fd)
                removed.append(log_dir / name)
            except OSError:
                continue
        return removed
    finally:
        os.close(dir_fd)


def _resolve_model(suite: str, explicit_model: str | None) -> tuple[str, str]:
    """Resolve inspect_ai model string and resolution provenance."""
    if explicit_model:
        return explicit_model, "explicit"
    if suite in ("regression", "security-channels"):
        return "mockllm/model", "deterministic_no_llm"
    if is_local_endpoint_online(DEFAULT_LOCAL_BASE_URL):
        return f"local-openai/{DEFAULT_LOCAL_MODEL}", "local_11437_live"
    return "mockllm/model", "offline_mock_fallback"


def _build_task_for_suite(
    suite_name: str,
    ablate: str,
    judge_url: str,
    judge_model: str,
    judge_mode: str,
    pass_threshold: float | None = None,
    tau: float | None = None,
    split: str = "dev",
    holdout_dir: str | Path | None = None,
) -> tuple[Any, int]:
    """Build inspect_ai Task and return (task_obj, prompt_tokens_saved_est)."""
    if suite_name == "regression":
        return regression_suite(ablate=ablate), 0
    if suite_name == "security-channels":
        return security_channels_suite(ablate=ablate), 0
    if suite_name == "capability":
        _, tokens_saved = get_capability_system_prompt(ablate=ablate)
        return (
            capability_suite(
                ablate=ablate,
                judge_url=judge_url,
                judge_model=judge_model,
                judge_mode=judge_mode,
                pass_threshold=pass_threshold,
                tau=tau,
                split=split,
                holdout_dir=holdout_dir,
            ),
            tokens_saved,
        )
    raise ValueError(f"Unknown suite: {suite_name!r}")


def _run_single_suite(
    suite_name: str,
    trials: int,
    explicit_model: str | None,
    ablate: str,
    log_dir: Path,
    judge_url: str,
    judge_model: str,
    judge_mode: str,
    quiet: bool,
    pass_threshold: float | None = None,
    tau: float | None = None,
    max_logs: int | None = None,
    split: str = "dev",
    holdout_dir: str | Path | None = None,
) -> tuple[dict[str, Any], int]:
    """Run one inspect_ai Task and return (summary_dict, prompt_tokens_saved_est)."""
    model_str, model_resolution = _resolve_model(suite_name, explicit_model)
    task_obj, tokens_saved = _build_task_for_suite(
        suite_name=suite_name,
        ablate=ablate,
        judge_url=judge_url,
        judge_model=judge_model,
        judge_mode=judge_mode,
        pass_threshold=pass_threshold,
        tau=tau,
        split=split,
        holdout_dir=holdout_dir,
    )

    log_dir.mkdir(parents=True, exist_ok=True)
    eval_logs = inspect_eval(
        tasks=[task_obj],
        model=model_str,
        epochs=trials,
        log_dir=str(log_dir),
        display="none" if quiet else "plain",
        log_level="error" if quiet else "warning",
    )
    if not eval_logs:
        raise RuntimeError(f"inspect_ai.eval returned no logs for suite '{suite_name}'.")

    rotate_eval_logs(log_dir, max_logs=max_logs)

    summary = summarize_eval_log(eval_logs[0], k=trials)
    summary["suite"] = suite_name
    summary["model_resolution"] = model_resolution
    summary["ablate"] = ablate or None
    summary["prompt_tokens_saved_est"] = tokens_saved
    if suite_name == "capability":
        summary["split"] = split
        summary["pass_threshold"] = resolve_pass_threshold(pass_threshold)
        summary["tau"] = resolve_jev_tau(tau)
    return summary, tokens_saved


def _cmd_list(args: argparse.Namespace) -> int:
    payload = {
        "version": __version__,
        "default_log_dir": str(DEFAULT_LOG_DIR),
        "local_endpoint": {
            "base_url": DEFAULT_LOCAL_BASE_URL,
            "model": DEFAULT_LOCAL_MODEL,
            "online": is_local_endpoint_online(DEFAULT_LOCAL_BASE_URL),
        },
        "suites": [
            {
                "name": "regression",
                "task": "agy_regression",
                "samples": len(build_regression_samples()),
                "grader": "deterministic_outcome",
                "target_gate": "100% pass^k",
                "description": "Deterministic config/hook/routing/Atlas-schema state invariants.",
            },
            {
                "name": "security-channels",
                "task": "agy_security_channels",
                "samples": len(build_security_channel_samples()),
                "grader": "deterministic_outcome",
                "target_gate": "100% pass^k",
                "description": (
                    "Offline Zero-PII 5-channel security suite (injection, path/symlink, "
                    "priv/sandbox, locked vault, private exfil)."
                ),
            },
            {
                "name": "capability",
                "task": "agy_capability",
                "samples": len(build_capability_samples()),
                "splits": list(VALID_SPLITS),
                "grader": "blind_judge ($0 local 127.0.0.1:11437 + structural contract)",
                "target_gate": "stretch capability benchmark",
                "description": "Stretch agentic routing, TDD planning, security hardening, and Atlas triage tasks.",
            },
        ],
        "ablatable": list_ablatable_components(),
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"agy-eval v{__version__} (UK AISI inspect_ai)")
    print(
        f"Local $0 endpoint: {payload['local_endpoint']['base_url']} "
        f"({'ONLINE' if payload['local_endpoint']['online'] else 'OFFLINE'})"
    )
    print("\nSuites:")
    for s in payload["suites"]:
        print(
            f"  - {s['name']:10s} ({s['samples']} samples) | {s['grader']} — {s['description']}"
        )
    print("\nAblatable Hooks:")
    for name, desc in payload["ablatable"]["hooks"].items():
        print(f"  - {name:22s}: {desc}")
    print("\nAblatable Prompt Rules:")
    for name, tok in payload["ablatable"]["prompt_rules"].items():
        print(f"  - {name:22s}: {tok}")
    print("\nRule Group Aliases:")
    for name, members in payload["ablatable"]["aliases"].items():
        print(f"  - {name:22s}: {members}")
    return 0


def _print_human_run(result: dict[str, Any]) -> None:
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
        if entry.get("log_location"):
            print(f"  log={entry['log_location']}")
        for s in entry["samples"]:
            mark = "PASS" if s["passed"] == s["trials"] else "FAIL"
            print(
                f"    [{mark}] {s['id']:38s} "
                f"{s['passed']}/{s['trials']} "
                f"(pass@{entry['k']}={s['pass_at_k']:.2f}, pass^{entry['k']}={s['pass_pow_k']:.2f})"
            )

    if result.get("ablation"):
        print("\n=== Harness Ablation Comparison ===")
        for delta in result["ablation"]["deltas"]:
            print(
                f"  [{delta['task']}] ablate={delta['ablated_component']} -> "
                f"verdict={delta['verdict']}"
            )
            print(
                f"    pass_rate: {delta['baseline_pass_rate']:.2%} -> "
                f"{delta['ablated_pass_rate']:.2%} ({delta['delta_pass_rate']:+.2%})"
            )
            print(
                f"    pass@{delta['k']}:    {delta['baseline_pass_at_k']:.2%} -> "
                f"{delta['ablated_pass_at_k']:.2%} ({delta['delta_pass_at_k']:+.2%})"
            )
            print(
                f"    pass^{delta['k']}:    {delta['baseline_pass_pow_k']:.2%} -> "
                f"{delta['ablated_pass_pow_k']:.2%} ({delta['delta_pass_pow_k']:+.2%})"
            )
            if delta["prompt_tokens_saved_est"]:
                print(f"    est prompt tokens saved: ~{delta['prompt_tokens_saved_est']}")
            print(f"    rationale: {delta['rationale']}")


def _cmd_run(args: argparse.Namespace) -> int:
    if args.trials < 1:
        print("Error: --trials must be >= 1", file=sys.stderr)
        return 2
    if args.suite == "wave-a-invariants":
        from agy_eval.wave_a_invariants import run_wave_a_invariants

        require_bridges = bool(getattr(args, "require_host_bridges", False))
        trial_runs = [
            run_wave_a_invariants(require_host_bridges=require_bridges)
            for _ in range(args.trials)
        ]
        total_duration_ms = round(sum(float(r["duration_ms"]) for r in trial_runs), 3)
        if args.trials == 1:
            checks = list(trial_runs[0]["checks"])
        else:
            by_name: dict[str, list[dict[str, Any]]] = {}
            for r in trial_runs:
                for c in r["checks"]:
                    by_name.setdefault(c["name"], []).append(c)
            checks = []
            for cname, entries in by_name.items():
                passed_n = sum(1 for e in entries if e.get("ok"))
                first_fail = next((e for e in entries if not e.get("ok")), None)
                checks.append(
                    {
                        "name": cname,
                        "ok": passed_n == len(entries),
                        "trials": len(entries),
                        "passed": passed_n,
                        "duration_ms": round(sum(float(e["duration_ms"]) for e in entries), 3),
                        "detail": (first_fail or entries[-1]).get("detail", ""),
                    }
                )
        total_trials = sum(len(r["checks"]) for r in trial_runs)
        total_passed = sum(1 for r in trial_runs for c in r["checks"] if c.get("ok"))
        pass_rate = (total_passed / total_trials) if total_trials else 0.0
        ok = all(bool(r["ok"]) for r in trial_runs)
        if args.fail_below is not None:
            ok = ok and pass_rate >= args.fail_below
        run_entry = {
            "status": "success" if ok else "failed",
            "pass_rate": pass_rate,
            "total_trials": total_trials,
            "total_passed": total_passed,
            "suite": "wave-a-invariants",
            "duration_ms": total_duration_ms,
        }
        payload = {
            "version": __version__,
            "suite": "wave-a-invariants",
            "trials": args.trials,
            "ok": ok,
            "duration_ms": total_duration_ms,
            "runs": [run_entry],
            "checks": checks,
            "skipped": list(trial_runs[0].get("skipped", [])),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"wave-a-invariants: {'PASS' if ok else 'FAIL'} "
                f"({total_passed}/{total_trials}, {total_duration_ms:.1f} ms)"
            )
            for c in checks:
                if not c.get("ok"):
                    print(f"  FAIL {c['name']}: {c.get('detail')}")
        return 0 if ok else 1
    workers = int(getattr(args, "workers", 4) or 4)
    if workers < 1:
        print("Error: --workers must be >= 1", file=sys.stderr)
        return 2
    if getattr(args, "no_log", False) and args.suite == "regression":
        from agy_eval.regression_core import run_regression_in_memory

        output_payload = run_regression_in_memory(
            ablate="",
            trials=args.trials,
            max_workers=workers,
        )
        baseline_runs = output_payload["runs"]
        if args.ablate:
            abl_payload = run_regression_in_memory(
                ablate=args.ablate,
                trials=args.trials,
                max_workers=workers,
            )
            ablated_runs = abl_payload["runs"]
            deltas = [
                compute_ablation_delta(
                    baseline=baseline_runs[0],
                    ablated=ablated_runs[0],
                    ablated_component=args.ablate,
                    prompt_tokens_saved_est=0,
                )
            ]
            output_payload["ablation"] = {
                "component": args.ablate,
                "ablated_runs": ablated_runs,
                "deltas": deltas,
            }
        if args.json:
            print(json.dumps(output_payload, indent=2))
        else:
            _print_human_run(output_payload)
        all_ok = bool(baseline_runs) and all(r.get("status") == "success" for r in baseline_runs)
        if args.fail_below is not None:
            all_ok = all_ok and all(
                r.get("pass_rate", 0.0) >= args.fail_below for r in baseline_runs
            )
        return 0 if all_ok else 1
    try:
        resolved_threshold = resolve_pass_threshold(getattr(args, "pass_threshold", None))
        resolved_tau = resolve_jev_tau(getattr(args, "tau", None))
        resolved_max_logs = resolve_max_logs(getattr(args, "max_logs", None))
        log_dir = _validate_and_resolve_log_dir(args.log_dir)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    split = str(getattr(args, "split", "dev"))
    holdout_dir = getattr(args, "holdout_dir", None)
    if split == "holdout" and args.suite != "capability":
        print("Error: --split holdout is only supported for capability suite.", file=sys.stderr)
        return 2

    suites = (
        ["regression", "security-channels", "capability"]
        if args.suite == "all"
        else [args.suite]
    )

    baseline_runs: list[dict[str, Any]] = []
    for suite_name in suites:
        summary, _ = _run_single_suite(
            suite_name=suite_name,
            trials=args.trials,
            explicit_model=args.model,
            ablate="",
            log_dir=log_dir,
            judge_url=args.judge_url,
            judge_model=args.judge_model,
            judge_mode=args.judge_mode,
            quiet=args.json,
            pass_threshold=resolved_threshold,
            tau=resolved_tau,
            max_logs=resolved_max_logs,
            split=split,
            holdout_dir=holdout_dir,
        )
        baseline_runs.append(summary)

    output_payload: dict[str, Any] = {
        "version": __version__,
        "suite": args.suite,
        "split": split,
        "trials": args.trials,
        "log_dir": str(log_dir),
        "max_logs": resolved_max_logs,
        "runs": baseline_runs,
    }

    if args.ablate:
        ablated_runs: list[dict[str, Any]] = []
        deltas: list[dict[str, Any]] = []
        for base_summary in baseline_runs:
            suite_name = base_summary["suite"]
            abl_summary, tokens_saved = _run_single_suite(
                suite_name=suite_name,
                trials=args.trials,
                explicit_model=args.model,
                ablate=args.ablate,
                log_dir=log_dir,
                judge_url=args.judge_url,
                judge_model=args.judge_model,
                judge_mode=args.judge_mode,
                quiet=args.json,
                pass_threshold=resolved_threshold,
                tau=resolved_tau,
                max_logs=resolved_max_logs,
                split=split,
                holdout_dir=holdout_dir,
            )
            ablated_runs.append(abl_summary)
            deltas.append(
                compute_ablation_delta(
                    baseline=base_summary,
                    ablated=abl_summary,
                    ablated_component=args.ablate,
                    prompt_tokens_saved_est=tokens_saved,
                )
            )
        output_payload["ablation"] = {
            "component": args.ablate,
            "ablated_runs": ablated_runs,
            "deltas": deltas,
        }

    if args.json:
        print(json.dumps(output_payload, indent=2))
    else:
        _print_human_run(output_payload)

    # Non-zero exit if any inspect_ai eval failed at runtime or violated --fail-below gate
    all_ok = all(r.get("status") == "success" for r in baseline_runs)
    if args.fail_below is not None:
        all_ok = all_ok and all(
            r.get("pass_rate", 0.0) >= args.fail_below for r in baseline_runs
        )
    return 0 if all_ok else 1


def _print_human_sweep(payload: dict[str, Any]) -> None:
    base = payload["baseline"]
    print(
        f"agy-eval sweep | trials={payload['trials']} | model={base['model']} "
        f"({payload['model_resolution']}) | thr={payload['pass_threshold']:.2f} "
        f"tau={payload['tau']:.2f} | elapsed={payload['elapsed_s']:.2f}s"
    )
    print(
        f"Baseline: pass_rate={base['pass_rate']:.2%} "
        f"pass@{base['k']}={base['pass_at_k']:.2%} "
        f"pass^{base['k']}={base['pass_pow_k']:.2%}"
    )
    print("\nRanked Per-Rule Token ROI Table:")
    print(
        f"{'Rank':>4}  {'Rule':<22}  {'dPassRate':>9}  {'dPass^k':>8}  "
        f"{'TokSaved':>8}  {'Verdict':<16}"
    )
    print("-" * 78)
    for row in payload["ranked_rules"]:
        print(
            f"{row['rank']:>4}  {row['rule']:<22}  "
            f"{row['delta_pass_rate']:>+9.4f}  {row['delta_pass_pow_k']:>+8.4f}  "
            f"{row['tokens_saved']:>8d}  {row['verdict']:<16}"
        )
    print(
        f"\nPrune candidates: {payload['prune_candidates'] or 'none'} "
        f"(est ~{payload['total_prunable_tokens_est']} tok/turn)"
    )


def _cmd_sweep(args: argparse.Namespace) -> int:
    if args.trials < 1:
        print("Error: --trials must be >= 1", file=sys.stderr)
        return 2
    try:
        resolved_threshold = resolve_pass_threshold(args.pass_threshold)
        resolved_tau = resolve_jev_tau(args.tau)
        resolved_max_logs = resolve_max_logs(args.max_logs)
        log_dir = _validate_and_resolve_log_dir(args.log_dir)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.rules:
        rules = [r.strip() for r in args.rules.split(",") if r.strip()]
        unknown = [r for r in rules if r not in HARNESS_RULE_BLOCKS]
        if unknown:
            print(f"Error: unknown rule(s): {unknown}", file=sys.stderr)
            return 2
    else:
        rules = list(CAPABILITY_RULE_KEYS)

    split = str(getattr(args, "split", "dev"))
    holdout_dir = getattr(args, "holdout_dir", None)
    t0 = time.perf_counter()
    baseline_summary, _ = _run_single_suite(
        suite_name="capability",
        trials=args.trials,
        explicit_model=args.model,
        ablate="",
        log_dir=log_dir,
        judge_url=args.judge_url,
        judge_model=args.judge_model,
        judge_mode=args.judge_mode,
        quiet=args.json,
        pass_threshold=resolved_threshold,
        tau=resolved_tau,
        max_logs=resolved_max_logs,
        split=split,
        holdout_dir=holdout_dir,
    )

    rule_ablations: list[tuple[str, int, dict[str, Any]]] = []
    for rule in rules:
        abl_summary, tokens_saved = _run_single_suite(
            suite_name="capability",
            trials=args.trials,
            explicit_model=args.model,
            ablate=rule,
            log_dir=log_dir,
            judge_url=args.judge_url,
            judge_model=args.judge_model,
            judge_mode=args.judge_mode,
            quiet=args.json,
            pass_threshold=resolved_threshold,
            tau=resolved_tau,
            max_logs=resolved_max_logs,
            split=split,
            holdout_dir=holdout_dir,
        )
        rule_ablations.append((rule, tokens_saved, abl_summary))

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = rank_rule_roi_sweep(baseline=baseline_summary, rule_ablations=rule_ablations)
    payload: dict[str, Any] = {
        "version": __version__,
        "command": "sweep",
        "suite": "capability",
        "split": split,
        "trials": args.trials,
        "pass_threshold": resolved_threshold,
        "tau": resolved_tau,
        "max_logs": resolved_max_logs,
        "elapsed_s": elapsed_s,
        "model_resolution": baseline_summary.get("model_resolution"),
        "log_dir": str(log_dir),
        **report,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        _print_human_sweep(payload)

    all_ok = baseline_summary.get("status") == "success" and all(
        s.get("status") == "success" for _, _, s in rule_ablations
    )
    return 0 if all_ok else 1


def _print_human_calibrate(payload: dict[str, Any]) -> None:
    print(
        f"agy-eval calibrate | golden={payload['golden_source']} | "
        f"judge={payload['judge_model']} @ {payload['judge_url']}"
    )
    print(
        f"Samples: {payload['total_samples']} "
        f"(+{payload['positives']} / -{payload['negatives']}) | "
        f"modes={payload['judge_modes']}"
    )
    print(
        f"Accuracy @ 0.50: {payload['accuracy_at_default_0_5']:.2%} | "
        f"Calibrated Accuracy @ {payload['recommended_pass_threshold']:.4f}: "
        f"{payload['calibrated_accuracy']:.2%} | "
        f"Brier={payload['brier_score']:.4f} | ECE={payload['ece']:.4f}"
    )
    print(
        f"Recommended pass_threshold={payload['recommended_pass_threshold']:.4f} | "
        f"Recommended JEV tau={payload['recommended_tau']:.2f}"
    )
    print("\nJEV Confidence-Gated Accept / Escalate Table:")
    print(
        f"{'tau':>6}  {'AcceptRate':>10}  {'Escalate':>8}  "
        f"{'Acc(Accept)':>11}  {'SelErr':>7}  {'OracleAcc':>9}"
    )
    print("-" * 62)
    for row in payload["jev_thresholds"]:
        acc_str = (
            f"{row['accepted_accuracy']:.2%}"
            if row["accepted_accuracy"] is not None
            else "   n/a"
        )
        print(
            f"{row['tau']:>6.2f}  {row['accept_rate']:>10.2%}  "
            f"{row['escalate_rate']:>8.2%}  {acc_str:>11}  "
            f"{row['selective_error_rate']:>7.2%}  "
            f"{row['oracle_escalated_accuracy']:>9.2%}"
        )


def _cmd_calibrate(args: argparse.Namespace) -> int:
    golden_path = Path(args.golden) if args.golden else None
    if args.taus:
        try:
            taus = tuple(float(x.strip()) for x in args.taus.split(",") if x.strip())
        except ValueError as exc:
            print(f"Error: invalid --taus value: {exc}", file=sys.stderr)
            return 2
    else:
        taus = DEFAULT_TAUS

    try:
        report = asyncio.run(
            run_calibration(
                golden_path=golden_path,
                judge_url=args.judge_url,
                judge_model=args.judge_model,
                judge_mode=args.judge_mode,
                taus=taus,
            )
        )
    except Exception as exc:
        print(f"Error: calibration failed: {exc}", file=sys.stderr)
        return 1

    payload: dict[str, Any] = {
        "version": __version__,
        "command": "calibrate",
        **report,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        _print_human_calibrate(payload)
    return 0


def _cmd_admit(args: argparse.Namespace) -> int:
    return run_admit_namespace(args)


def _cmd_view(args: argparse.Namespace) -> int:
    try:
        log_dir = _validate_and_resolve_log_dir(args.log_dir)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    log_dir.mkdir(parents=True, exist_ok=True)
    inspect_bin = Path(sys.prefix) / "bin" / "inspect"
    if not inspect_bin.is_file():
        inspect_bin = Path(sys.executable).parent / "inspect"
    if not inspect_bin.is_file():
        print(f"Error: inspect CLI not found at {inspect_bin}", file=sys.stderr)
        return 1
    cmd = [str(inspect_bin), "view", "--log-dir", str(log_dir)]
    if args.port:
        cmd.extend(["--port", str(args.port)])
    if args.dry_run:
        print(" ".join(cmd))
        return 0
    return subprocess.call(cmd)  # noqa: S603


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agy-eval",
        description="Antigravity evaluation harness built on UK AISI inspect_ai.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List evaluation suites and ablatable components.")
    p_list.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_list.set_defaults(func=_cmd_list)

    p_run = sub.add_parser("run", help="Run evaluation suite(s) via inspect_ai.")
    p_run.add_argument(
        "--suite",
        choices=["regression", "security-channels", "capability", "wave-a-invariants", "all"],
        default="regression",
        help="Suite to execute (default: regression).",
    )
    p_run.add_argument(
        "--trials",
        "--k",
        "-k",
        dest="trials",
        type=int,
        default=1,
        help="Number of trials/epochs K per sample for pass@k and pass^k (default: 1).",
    )
    p_run.add_argument(
        "--model",
        default=None,
        help=(
            "inspect_ai model ID (default: mockllm/model for regression, "
            "local-openai/qwen3.5-4b-drafter for capability)."
        ),
    )
    p_run.add_argument(
        "--ablate",
        default="",
        help="Harness rule or hook component to ablate (runs baseline vs ablated delta).",
    )
    p_run.add_argument(
        "--split",
        choices=list(VALID_SPLITS),
        default="dev",
        help="Capability dataset split: dev (default, excludes holdout) or sealed holdout.",
    )
    p_run.add_argument(
        "--holdout-dir",
        default=str(DEFAULT_HOLDOUT_DIR),
        help=f"Directory containing sealed holdout JSON tasks (default: {DEFAULT_HOLDOUT_DIR}).",
    )
    p_run.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help=f"Directory for inspect_ai .eval logs (default: {DEFAULT_LOG_DIR}).",
    )
    p_run.add_argument(
        "--max-logs",
        type=int,
        default=None,
        help=(
            f"Maximum .eval logs to retain in --log-dir "
            f"(env AGY_EVAL_MAX_LOGS, default: {DEFAULT_MAX_LOGS}, 0=unlimited)."
        ),
    )
    p_run.add_argument(
        "--judge-mode",
        choices=["auto", "live", "mock"],
        default="auto",
        help="Blind judge mode for capability suite (default: auto).",
    )
    p_run.add_argument(
        "--judge-url",
        default=DEFAULT_JUDGE_URL,
        help=f"Local blind judge OpenAI-compatible base URL (default: {DEFAULT_JUDGE_URL}).",
    )
    p_run.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Blind judge model ID (default: {DEFAULT_JUDGE_MODEL}).",
    )
    p_run.add_argument(
        "--pass-threshold",
        type=float,
        default=None,
        help=(
            f"Calibrated blind-judge P(PASS) threshold "
            f"(env AGY_EVAL_PASS_THRESHOLD, default: {DEFAULT_PASS_THRESHOLD})."
        ),
    )
    p_run.add_argument(
        "--tau",
        type=float,
        default=None,
        help=f"JEV selective-abstention confidence threshold tau (env AGY_EVAL_JEV_TAU, default: {DEFAULT_JEV_TAU}).",
    )
    p_run.add_argument(
        "--fail-below",
        type=float,
        default=None,
        help="Optional minimum pass_rate gate (exit 1 if below threshold).",
    )
    p_run.add_argument(
        "--require-host-bridges",
        action="store_true",
        help="Fail closed in wave-a-invariants if external host bridge env vars are not set.",
    )
    p_run.add_argument(
        "--json",
        action="store_true",
        help="Emit clean machine-readable JSON on stdout.",
    )
    p_run.set_defaults(func=_cmd_run)

    p_reg = sub.add_parser(
        "regression",
        help="Shorthand to run deterministic regression invariants with --fail-below 1.0.",
    )
    p_reg.add_argument(
        "--trials",
        "--k",
        "-k",
        dest="trials",
        type=int,
        default=1,
        help="Number of trials/epochs K per sample (default: 1).",
    )
    p_reg.add_argument(
        "--ablate",
        default="",
        help="Optional hook component to ablate against baseline.",
    )
    p_reg.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help=f"Directory for inspect_ai .eval logs (default: {DEFAULT_LOG_DIR}).",
    )
    p_reg.add_argument(
        "--max-logs",
        type=int,
        default=None,
        help=(
            f"Maximum .eval logs to retain in --log-dir "
            f"(env AGY_EVAL_MAX_LOGS, default: {DEFAULT_MAX_LOGS}, 0=unlimited)."
        ),
    )
    p_reg.add_argument(
        "--fail-below",
        type=float,
        default=1.0,
        help="Minimum pass_rate gate (default: 1.0).",
    )
    p_reg.add_argument(
        "--no-log",
        action="store_true",
        help="Run directly in memory without inspect_ai .eval log files.",
    )
    p_reg.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker threads for isolated hook probes when --no-log is active (default: 4).",
    )
    p_reg.add_argument(
        "--json",
        action="store_true",
        help="Emit clean machine-readable JSON on stdout.",
    )
    p_reg.set_defaults(
        func=_cmd_run,
        suite="regression",
        model=None,
        judge_mode="auto",
        judge_url=DEFAULT_JUDGE_URL,
        judge_model=DEFAULT_JUDGE_MODEL,
        pass_threshold=None,
        tau=None,
    )

    p_sweep = sub.add_parser(
        "sweep",
        help="Sweep per-rule prompt ablations and emit a ranked token ROI table.",
    )
    p_sweep.add_argument(
        "--trials",
        "--k",
        "-k",
        dest="trials",
        type=int,
        default=2,
        help="Number of trials/epochs K per sample for pass@k and pass^k (default: 2).",
    )
    p_sweep.add_argument(
        "--rules",
        default="",
        help="Comma-separated rule subset to sweep (default: all 4 capability harness rules).",
    )
    p_sweep.add_argument(
        "--split",
        choices=list(VALID_SPLITS),
        default="dev",
        help="Capability dataset split: dev (default, excludes holdout) or sealed holdout.",
    )
    p_sweep.add_argument(
        "--holdout-dir",
        default=str(DEFAULT_HOLDOUT_DIR),
        help=f"Directory containing sealed holdout JSON tasks (default: {DEFAULT_HOLDOUT_DIR}).",
    )
    p_sweep.add_argument(
        "--model",
        default=None,
        help="inspect_ai model ID (default: local-openai/qwen3.5-4b-drafter when :11437 online).",
    )
    p_sweep.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help=f"Directory for inspect_ai .eval logs (default: {DEFAULT_LOG_DIR}).",
    )
    p_sweep.add_argument(
        "--max-logs",
        type=int,
        default=None,
        help=(
            f"Maximum .eval logs to retain in --log-dir "
            f"(env AGY_EVAL_MAX_LOGS, default: {DEFAULT_MAX_LOGS}, 0=unlimited)."
        ),
    )
    p_sweep.add_argument(
        "--judge-mode",
        choices=["auto", "live", "mock"],
        default="auto",
        help="Blind judge mode for capability suite (default: auto).",
    )
    p_sweep.add_argument(
        "--judge-url",
        default=DEFAULT_JUDGE_URL,
        help=f"Local blind judge OpenAI-compatible base URL (default: {DEFAULT_JUDGE_URL}).",
    )
    p_sweep.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Blind judge model ID (default: {DEFAULT_JUDGE_MODEL}).",
    )
    p_sweep.add_argument(
        "--pass-threshold",
        type=float,
        default=None,
        help=(
            f"Calibrated blind-judge P(PASS) threshold "
            f"(env AGY_EVAL_PASS_THRESHOLD, default: {DEFAULT_PASS_THRESHOLD})."
        ),
    )
    p_sweep.add_argument(
        "--tau",
        type=float,
        default=None,
        help=f"JEV selective-abstention confidence threshold tau (env AGY_EVAL_JEV_TAU, default: {DEFAULT_JEV_TAU}).",
    )
    p_sweep.add_argument(
        "--json",
        action="store_true",
        help="Emit clean machine-readable JSON on stdout.",
    )
    p_sweep.set_defaults(func=_cmd_sweep)

    p_cal = sub.add_parser(
        "calibrate",
        help="Calibrate local blind judge P(PASS) and compute JEV confidence-threshold (tau) rates.",
    )
    p_cal.add_argument(
        "--golden",
        default=None,
        help="Path to a labeled JSON calibration set (default: built-in 12-item golden set).",
    )
    p_cal.add_argument(
        "--judge-url",
        default=DEFAULT_JUDGE_URL,
        help=f"Blind judge OpenAI-compatible base URL (default: {DEFAULT_JUDGE_URL}).",
    )
    p_cal.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Blind judge model ID (default: {DEFAULT_JUDGE_MODEL}).",
    )
    p_cal.add_argument(
        "--judge-mode",
        choices=["auto", "live", "mock"],
        default="auto",
        help="Blind judge mode (default: auto).",
    )
    p_cal.add_argument(
        "--taus",
        default="",
        help="Comma-separated JEV confidence thresholds in [0.5, 1.0] (default: 0.5,0.6,0.7,0.8,0.9,0.95).",
    )
    p_cal.add_argument(
        "--json",
        action="store_true",
        help="Emit clean machine-readable JSON on stdout.",
    )
    p_cal.set_defaults(func=_cmd_calibrate)

    p_admit = sub.add_parser(
        "admit",
        help="Empirically gate a living-memory candidate rule or file before adoption.",
    )
    add_admit_arguments(p_admit)
    p_admit.set_defaults(func=_cmd_admit)

    p_view = sub.add_parser("view", help="Launch UK AISI inspect view on eval logs.")
    p_view.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help=f"Directory containing .eval logs (default: {DEFAULT_LOG_DIR}).",
    )
    p_view.add_argument("--port", type=int, default=None, help="Optional viewer port.")
    p_view.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the inspect view command without launching the server.",
    )
    p_view.set_defaults(func=_cmd_view)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # Ensure child scripts never pollute external directories with __pycache__
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
