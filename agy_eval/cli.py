"""Thin CLI for agy-eval built on UK AISI inspect_ai."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from inspect_ai import eval as inspect_eval

from agy_eval import __version__
from agy_eval.ablation import HARNESS_RULE_BLOCKS, list_ablatable_components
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
from agy_eval.scorers.blind_judge import DEFAULT_JUDGE_MODEL, DEFAULT_JUDGE_URL
from agy_eval.tasks.capability import (
    CAPABILITY_RULE_KEYS,
    build_capability_samples,
    capability_suite,
    get_capability_system_prompt,
)
from agy_eval.tasks.regression import build_regression_samples, regression_suite

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = REPO_ROOT / "logs"


def _resolve_model(suite: str, explicit_model: str | None) -> tuple[str, str]:
    """Resolve inspect_ai model string and resolution provenance."""
    if explicit_model:
        return explicit_model, "explicit"
    if suite == "regression":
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
) -> tuple[Any, int]:
    """Build inspect_ai Task and return (task_obj, prompt_tokens_saved_est)."""
    if suite_name == "regression":
        return regression_suite(ablate=ablate), 0
    if suite_name == "capability":
        _, tokens_saved = get_capability_system_prompt(ablate=ablate)
        return (
            capability_suite(
                ablate=ablate,
                judge_url=judge_url,
                judge_model=judge_model,
                judge_mode=judge_mode,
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
) -> tuple[dict[str, Any], int]:
    """Run one inspect_ai Task and return (summary_dict, prompt_tokens_saved_est)."""
    model_str, model_resolution = _resolve_model(suite_name, explicit_model)
    task_obj, tokens_saved = _build_task_for_suite(
        suite_name=suite_name,
        ablate=ablate,
        judge_url=judge_url,
        judge_model=judge_model,
        judge_mode=judge_mode,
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

    summary = summarize_eval_log(eval_logs[0], k=trials)
    summary["suite"] = suite_name
    summary["model_resolution"] = model_resolution
    summary["ablate"] = ablate or None
    summary["prompt_tokens_saved_est"] = tokens_saved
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
                "name": "capability",
                "task": "agy_capability",
                "samples": len(build_capability_samples()),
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

    suites = ["regression", "capability"] if args.suite == "all" else [args.suite]
    log_dir = Path(args.log_dir).expanduser().resolve()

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
        )
        baseline_runs.append(summary)

    output_payload: dict[str, Any] = {
        "version": __version__,
        "suite": args.suite,
        "trials": args.trials,
        "log_dir": str(log_dir),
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
        f"({payload['model_resolution']})"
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

    if args.rules:
        rules = [r.strip() for r in args.rules.split(",") if r.strip()]
        unknown = [r for r in rules if r not in HARNESS_RULE_BLOCKS]
        if unknown:
            print(f"Error: unknown rule(s): {unknown}", file=sys.stderr)
            return 2
    else:
        rules = list(CAPABILITY_RULE_KEYS)

    log_dir = Path(args.log_dir).expanduser().resolve()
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
        )
        rule_ablations.append((rule, tokens_saved, abl_summary))

    report = rank_rule_roi_sweep(baseline=baseline_summary, rule_ablations=rule_ablations)
    payload: dict[str, Any] = {
        "version": __version__,
        "command": "sweep",
        "suite": "capability",
        "trials": args.trials,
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


def _cmd_view(args: argparse.Namespace) -> int:
    log_dir = Path(args.log_dir).expanduser().resolve()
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
    return subprocess.call(cmd)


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
        choices=["regression", "capability", "all"],
        default="regression",
        help="Suite to execute (default: regression).",
    )
    p_run.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of trials/epochs K per sample for pass@k and pass^k (default: 1).",
    )
    p_run.add_argument(
        "--model",
        default=None,
        help="inspect_ai model ID (default: mockllm/model for regression, local-openai/qwen3.5-4b-drafter for capability).",
    )
    p_run.add_argument(
        "--ablate",
        default="",
        help="Harness rule or hook component to ablate (runs baseline vs ablated delta).",
    )
    p_run.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help=f"Directory for inspect_ai .eval logs (default: {DEFAULT_LOG_DIR}).",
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
        "--fail-below",
        type=float,
        default=None,
        help="Optional minimum pass_rate gate (exit 1 if below threshold).",
    )
    p_run.add_argument(
        "--json",
        action="store_true",
        help="Emit clean machine-readable JSON on stdout.",
    )
    p_run.set_defaults(func=_cmd_run)

    p_sweep = sub.add_parser(
        "sweep",
        help="Sweep per-rule prompt ablations and emit a ranked token ROI table.",
    )
    p_sweep.add_argument(
        "--trials",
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
