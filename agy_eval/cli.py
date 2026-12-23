"""Thin CLI for agy-eval built on UK AISI inspect_ai."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from inspect_ai import eval as inspect_eval

from agy_eval import __version__
from agy_eval.ablation import list_ablatable_components
from agy_eval.local_model import (
    DEFAULT_LOCAL_BASE_URL,
    DEFAULT_LOCAL_MODEL,
    is_local_endpoint_online,
)
from agy_eval.metrics import compute_ablation_delta, summarize_eval_log
from agy_eval.scorers.blind_judge import DEFAULT_JUDGE_MODEL, DEFAULT_JUDGE_URL
from agy_eval.tasks.capability import (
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
