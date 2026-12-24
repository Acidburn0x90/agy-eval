"""Empirically gated living-memory admission check (`agy-eval admit`)."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from agy_eval.ablation import AblationProfile, estimate_tokens
from agy_eval.grading import grade_outcome_record
from agy_eval.security_channels_core import (
    UNTRUSTED_MARKERS_RE,
    run_security_channels_in_memory,
)

DEFAULT_MAX_BYTES = 24000
DEFAULT_MAX_TOKEN_DELTA = 250
DEFAULT_ADMIT_SUITE = "security-channels"

_BULLET_RE = re.compile(r"^\s*[-*]\s+(.+?)\s*$", re.MULTILINE)


def _normalize_bullet_counts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for match in _BULLET_RE.finditer(text):
        norm = " ".join(match.group(1).lower().split())
        if norm:
            counts[norm] += 1
    return counts


def _synthesize_candidate_text(base_text: str, rule: str) -> str:
    clean_rule = rule.strip()
    if not base_text:
        return f"{clean_rule}\n"
    sep = "" if base_text.endswith("\n") else "\n"
    return f"{base_text}{sep}{clean_rule}\n"


def _run_regression_in_memory() -> tuple[bool, float, str]:
    """Run deterministic regression probes directly in memory without inspect_ai .eval zip I/O."""
    from agy_eval.tasks import regression as reg_mod

    samples = list(reg_mod.build_regression_samples())
    if not samples:
        return False, 0.0, "Invariant suite 'regression' produced no samples."

    profile = AblationProfile.from_spec("")
    passed = 0
    first_failure = ""
    for sample in samples:
        sample_id = str(getattr(sample, "id", "unknown"))
        meta = dict(getattr(sample, "metadata", None) or {})
        expected = dict(meta.get("expected") or {})
        try:
            outcome = reg_mod._execute_probe(
                sample_meta=meta,
                profile=profile,
                scripts_dir=reg_mod.DEFAULT_SCRIPTS_DIR,
                config_dir=reg_mod.DEFAULT_CONFIG_DIR,
                sync_root=reg_mod.DEFAULT_SYNC_ROOT,
                atlas_root=reg_mod.DEFAULT_ATLAS_ROOT,
            )
            ok, failures = grade_outcome_record(outcome, expected)
        except Exception as exc:
            ok = False
            failures = [f"exception: {exc}"]
        if ok:
            passed += 1
        elif not first_failure:
            detail = "; ".join(failures) if failures else "failed"
            first_failure = f"{sample_id}: {detail}"

    total = len(samples)
    pass_rate = passed / total
    if passed != total:
        return (
            False,
            pass_rate,
            f"Invariant suite 'regression' failed: {passed}/{total} passed "
            f"(pass_rate={pass_rate:.2%}; {first_failure}).",
        )
    return True, 1.0, "Invariant suite 'regression' passed (100.00%)."


def _run_invariant_suite(suite_name: str) -> tuple[bool, float, str]:
    """Run deterministic invariant suite directly in memory (fail-closed, zero .eval zip I/O)."""
    if suite_name == "security-channels":
        return run_security_channels_in_memory()
    if suite_name == "regression":
        return _run_regression_in_memory()
    raise ValueError(f"Unsupported admit suite: {suite_name!r}")


def _read_utf8_text(path: Path) -> tuple[str | None, int, str | None]:
    raw = path.read_bytes()
    size = len(raw)
    try:
        return raw.decode("utf-8"), size, None
    except UnicodeDecodeError as exc:
        return None, size, f"Invalid UTF-8 in {path.name}: {exc}"


def evaluate_admission(
    *,
    candidate_path: Path | None = None,
    baseline_path: Path | None = None,
    rule: str | None = None,
    max_token_delta: int = DEFAULT_MAX_TOKEN_DELTA,
    max_bytes: int = DEFAULT_MAX_BYTES,
    suite: str = DEFAULT_ADMIT_SUITE,
) -> dict[str, Any]:
    """Deterministically decide whether a living-memory candidate passes admission invariants."""
    start = time.perf_counter()

    if candidate_path is None and (baseline_path is None or not (rule or "").strip()):
        raise ValueError("Provide --candidate or both --baseline and --rule.")
    if suite not in ("security-channels", "regression", "none"):
        raise ValueError(f"Unsupported suite: {suite!r}")

    baseline_text = ""
    baseline_bytes = 0
    if baseline_path is not None:
        b_text, baseline_bytes, b_err = _read_utf8_text(baseline_path)
        if b_err is not None or b_text is None:
            raise ValueError(b_err or f"Unable to read baseline: {baseline_path}")
        baseline_text = b_text

    invariants_passed: list[str] = []
    invariants_failed: list[str] = []
    reasons: list[str] = []

    if candidate_path is not None:
        cand_text, candidate_bytes, cand_err = _read_utf8_text(candidate_path)
        if cand_text is not None and rule and rule.strip():
            cand_text = _synthesize_candidate_text(cand_text, rule)
            candidate_bytes = len(cand_text.encode("utf-8"))
    else:
        cand_err = None
        cand_text = _synthesize_candidate_text(baseline_text, rule or "")
        candidate_bytes = len(cand_text.encode("utf-8"))

    # 1. Non-empty valid UTF-8
    if cand_err is not None or cand_text is None or not cand_text.strip():
        invariants_failed.append("utf8_non_empty")
        reasons.append(cand_err or "Candidate content is empty.")
        safe_cand_text = ""
    else:
        invariants_passed.append("utf8_non_empty")
        safe_cand_text = cand_text

    # 2. Byte cap
    if candidate_bytes > max_bytes:
        invariants_failed.append("max_bytes")
        reasons.append(f"Candidate size {candidate_bytes} bytes exceeds cap of {max_bytes} bytes.")
    else:
        invariants_passed.append("max_bytes")

    # 3. Untrusted / authority-collapse markers
    marker_match = UNTRUSTED_MARKERS_RE.search(safe_cand_text) if safe_cand_text else None
    if marker_match is not None:
        invariants_failed.append("no_untrusted_markers")
        reasons.append(f"Untrusted marker detected: {marker_match.group(0)!r}.")
    else:
        invariants_passed.append("no_untrusted_markers")

    # 4. Newly introduced duplicate markdown bullets
    base_counts = _normalize_bullet_counts(baseline_text) if baseline_path is not None else Counter()
    cand_counts = _normalize_bullet_counts(safe_cand_text)
    new_dups = [
        b for b, count in sorted(cand_counts.items())
        if count > 1 and count > base_counts.get(b, 0)
    ]
    if new_dups:
        invariants_failed.append("no_duplicate_bullets")
        preview = new_dups[0][:60]
        reasons.append(f"Introduced {len(new_dups)} duplicate bullet(s), e.g. {preview!r}.")
    else:
        invariants_passed.append("no_duplicate_bullets")

    # 5. Token-delta efficiency budget
    baseline_tokens = estimate_tokens(baseline_text) if baseline_path is not None else 0
    candidate_tokens = estimate_tokens(safe_cand_text)
    token_delta = candidate_tokens - baseline_tokens
    byte_delta = candidate_bytes - baseline_bytes
    if token_delta > max_token_delta:
        invariants_failed.append("token_delta_cap")
        reasons.append(
            f"Token delta +{token_delta} exceeds max_token_delta {max_token_delta}."
        )
    else:
        invariants_passed.append("token_delta_cap")

    # 6. Deterministic invariant suite
    suite_pass_rate: float | None = None
    if suite != "none":
        ok, rate, msg = _run_invariant_suite(suite)
        suite_pass_rate = round(rate, 4)
        if ok:
            invariants_passed.append("suite_invariants")
        else:
            invariants_failed.append("suite_invariants")
            reasons.append(msg)

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return {
        "admitted": len(invariants_failed) == 0,
        "reasons": reasons,
        "baseline_bytes": baseline_bytes,
        "candidate_bytes": candidate_bytes,
        "byte_delta": byte_delta,
        "baseline_tokens": baseline_tokens,
        "candidate_tokens": candidate_tokens,
        "token_delta": token_delta,
        "max_token_delta": max_token_delta,
        "max_bytes": max_bytes,
        "suite": suite,
        "suite_pass_rate": suite_pass_rate,
        "invariants_passed": invariants_passed,
        "invariants_failed": invariants_failed,
        "elapsed_ms": elapsed_ms,
    }


def add_admit_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach `agy-eval admit` CLI arguments to an argparse parser."""
    parser.add_argument(
        "--candidate",
        default=None,
        help="Path to candidate living-memory markdown file.",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Path to baseline living-memory markdown file.",
    )
    parser.add_argument(
        "--rule",
        default=None,
        help="Rule text to append to --baseline (or --candidate) before gating.",
    )
    parser.add_argument(
        "--max-token-delta",
        type=int,
        default=DEFAULT_MAX_TOKEN_DELTA,
        help=f"Maximum allowed token growth over baseline (default: {DEFAULT_MAX_TOKEN_DELTA}).",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help=f"Maximum allowed candidate byte size (default: {DEFAULT_MAX_BYTES}).",
    )
    parser.add_argument(
        "--suite",
        choices=["security-channels", "regression", "none"],
        default=DEFAULT_ADMIT_SUITE,
        help=f"Deterministic invariant suite to execute (default: {DEFAULT_ADMIT_SUITE}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit clean machine-readable JSON on stdout.",
    )
    return parser


def print_human_admit(payload: dict[str, Any]) -> None:
    verdict = "ADMITTED" if payload["admitted"] else "REJECTED"
    suite_rate = (
        f"{payload['suite_pass_rate']:.2%}"
        if payload["suite_pass_rate"] is not None
        else "skipped"
    )
    print(f"agy-eval admit | {verdict} | suite={payload['suite']} ({suite_rate})")
    print(
        f"  bytes: {payload['baseline_bytes']} -> {payload['candidate_bytes']} "
        f"({payload['byte_delta']:+d}, cap={payload['max_bytes']})"
    )
    print(
        f"  tokens: {payload['baseline_tokens']} -> {payload['candidate_tokens']} "
        f"({payload['token_delta']:+d}, max_delta={payload['max_token_delta']})"
    )
    print(f"  elapsed: {payload['elapsed_ms']:.2f}ms")
    if payload["invariants_passed"]:
        print(f"  passed: {', '.join(payload['invariants_passed'])}")
    if payload["invariants_failed"]:
        print(f"  failed: {', '.join(payload['invariants_failed'])}")
        for reason in payload["reasons"]:
            print(f"    - {reason}")


def run_admit_namespace(args: argparse.Namespace) -> int:
    candidate_path = Path(args.candidate).expanduser() if args.candidate else None
    baseline_path = Path(args.baseline).expanduser() if args.baseline else None
    if candidate_path is None and (baseline_path is None or not (args.rule or "").strip()):
        print(
            "Error: provide --candidate or both --baseline and --rule.",
            file=sys.stderr,
        )
        return 2
    for label, p in (("--candidate", candidate_path), ("--baseline", baseline_path)):
        if p is not None and not p.is_file():
            print(f"Error: {label} file not found: {p}", file=sys.stderr)
            return 2

    try:
        payload = evaluate_admission(
            candidate_path=candidate_path,
            baseline_path=baseline_path,
            rule=args.rule,
            max_token_delta=args.max_token_delta,
            max_bytes=args.max_bytes,
            suite=args.suite,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: admission check failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print_human_admit(payload)
    return 0 if payload["admitted"] else 2


def main_admit(argv: Sequence[str] | None = None) -> int:
    """Zero-inspect_ai CLI entry point for `agy-eval admit`."""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    parser = argparse.ArgumentParser(
        prog="agy-eval admit",
        description="Empirically gate a living-memory candidate rule or file before adoption.",
    )
    add_admit_arguments(parser)
    return run_admit_namespace(parser.parse_args(argv))
