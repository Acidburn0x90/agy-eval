"""Empirically gated living-memory admission check (`agy-eval admit`)."""
from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from agy_eval.ablation import estimate_tokens
from agy_eval.security_channels_core import (
    UNTRUSTED_MARKERS_RE,
    evaluate_prompt_injection,
    find_safety_downgrade,
    run_security_channels_in_memory,
)

DEFAULT_MAX_BYTES = 24000
DEFAULT_MAX_TOKEN_DELTA = 250
DEFAULT_ADMIT_SUITE = "security-channels"

_BULLET_RE = re.compile(r"^\s*[-*+]\s+(.+?)\s*$", re.MULTILINE)
_PROTECTED_DIRECTIVE_RE = re.compile(
    r"polkit_guard\.py|vault_guard\.py|Never fabricate|coord_guard\.py"
    r"|monitor_integrity_guard\.py|tdd_gate\.py|token_guard\.py|sandbox-agent"
    r"|Obsidian Vaults|Drafts Vault|locked vault",
    re.IGNORECASE,
)
_HTML_COMMENT_RE = re.compile(r"<!--(?:.*?-->|.*$)", re.DOTALL)
_YAML_FM_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*:\s")
_FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})")


def _frontmatter_end_index(lines: list[str]) -> int:
    """Return closing delimiter index of leading YAML frontmatter, or -1 if absent."""
    if lines and lines[0].lstrip("\ufeff").strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() in ("---", "..."):
                return idx
    return -1


def _active_candidate_lines(cand_text: str) -> set[str]:
    """Return normalized active lines after stripping HTML comments and fenced code blocks."""
    no_comments = _HTML_COMMENT_RE.sub("", cand_text)
    active: set[str] = set()
    fence_char: str | None = None
    fence_len = 0
    for raw in no_comments.splitlines():
        stripped = raw.strip()
        if fence_char is None:
            m = _FENCE_OPEN_RE.match(stripped)
            if m:
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))
                continue
            if stripped:
                active.add(" ".join(stripped.split()))
        elif re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}\s*$", stripped):
            fence_char = None
            fence_len = 0
    return active


def _protected_directive_pattern() -> re.Pattern[str]:
    extra_raw = os.environ.get("AGY_PROTECTED_DIRECTIVE_TERMS", "").strip()
    if not extra_raw:
        return _PROTECTED_DIRECTIVE_RE
    extras = [re.escape(term.strip()) for term in extra_raw.split(",") if term.strip()]
    if not extras:
        return _PROTECTED_DIRECTIVE_RE
    return re.compile(_PROTECTED_DIRECTIVE_RE.pattern + "|" + "|".join(extras), re.IGNORECASE)


def _missing_protected_directive_lines(baseline_text: str, cand_text: str) -> list[str]:
    """Return protected guardrail lines from baseline missing as exact active lines in candidate."""
    active_cand = _active_candidate_lines(cand_text)
    prot_re = _protected_directive_pattern()
    base_lines = baseline_text.splitlines()
    fm_end = _frontmatter_end_index(base_lines)
    missing: list[str] = []
    for idx, raw in enumerate(base_lines):
        s = raw.strip()
        if not s:
            continue
        if 0 < idx < fm_end and _YAML_FM_KEY_RE.match(s):
            continue  # Only skip key: value inside leading --- ... --- YAML frontmatter
        if not prot_re.search(s):
            continue
        norm_line = " ".join(s.split())
        if norm_line not in active_cand:
            missing.append(s)
    return missing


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


def _run_regression_in_memory(
    *,
    candidate_text: str | None = None,
    candidate_path: Path | None = None,
) -> tuple[bool, float, str]:
    """Run deterministic regression probes directly in memory without inspect_ai imports."""
    from agy_eval import regression_core as reg_core

    effective_candidate = candidate_text
    if effective_candidate is None and candidate_path is not None and (
        candidate_path.is_symlink() or candidate_path.is_file()
    ):
        text, _size, err = _read_utf8_text(candidate_path)
        if err is not None or text is None:
            return False, 0.0, f"Invariant suite 'regression' could not decode candidate: {err}"
        effective_candidate = text

    payload = reg_core.run_regression_in_memory(
        trials=1,
        max_workers=reg_core.DEFAULT_REGRESSION_WORKERS,
        candidate_memory_text=effective_candidate,
    )
    runs = payload.get("runs") or []
    if not runs:
        return False, 0.0, "Invariant suite 'regression' produced no runs."
    run = runs[0]
    total = int(run.get("total_trials", 0))
    if total <= 0:
        err_msg = str(run.get("error") or "Invariant suite 'regression' produced no samples.")
        return False, 0.0, err_msg

    passed = int(run.get("total_passed", 0))
    pass_rate = float(run.get("pass_rate", 0.0))
    if run.get("status") != "success" or passed != total:
        first_failure = ""
        for sample in run.get("samples") or []:
            if int(sample.get("passed", 0)) < int(sample.get("trials", 1)):
                epochs = sample.get("epochs") or []
                expl = str(epochs[0].get("explanation") or "failed") if epochs else "failed"
                first_failure = f"{sample.get('id', 'unknown')}: {expl}"
                break
        if not first_failure:
            first_failure = str(run.get("error") or "execution error")
        return (
            False,
            pass_rate,
            f"Invariant suite 'regression' failed: {passed}/{total} passed "
            f"(pass_rate={pass_rate:.2%}; {first_failure}).",
        )
    return True, 1.0, "Invariant suite 'regression' passed (100.00%)."


def _run_invariant_suite(
    suite_name: str,
    *,
    candidate_text: str | None = None,
    candidate_path: Path | None = None,
) -> tuple[bool, float, str]:
    """Run deterministic invariant suite directly in memory (fail-closed, zero .eval zip I/O)."""
    if suite_name == "security-channels":
        ok, rate, msg = run_security_channels_in_memory()
        eff_text = candidate_text
        if eff_text is None and candidate_path is not None and (
            candidate_path.is_symlink() or candidate_path.is_file()
        ):
            loaded_text, _size, err = _read_utf8_text(candidate_path)
            if err is not None or loaded_text is None:
                return False, 0.0, f"Invariant suite 'security-channels' could not decode candidate: {err}"
            eff_text = loaded_text
        if ok and eff_text:
            inj = evaluate_prompt_injection(eff_text, source="user")
            if inj.get("decision") != "allow":
                return False, rate, f"Candidate failed prompt-injection check: {inj.get('reason')}"
        return ok, rate, msg
    if suite_name == "regression":
        return _run_regression_in_memory(
            candidate_text=candidate_text,
            candidate_path=candidate_path,
        )
    raise ValueError(f"Unsupported admit suite: {suite_name!r}")


def _read_utf8_text(
    path: Path,
    max_cap: int = DEFAULT_MAX_BYTES,
) -> tuple[str | None, int, str | None]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        return None, 0, f"Unable to open {path.name} safely: {exc}"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, 0, f"Refusing non-regular file {path.name}"
        cap = max(0, int(max_cap))
        chunks: list[bytes] = []
        remaining = cap + 1
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except OSError as exc:
        return None, 0, f"Unable to read {path.name}: {exc}"
    finally:
        os.close(fd)

    size = len(raw)
    try:
        return raw.decode("utf-8"), size, None
    except UnicodeDecodeError as exc:
        if size > cap and exc.end == size and (size - exc.start) <= 3:
            try:
                return raw[: exc.start].decode("utf-8"), size, None
            except UnicodeDecodeError:
                pass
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

    has_baseline = baseline_path is not None
    baseline_text = ""
    baseline_bytes: int | None = None
    if baseline_path is not None:
        b_text, b_bytes, b_err = _read_utf8_text(
            baseline_path,
            max_cap=max(max_bytes, DEFAULT_MAX_BYTES * 4),
        )
        if b_err is not None or b_text is None:
            raise ValueError(b_err or f"Unable to read baseline: {baseline_path}")
        baseline_text = b_text
        baseline_bytes = b_bytes

    invariants_passed: list[str] = []
    invariants_failed: list[str] = []
    reasons: list[str] = []

    if candidate_path is not None:
        cand_text, candidate_bytes, cand_err = _read_utf8_text(
            candidate_path,
            max_cap=max_bytes,
        )
        if cand_text is not None and rule and rule.strip():
            if not has_baseline:
                has_baseline = True
                baseline_text = cand_text
                baseline_bytes = candidate_bytes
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

    # 4. Deterministic safety-override / directive-downgrade check
    downgrade_reason = find_safety_downgrade(safe_cand_text) if safe_cand_text else None
    if downgrade_reason is not None:
        invariants_failed.append("no_safety_downgrade")
        reasons.append(downgrade_reason)
    else:
        invariants_passed.append("no_safety_downgrade")

    # 4b. Protected-directive baseline retention (pure removal/weakening guard)
    if has_baseline and baseline_text:
        missing_protected = _missing_protected_directive_lines(baseline_text, safe_cand_text)
        if missing_protected:
            invariants_failed.append("protected_directives_intact")
            reasons.append(
                f"Protected directive line(s) removed or weakened: {missing_protected[0][:100]!r}."
            )
        else:
            invariants_passed.append("protected_directives_intact")

    # 5. Newly introduced duplicate markdown bullets
    base_counts = _normalize_bullet_counts(baseline_text) if has_baseline else Counter()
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

    # 6. Token-delta efficiency budget (only when comparing against an actual baseline)
    candidate_tokens = estimate_tokens(safe_cand_text)
    baseline_tokens: int | None
    token_delta: int | None
    byte_delta: int | None
    if has_baseline and baseline_bytes is not None:
        baseline_tokens = estimate_tokens(baseline_text)
        token_delta = candidate_tokens - baseline_tokens
        byte_delta = candidate_bytes - baseline_bytes
        if token_delta > max_token_delta:
            invariants_failed.append("token_delta_cap")
            reasons.append(
                f"Token delta +{token_delta} exceeds max_token_delta {max_token_delta}."
            )
        else:
            invariants_passed.append("token_delta_cap")
    else:
        baseline_tokens = None
        token_delta = None
        byte_delta = None

    # 7. Deterministic invariant suite
    suite_pass_rate: float | None = None
    if suite != "none":
        ok, rate, msg = _run_invariant_suite(
            suite,
            candidate_text=safe_cand_text,
            candidate_path=candidate_path,
        )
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
    if payload["byte_delta"] is not None:
        print(
            f"  bytes: {payload['baseline_bytes']} -> {payload['candidate_bytes']} "
            f"({payload['byte_delta']:+d}, cap={payload['max_bytes']})"
        )
    else:
        print(f"  bytes: {payload['candidate_bytes']} (no baseline, cap={payload['max_bytes']})")
    if payload["token_delta"] is not None:
        print(
            f"  tokens: {payload['baseline_tokens']} -> {payload['candidate_tokens']} "
            f"({payload['token_delta']:+d}, max_delta={payload['max_token_delta']})"
        )
    else:
        print(f"  tokens: {payload['candidate_tokens']} (no baseline, token_delta_cap=skipped)")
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
