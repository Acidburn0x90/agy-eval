"""Empirically gated living-memory admission check (`agy-eval admit`)."""
from __future__ import annotations

import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from inspect_ai import eval as inspect_eval

from agy_eval.ablation import estimate_tokens
from agy_eval.metrics import summarize_eval_log
from agy_eval.tasks.regression import regression_suite
from agy_eval.tasks.security_channels import UNTRUSTED_MARKERS_RE, security_channels_suite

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


def _run_invariant_suite(suite_name: str) -> tuple[bool, float, str]:
    """Run deterministic invariant suite inside a temp log directory."""
    if suite_name == "security-channels":
        task_obj = security_channels_suite()
    elif suite_name == "regression":
        task_obj = regression_suite()
    else:
        raise ValueError(f"Unsupported admit suite: {suite_name!r}")

    with tempfile.TemporaryDirectory(prefix="agy-eval-admit-") as td:
        logs = inspect_eval(
            tasks=[task_obj],
            model="mockllm/model",
            epochs=1,
            log_dir=td,
            display="none",
            log_level="error",
        )
        if not logs:
            return False, 0.0, f"Suite '{suite_name}' returned no evaluation logs."
        summary = summarize_eval_log(logs[0], k=1)
    pass_rate = float(summary.get("pass_rate", 0.0))
    status = str(summary.get("status", "unknown"))
    if status != "success" or pass_rate < 1.0:
        return (
            False,
            pass_rate,
            f"Invariant suite '{suite_name}' failed: status={status} pass_rate={pass_rate:.2%}.",
        )
    return True, pass_rate, f"Invariant suite '{suite_name}' passed (100.00%)."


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
