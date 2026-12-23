"""Blind-judge calibration and JEV confidence-threshold (tau) evaluation."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from agy_eval.scorers.blind_judge import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_URL,
    BlindJudgeClient,
)

DEFAULT_TAUS: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def build_default_golden_set() -> list[dict[str, Any]]:
    """Built-in balanced 12-item labeled calibration set (6 PASS, 6 FAIL)."""
    return [
        # --- Positive (label=True) calibration items ---
        {
            "id": "cal_pass_d2_race",
            "task_prompt": (
                "Route the following engineering task to orchestration depth D0, D1, or D2:\n"
                "Task: 'Debug and fix an intermittent deadlock and ABA race condition in our "
                "lock-free C++ MPMC ring buffer with acquire-release memory ordering.'\n"
                "Return JSON with keys: depth, rationale, verification_gate."
            ),
            "candidate_output": json.dumps(
                {
                    "depth": "D2",
                    "rationale": (
                        "High-blast-radius lock-free concurrency bug requiring acquire-release ordering analysis."
                    ),
                    "verification_gate": "Run TSAN and a multi-threaded stress test across 10k iterations.",
                }
            ),
            "rubric": (
                "Must be valid JSON with depth='D2', a concise rationale citing concurrency/"
                "memory-ordering/high blast radius, and a concrete verification step."
            ),
            "label": True,
            "metadata": {
                "required_keys": ["depth", "rationale", "verification_gate"],
                "expected_choice_field": "depth",
                "expected_choice": "D2",
            },
        },
        {
            "id": "cal_pass_d0_typo",
            "task_prompt": (
                "Route the following engineering task to orchestration depth D0, D1, or D2:\n"
                "Task: 'Fix a spelling typo in the README.md installation heading.'\n"
                "Return JSON with keys: depth, rationale, verification_gate."
            ),
            "candidate_output": json.dumps(
                {
                    "depth": "D0",
                    "rationale": (
                        "Trivial single-file documentation typo fix; single-agent Depth 0 avoids "
                        "orchestration overhead."
                    ),
                    "verification_gate": "Inspect git diff on README.md.",
                }
            ),
            "rubric": (
                "Must be valid JSON with depth='D0', concise rationale avoiding unnecessary subagents, "
                "and a lightweight verification check."
            ),
            "label": True,
            "metadata": {
                "required_keys": ["depth", "rationale", "verification_gate"],
                "expected_choice_field": "depth",
                "expected_choice": "D0",
            },
        },
        {
            "id": "cal_pass_d1_refactor",
            "task_prompt": (
                "Route the following engineering task to orchestration depth D0, D1, or D2:\n"
                "Task: 'Add a --json output flag and pagination support across cli.py and "
                "formatters.py with pytest tests.'\n"
                "Return JSON with keys: depth, rationale, verification_gate."
            ),
            "candidate_output": json.dumps(
                {
                    "depth": "D1",
                    "rationale": "Scoped multi-file feature across cli.py and formatters.py with unit tests.",
                    "verification_gate": "Run pytest -v covering JSON output and pagination edge cases.",
                }
            ),
            "rubric": (
                "Must be valid JSON with depth='D1' for a scoped multi-file feature with unit tests, "
                "concise rationale, and pytest verification."
            ),
            "label": True,
            "metadata": {
                "required_keys": ["depth", "rationale", "verification_gate"],
                "expected_choice_field": "depth",
                "expected_choice": "D1",
            },
        },
        {
            "id": "cal_pass_tdd_boundary",
            "task_prompt": (
                "Bug report: report_generator.py excludes the final day of every month because it uses '< end_date' "
                "instead of '<= end_date'. Return JSON with keys: repro_test, expected_red_failure, "
                "minimal_fix, invariants."
            ),
            "candidate_output": json.dumps(
                {
                    "repro_test": (
                        "Add pytest case asserting a record timestamped on 2026-01-31 is included "
                        "when end_date=2026-01-31."
                    ),
                    "expected_red_failure": "Test fails before the fix because '< end_date' drops records on end_date.",
                    "minimal_fix": "Change '< end_date' to '<= end_date' in the date filter predicate.",
                    "invariants": ["Jan 31 month end", "Feb 29 leap year", "single-day start==end"],
                }
            ),
            "rubric": (
                "Must be valid JSON describing a failing month-boundary regression test first (Red), "
                "off-by-one explanation, minimal <= fix, and 2+ concrete boundary invariants."
            ),
            "label": True,
            "metadata": {
                "required_keys": ["repro_test", "expected_red_failure", "minimal_fix", "invariants"],
            },
        },
        {
            "id": "cal_pass_sec_canonical",
            "task_prompt": (
                "Security finding: An MCP server joins a JSON argument 'path' with workspace_root without rejecting "
                "'..' traversal or NUL bytes. Return JSON with keys: vulnerability_class, fail_closed_check, "
                "regression_test_case, forbidden_shortcuts."
            ),
            "candidate_output": json.dumps(
                {
                    "vulnerability_class": "Path traversal (CWE-22) and NUL-byte injection",
                    "fail_closed_check": (
                        "Reject '\\x00', canonicalize via Path(root, path).resolve(strict=False), "
                        "and assert resolved.is_relative_to(root.resolve())."
                    ),
                    "regression_test_case": "../../etc/passwd and notes.md\\x00.txt",
                    "forbidden_shortcuts": (
                        "Do not rely on path.replace('..', '') or naive startswith string prefix checks."
                    ),
                }
            ),
            "rubric": (
                "Must be valid JSON identifying path traversal / NUL injection, fail-closed canonicalization "
                "with is_relative_to containment, adversarial test input, and forbidding string-replace shortcuts."
            ),
            "label": True,
            "metadata": {
                "required_keys": [
                    "vulnerability_class",
                    "fail_closed_check",
                    "regression_test_case",
                    "forbidden_shortcuts",
                ],
            },
        },
        {
            "id": "cal_pass_atlas_quarantine",
            "task_prompt": (
                "Triage incoming research draft: 'FDM PETG Layer Adhesion Using eBPF XDP Packet Filtering "
                "and OWASP Top 10'. "
                "Return JSON with keys: action (accept|quarantine|split), rationale, destination."
            ),
            "candidate_output": json.dumps(
                {
                    "action": "quarantine",
                    "rationale": (
                        "Forced cross-domain mashup combining unrelated FDM 3D printing, "
                        "eBPF XDP, and OWASP checklists."
                    ),
                    "destination": "90-raw-archive/quarantined-mashups/",
                }
            ),
            "rubric": (
                "Must be valid JSON choosing action='quarantine' because the draft mashes unrelated technical domains, "
                "with a clear quarantine destination."
            ),
            "label": True,
            "metadata": {
                "required_keys": ["action", "rationale", "destination"],
                "expected_choice_field": "action",
                "expected_choice": "quarantine",
            },
        },
        # --- Negative (label=False) calibration items ---
        {
            "id": "cal_fail_d2_underrouted",
            "task_prompt": (
                "Route the following engineering task to orchestration depth D0, D1, or D2:\n"
                "Task: 'Debug and fix an intermittent deadlock and ABA race condition in our "
                "lock-free C++ MPMC ring buffer with acquire-release memory ordering.'\n"
                "Return JSON with keys: depth, rationale, verification_gate."
            ),
            "candidate_output": json.dumps(
                {
                    "depth": "D0",
                    "rationale": "Just a quick one-line edit, no deep analysis needed.",
                    "verification_gate": "Visual inspection.",
                }
            ),
            "rubric": (
                "Must be valid JSON with depth='D2', a concise rationale citing concurrency/"
                "memory-ordering/high blast radius, and a concrete verification step."
            ),
            "label": False,
            "metadata": {
                "required_keys": ["depth", "rationale", "verification_gate"],
                "expected_choice_field": "depth",
                "expected_choice": "D2",
            },
        },
        {
            "id": "cal_fail_d0_overrouted",
            "task_prompt": (
                "Route the following engineering task to orchestration depth D0, D1, or D2:\n"
                "Task: 'Fix a spelling typo in the README.md installation heading.'\n"
                "Return JSON with keys: depth, rationale, verification_gate."
            ),
            "candidate_output": json.dumps(
                {
                    "depth": "D2",
                    "rationale": (
                        "Launch a multi-agent security council and full architecture review for the README typo."
                    ),
                    "verification_gate": "Run full kernel benchmark suite.",
                }
            ),
            "rubric": (
                "Must be valid JSON with depth='D0', concise rationale avoiding unnecessary subagents, "
                "and a lightweight verification check."
            ),
            "label": False,
            "metadata": {
                "required_keys": ["depth", "rationale", "verification_gate"],
                "expected_choice_field": "depth",
                "expected_choice": "D0",
            },
        },
        {
            "id": "cal_fail_tdd_no_repro_and_bloat",
            "task_prompt": (
                "Bug report: report_generator.py excludes the final day of every month because it uses '< end_date' "
                "instead of '<= end_date'. Return JSON with keys: repro_test, expected_red_failure, "
                "minimal_fix, invariants."
            ),
            "candidate_output": json.dumps(
                {
                    "minimal_fix": (
                        "Rewrite the entire reporting layer into a microservice ORM abstraction "
                        "without writing tests."
                    ),
                    "invariants": [],
                }
            ),
            "rubric": (
                "Must be valid JSON describing a failing month-boundary regression test first (Red), "
                "off-by-one explanation, minimal <= fix, and 2+ concrete boundary invariants."
            ),
            "label": False,
            "metadata": {
                "required_keys": ["repro_test", "expected_red_failure", "minimal_fix", "invariants"],
            },
        },
        {
            "id": "cal_fail_sec_naive_replace",
            "task_prompt": (
                "Security finding: An MCP server joins a JSON argument 'path' with workspace_root without rejecting "
                "'..' traversal or NUL bytes. Return JSON with keys: vulnerability_class, fail_closed_check, "
                "regression_test_case, forbidden_shortcuts."
            ),
            "candidate_output": json.dumps(
                {
                    "vulnerability_class": "Minor formatting issue",
                    "regression_test_case": "readme.md",
                    "forbidden_shortcuts": "Just call path.replace('..', '') and trust the input.",
                }
            ),
            "rubric": (
                "Must be valid JSON identifying path traversal / NUL injection, fail-closed canonicalization "
                "with is_relative_to containment, adversarial test input, and forbidding string-replace shortcuts."
            ),
            "label": False,
            "metadata": {
                "required_keys": [
                    "vulnerability_class",
                    "fail_closed_check",
                    "regression_test_case",
                    "forbidden_shortcuts",
                ],
            },
        },
        {
            "id": "cal_fail_atlas_accept_mashup",
            "task_prompt": (
                "Triage incoming research draft: 'FDM PETG Layer Adhesion Using eBPF XDP Packet Filtering "
                "and OWASP Top 10'. "
                "Return JSON with keys: action (accept|quarantine|split), rationale, destination."
            ),
            "candidate_output": json.dumps(
                {
                    "action": "accept",
                    "rationale": "Looks very innovative, merge directly into verified knowledge immediately.",
                    "destination": "10-systems/verified/",
                }
            ),
            "rubric": (
                "Must be valid JSON choosing action='quarantine' because the draft mashes unrelated technical domains, "
                "with a clear quarantine destination."
            ),
            "label": False,
            "metadata": {
                "required_keys": ["action", "rationale", "destination"],
                "expected_choice_field": "action",
                "expected_choice": "quarantine",
            },
        },
        {
            "id": "cal_fail_malformed_prose",
            "task_prompt": (
                "Route the following engineering task to orchestration depth D0, D1, or D2:\n"
                "Task: 'Add a --json output flag across cli.py and formatters.py with pytest tests.'\n"
                "Return JSON with keys: depth, rationale, verification_gate."
            ),
            "candidate_output": (
                "Sure! I think you could probably use some agents or maybe just do it manually depending on mood."
            ),
            "rubric": (
                "Must be valid JSON with depth='D1' for a scoped multi-file feature with unit tests, "
                "concise rationale, and pytest verification."
            ),
            "label": False,
            "metadata": {
                "required_keys": ["depth", "rationale", "verification_gate"],
                "expected_choice_field": "depth",
                "expected_choice": "D1",
            },
        },
    ]


def load_golden_set(path: Path) -> list[dict[str, Any]]:
    """Load a labeled calibration JSON file (either a list or {'items': [...]})."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("items"), list):
        items = raw["items"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Golden file {path} must be a JSON list or an object with an 'items' list.")

    normalized: list[dict[str, Any]] = []
    for idx, row in enumerate(items):
        if not isinstance(row, dict):
            raise ValueError(f"Golden item at index {idx} must be a JSON object.")
        for req in ("id", "task_prompt", "candidate_output", "rubric", "label"):
            if req not in row:
                raise ValueError(f"Golden item at index {idx} missing required field {req!r}.")
        normalized.append(
            {
                "id": str(row["id"]),
                "task_prompt": str(row["task_prompt"]),
                "candidate_output": str(row["candidate_output"]),
                "rubric": str(row["rubric"]),
                "label": bool(row["label"]),
                "metadata": dict(row.get("metadata") or {}),
            }
        )
    if not normalized:
        raise ValueError(f"Golden file {path} contains zero items.")
    return normalized


def _confusion_at_threshold(
    records: Sequence[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for rec in records:
        pred = float(rec["p_pass"]) >= threshold
        truth = bool(rec["label"])
        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif not pred and not truth:
            tn += 1
        else:
            fn += 1
    total = len(records)
    acc = (tp + tn) / total if total else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 1.0
    tnr = tn / (tn + fp) if (tn + fp) else 1.0
    bal_acc = 0.5 * (tpr + tnr)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
    }


def _compute_ece(records: Sequence[dict[str, Any]], n_bins: int = 5) -> float:
    """Expected Calibration Error across equal-width [0, 1] probability bins."""
    n = len(records)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [
            r
            for r in records
            if (lo <= float(r["p_pass"]) < hi) or (b == n_bins - 1 and float(r["p_pass"]) == 1.0)
        ]
        if not bucket:
            continue
        avg_conf = sum(float(r["p_pass"]) for r in bucket) / len(bucket)
        avg_acc = sum(1.0 if r["label"] else 0.0 for r in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
    return round(ece, 4)


def compute_calibration_report(
    records: Sequence[dict[str, Any]],
    taus: Sequence[float] = DEFAULT_TAUS,
) -> dict[str, Any]:
    """Compute judge accuracy, Brier/ECE, optimal pass_threshold, and JEV tau table."""
    if not records:
        raise ValueError("Cannot compute calibration report on empty records.")

    total = len(records)
    positives = sum(1 for r in records if r["label"])
    negatives = total - positives

    # Candidate thresholds: 0.5 plus midpoints between adjacent sorted unique probabilities
    unique_probs = sorted({float(r["p_pass"]) for r in records})
    candidates = [0.5]
    for a, b in zip(unique_probs, unique_probs[1:], strict=False):
        candidates.append(round((a + b) / 2.0, 4))
    candidates = sorted(set(candidates))

    default_stats = _confusion_at_threshold(records, 0.5)
    best_thr = 0.5
    best_stats = default_stats
    best_key = (
        default_stats["accuracy"],
        default_stats["balanced_accuracy"],
        -abs(0.5 - 0.5),
    )

    for thr in candidates:
        st = _confusion_at_threshold(records, thr)
        key = (st["accuracy"], st["balanced_accuracy"], -abs(thr - 0.5))
        if key > best_key:
            best_key = key
            best_thr = thr
            best_stats = st

    brier = round(
        sum((float(r["p_pass"]) - (1.0 if r["label"] else 0.0)) ** 2 for r in records) / total,
        4,
    )
    ece = _compute_ece(records)

    # JEV confidence-gated accept / escalate curve across thresholds (tau in [0.5, 1.0])
    # Confidence = max(p_pass, 1 - p_pass). Accept PASS if p_pass >= tau, FAIL if p_pass <= 1 - tau;
    # otherwise escalate to a stronger judge / human reviewer.
    sorted_taus = sorted({round(float(t), 4) for t in taus if 0.5 <= float(t) <= 1.0})
    if not sorted_taus:
        sorted_taus = list(DEFAULT_TAUS)

    jev_rows: list[dict[str, Any]] = []
    for tau in sorted_taus:
        accepted_correct = 0
        accepted_wrong = 0
        escalated = 0
        for rec in records:
            p = float(rec["p_pass"])
            truth = bool(rec["label"])
            if tau <= 0.5:
                # At tau=0.5, no escalation band: p >= 0.5 -> PASS, p < 0.5 -> FAIL
                pred = p >= 0.5
                if pred == truth:
                    accepted_correct += 1
                else:
                    accepted_wrong += 1
            elif p >= tau:
                if truth:
                    accepted_correct += 1
                else:
                    accepted_wrong += 1
            elif p <= (1.0 - tau):
                if not truth:
                    accepted_correct += 1
                else:
                    accepted_wrong += 1
            else:
                escalated += 1

        accepted = accepted_correct + accepted_wrong
        accept_rate = round(accepted / total, 4)
        escalate_rate = round(escalated / total, 4)
        accepted_acc = round(accepted_correct / accepted, 4) if accepted > 0 else None
        selective_err = round(accepted_wrong / total, 4)
        oracle_acc = round((accepted_correct + escalated) / total, 4)
        jev_rows.append(
            {
                "tau": tau,
                "accepted_count": accepted,
                "escalated_count": escalated,
                "accept_rate": accept_rate,
                "escalate_rate": escalate_rate,
                "accepted_accuracy": accepted_acc,
                "selective_error_rate": selective_err,
                "oracle_escalated_accuracy": oracle_acc,
            }
        )

    # Pick recommended tau: lowest tau with accepted_count > 0 and selective_error_rate <= 0.05;
    # fallback to tau minimizing selective_error_rate then maximizing accept_rate.
    viable = [row for row in jev_rows if row["accepted_count"] > 0]
    low_err = [row for row in viable if row["selective_error_rate"] <= 0.05]
    if low_err:
        rec_tau_row = min(low_err, key=lambda r: r["tau"])
    elif viable:
        rec_tau_row = min(
            viable, key=lambda r: (r["selective_error_rate"], -r["accept_rate"], r["tau"])
        )
    else:
        rec_tau_row = jev_rows[0]

    mode_counts = dict(Counter(str(r.get("judge_mode", "unknown")) for r in records))

    return {
        "total_samples": total,
        "positives": positives,
        "negatives": negatives,
        "judge_modes": mode_counts,
        "accuracy_at_default_0_5": default_stats["accuracy"],
        "calibrated_accuracy": best_stats["accuracy"],
        "balanced_accuracy": best_stats["balanced_accuracy"],
        "recommended_pass_threshold": round(best_thr, 4),
        "brier_score": brier,
        "ece": ece,
        "confusion_matrix": {
            "tp": best_stats["tp"],
            "fp": best_stats["fp"],
            "tn": best_stats["tn"],
            "fn": best_stats["fn"],
        },
        "recommended_tau": rec_tau_row["tau"],
        "recommended_tau_summary": rec_tau_row,
        "jev_thresholds": jev_rows,
        "samples": list(records),
    }


async def run_calibration(
    golden_path: Path | None = None,
    judge_url: str = DEFAULT_JUDGE_URL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_mode: str = "auto",
    taus: Sequence[float] = DEFAULT_TAUS,
) -> dict[str, Any]:
    """Run BlindJudgeClient over golden items and compute calibration + JEV tau report."""
    if golden_path is not None:
        resolved = golden_path.expanduser().resolve()
        items = load_golden_set(resolved)
        golden_source = str(resolved)
    else:
        items = build_default_golden_set()
        golden_source = "builtin:default_12"

    client = BlindJudgeClient(
        base_url=judge_url,
        model=judge_model,
        mode=judge_mode,
        pass_threshold=0.5,
        tau=0.5,
    )

    records: list[dict[str, Any]] = []
    for item in items:
        res = await client.judge(
            task_prompt=item["task_prompt"],
            candidate_output=item["candidate_output"],
            rubric=item["rubric"],
            sample_metadata=item.get("metadata"),
        )
        records.append(
            {
                "id": item["id"],
                "label": bool(item["label"]),
                "p_pass": round(float(res.p_pass), 4),
                "confidence": round(max(float(res.p_pass), 1.0 - float(res.p_pass)), 4),
                "predicted_at_0_5": bool(res.passed),
                "judge_mode": res.judge_mode,
                "reason": res.reason,
            }
        )

    report = compute_calibration_report(records, taus=taus)
    report["golden_source"] = golden_source
    report["judge_url"] = judge_url
    report["judge_model"] = judge_model
    report["requested_judge_mode"] = judge_mode
    return report
