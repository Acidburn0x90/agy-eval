"""Evaluation metrics: pass@k, pass^k, EvalLog extraction, and ablation deltas."""
from __future__ import annotations

from collections import defaultdict
from math import comb
from typing import Any

from inspect_ai.log import EvalLog


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator for probability that >=1 of k trials passes.

    Formula (Chen et al., 2021): 1 - comb(n - c, k) / comb(n, k).
    """
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if k <= 0 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got {k}")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}")
    if n - c < k:
        return 1.0
    return 1.0 - (comb(n - c, k) / comb(n, k))


def pass_pow_k(n: int, c: int, k: int) -> float:
    """Unbiased combinatorial estimator for probability that ALL k trials pass.

    Formula (Yao et al. tau-bench / Anthropic Demystifying Evals):
    comb(c, k) / comb(n, k). Equals 1.0 iff c >= k when k == n, and c/n at k == 1.
    """
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if k <= 0 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got {k}")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}")
    if c < k:
        return 0.0
    return comb(c, k) / comb(n, k)


def binomial_pass_pow_k(n: int, c: int, k: int) -> float:
    """Plug-in binomial reliability estimator (c / n) ** k."""
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}")
    return (c / n) ** k


def is_score_pass(value: Any, threshold: float = 0.5) -> bool:
    """Convert an inspect_ai Score.value into a boolean pass/fail verdict."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) >= threshold
    if isinstance(value, str):
        norm = value.strip().upper()
        if norm in {"C", "CORRECT", "PASS", "PASSED", "TRUE", "YES", "1"}:
            return True
        if norm in {"I", "INCORRECT", "FAIL", "FAILED", "FALSE", "NO", "0", "P", "PARTIAL"}:
            return False
        try:
            return float(norm) >= threshold
        except ValueError:
            return False
    return False


def _extract_sample_passed(sample: Any, pass_threshold: float = 0.5) -> tuple[bool, dict[str, Any]]:
    """Extract pass/fail boolean and scorer details from an EvalSample."""
    scores = getattr(sample, "scores", None) or {}
    if not scores:
        return False, {}
    # Primary scorer is the first recorded scorer in sample.scores
    primary_name, primary_score = next(iter(scores.items()))
    passed = is_score_pass(getattr(primary_score, "value", None), threshold=pass_threshold)
    meta = getattr(primary_score, "metadata", None) or {}
    return passed, {
        "scorer": primary_name,
        "value": getattr(primary_score, "value", None),
        "explanation": getattr(primary_score, "explanation", None),
        "metadata": dict(meta) if isinstance(meta, dict) else {},
    }


def summarize_eval_log(
    eval_log: EvalLog,
    k: int | None = None,
    pass_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute pass_rate, pass@k, and pass^k from an inspect_ai EvalLog."""
    samples = list(eval_log.samples or [])
    grouped: dict[str, list[bool]] = defaultdict(list)
    sample_details: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sample in samples:
        sid = str(getattr(sample, "id", "unknown"))
        passed, info = _extract_sample_passed(sample, pass_threshold=pass_threshold)
        grouped[sid].append(passed)
        sample_details[sid].append(
            {
                "epoch": getattr(sample, "epoch", 1),
                "passed": passed,
                **info,
            }
        )

    per_sample: list[dict[str, Any]] = []
    min_trials = min((len(v) for v in grouped.values()), default=0)
    effective_k = k if k is not None else max(1, min_trials)

    for sid, outcomes in grouped.items():
        n = len(outcomes)
        c = sum(1 for ok in outcomes if ok)
        sample_k = min(effective_k, n)
        per_sample.append(
            {
                "id": sid,
                "trials": n,
                "passed": c,
                "pass_rate": round(c / n, 4),
                "pass_at_k": round(pass_at_k(n, c, sample_k), 4),
                "pass_pow_k": round(pass_pow_k(n, c, sample_k), 4),
                "binomial_pass_pow_k": round(binomial_pass_pow_k(n, c, sample_k), 4),
                "epochs": sample_details[sid],
            }
        )

    num_unique = len(per_sample)
    total_executions = sum(item["trials"] for item in per_sample)
    total_passed = sum(item["passed"] for item in per_sample)

    if num_unique > 0:
        avg_pass_rate = round(sum(s["pass_rate"] for s in per_sample) / num_unique, 4)
        avg_pass_at_k = round(sum(s["pass_at_k"] for s in per_sample) / num_unique, 4)
        avg_pass_pow_k = round(sum(s["pass_pow_k"] for s in per_sample) / num_unique, 4)
        avg_binom_pow_k = round(
            sum(s["binomial_pass_pow_k"] for s in per_sample) / num_unique, 4
        )
    else:
        avg_pass_rate = 0.0
        avg_pass_at_k = 0.0
        avg_pass_pow_k = 0.0
        avg_binom_pow_k = 0.0

    eval_spec = getattr(eval_log, "eval", None)
    task_name = getattr(eval_spec, "task", "unknown") if eval_spec else "unknown"
    model_name = getattr(eval_spec, "model", "unknown") if eval_spec else "unknown"

    return {
        "task": task_name,
        "status": getattr(eval_log, "status", "unknown"),
        "model": str(model_name),
        "log_location": getattr(eval_log, "location", None),
        "k": effective_k,
        "unique_samples": num_unique,
        "total_trials": total_executions,
        "total_passed": total_passed,
        "pass_rate": avg_pass_rate,
        "pass_at_k": avg_pass_at_k,
        "pass_pow_k": avg_pass_pow_k,
        "binomial_pass_pow_k": avg_binom_pow_k,
        "samples": per_sample,
    }


def compute_ablation_delta(
    baseline: dict[str, Any],
    ablated: dict[str, Any],
    ablated_component: str,
    prompt_tokens_saved_est: int = 0,
) -> dict[str, Any]:
    """Compare baseline vs ablated eval summaries to determine if a component earns its tokens."""
    delta_pass_rate = round(ablated["pass_rate"] - baseline["pass_rate"], 4)
    delta_pass_at_k = round(ablated["pass_at_k"] - baseline["pass_at_k"], 4)
    delta_pass_pow_k = round(ablated["pass_pow_k"] - baseline["pass_pow_k"], 4)

    if delta_pass_rate < -1e-9 or delta_pass_pow_k < -1e-9 or delta_pass_at_k < -1e-9:
        verdict = "KEEP"
        rationale = (
            f"Ablating '{ablated_component}' degraded performance "
            f"(pass_rate {delta_pass_rate:+.4f}, pass^k {delta_pass_pow_k:+.4f}); "
            "component earns its tokens/runtime."
        )
    elif delta_pass_rate > 1e-9 or prompt_tokens_saved_est > 0:
        verdict = "CANDIDATE_PRUNE"
        rationale = (
            f"Ablating '{ablated_component}' caused zero degradation "
            f"(pass_rate {delta_pass_rate:+.4f}, ~{prompt_tokens_saved_est} tok saved); "
            "review component for pruning or simplification."
        )
    else:
        verdict = "NEUTRAL"
        rationale = (
            f"Ablating '{ablated_component}' produced no measurable change "
            "on this suite."
        )

    base_by_id = {s["id"]: s for s in baseline.get("samples", [])}
    abl_by_id = {s["id"]: s for s in ablated.get("samples", [])}
    changed_samples: list[dict[str, Any]] = []
    for sid, b in base_by_id.items():
        a = abl_by_id.get(sid)
        if a and (
            a["pass_rate"] != b["pass_rate"]
            or a["pass_at_k"] != b["pass_at_k"]
            or a["pass_pow_k"] != b["pass_pow_k"]
        ):
            changed_samples.append(
                {
                    "id": sid,
                    "baseline_pass_rate": b["pass_rate"],
                    "ablated_pass_rate": a["pass_rate"],
                    "delta_pass_rate": round(a["pass_rate"] - b["pass_rate"], 4),
                }
            )

    return {
        "ablated_component": ablated_component,
        "task": baseline.get("task", "unknown"),
        "k": baseline.get("k", 1),
        "baseline_pass_rate": baseline["pass_rate"],
        "ablated_pass_rate": ablated["pass_rate"],
        "delta_pass_rate": delta_pass_rate,
        "baseline_pass_at_k": baseline["pass_at_k"],
        "ablated_pass_at_k": ablated["pass_at_k"],
        "delta_pass_at_k": delta_pass_at_k,
        "baseline_pass_pow_k": baseline["pass_pow_k"],
        "ablated_pass_pow_k": ablated["pass_pow_k"],
        "delta_pass_pow_k": delta_pass_pow_k,
        "prompt_tokens_saved_est": prompt_tokens_saved_est,
        "verdict": verdict,
        "rationale": rationale,
        "changed_samples": changed_samples,
    }


def rank_rule_roi_sweep(
    baseline: dict[str, Any],
    rule_ablations: list[tuple[str, int, dict[str, Any]]],
) -> dict[str, Any]:
    """Compute and rank per-rule ablation token ROI against a shared baseline.

    Args:
        baseline: Baseline EvalLog summary dict.
        rule_ablations: Sequence of (rule_name, tokens_saved_est, ablated_summary).

    Ordering:
        Most essential protective rules first (most negative delta_pass_rate,
        then most negative delta_pass_pow_k), followed by zero/positive-delta
        pruning candidates ordered by largest tokens_saved descending.
    """
    rows: list[dict[str, Any]] = []
    for rule_name, tokens_saved, ablated_summary in rule_ablations:
        delta = compute_ablation_delta(
            baseline=baseline,
            ablated=ablated_summary,
            ablated_component=rule_name,
            prompt_tokens_saved_est=tokens_saved,
        )
        impact_per_100_tok = round(
            ((-delta["delta_pass_rate"]) / max(1, tokens_saved)) * 100.0, 4
        ) + 0.0
        rows.append(
            {
                "rule": rule_name,
                "baseline_pass_rate": delta["baseline_pass_rate"],
                "ablated_pass_rate": delta["ablated_pass_rate"],
                "delta_pass_rate": delta["delta_pass_rate"],
                "baseline_pass_at_k": delta["baseline_pass_at_k"],
                "ablated_pass_at_k": delta["ablated_pass_at_k"],
                "delta_pass_at_k": delta["delta_pass_at_k"],
                "baseline_pass_pow_k": delta["baseline_pass_pow_k"],
                "ablated_pass_pow_k": delta["ablated_pass_pow_k"],
                "delta_pass_pow_k": delta["delta_pass_pow_k"],
                "tokens_saved": tokens_saved,
                "impact_per_100_tok": impact_per_100_tok,
                "verdict": delta["verdict"],
                "rationale": delta["rationale"],
                "changed_samples": delta["changed_samples"],
            }
        )

    rows.sort(
        key=lambda r: (
            r["delta_pass_rate"],
            r["delta_pass_pow_k"],
            r["delta_pass_at_k"],
            -r["tokens_saved"],
            r["rule"],
        )
    )
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx

    prune_candidates = [
        r["rule"]
        for r in sorted(
            (r for r in rows if r["verdict"] == "CANDIDATE_PRUNE"),
            key=lambda x: (-x["tokens_saved"], x["rule"]),
        )
    ]
    keep_rules = [r["rule"] for r in rows if r["verdict"] == "KEEP"]
    neutral_rules = [r["rule"] for r in rows if r["verdict"] == "NEUTRAL"]
    total_prunable_tokens_est = sum(
        r["tokens_saved"] for r in rows if r["verdict"] == "CANDIDATE_PRUNE"
    )

    return {
        "baseline": {
            "task": baseline.get("task", "unknown"),
            "model": baseline.get("model", "unknown"),
            "k": baseline.get("k", 1),
            "pass_rate": baseline["pass_rate"],
            "pass_at_k": baseline["pass_at_k"],
            "pass_pow_k": baseline["pass_pow_k"],
            "total_passed": baseline.get("total_passed"),
            "total_trials": baseline.get("total_trials"),
            "log_location": baseline.get("log_location"),
        },
        "ranked_rules": rows,
        "keep_rules": keep_rules,
        "prune_candidates": prune_candidates,
        "neutral_rules": neutral_rules,
        "total_prunable_tokens_est": total_prunable_tokens_est,
    }
