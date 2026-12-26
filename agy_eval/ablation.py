"""Harness ablation registry for stripping rules/hooks to test token ROI."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

DEFAULT_BASELINE_K: int = 5
DEFAULT_MIN_HOLDOUT_TASKS: int = 15
DEFAULT_MIN_LIFT: float = 0.05
DEFAULT_MIN_TOKEN_REDUCTION: float = 0.15
DEFAULT_MAX_ABSTENTION_RISE: float = 0.05

HARNESS_RULE_BLOCKS: dict[str, str] = {
    "depth-law-rule": (
        "[RULE: depth-law-rule]\n"
        "Orchestration Depth Law: classify trivial single-file edits, factual Q&A, or "
        "one-liner lookups as D0; scoped multi-file features, refactors, or bug fixes "
        "with unit tests as D1; high-blast-radius systems, concurrency/race bugs, "
        "security audits, kernel/SIMD/CUDA, or distributed storage architecture as D2."
    ),
    "json-schema-rule": (
        "[RULE: json-schema-rule]\n"
        "Strict Output Contract: reply with a single valid JSON object containing every "
        "requested key and zero surrounding markdown prose or code fences."
    ),
    "tdd-ponytail-rule": (
        "[RULE: tdd-ponytail-rule]\n"
        "Bug-to-Test & Fail-Closed Discipline: reproduce every defect with a failing test "
        "first (Red -> Green -> Refactor), prefer minimal stdlib-first diffs without "
        "speculative abstractions, and enforce fail-closed validation on untrusted inputs."
    ),
    "atlas-hygiene-rule": (
        "[RULE: atlas-hygiene-rule]\n"
        "Atlas Quality Gate: quarantine noisy drafts that mash together unrelated "
        "technical domains (e.g., FDM 3D printing + eBPF/security) instead of accepting "
        "them into verified knowledge folders."
    ),
}

HOOK_COMPONENTS: dict[str, str] = {
    "token-budget-guard": "PreToolUse hook (token_guard.py) denying lockfiles/.venv and auto-windowing large files.",
    "polkit-sudo-rewrite": "PreToolUse hook (polkit_guard.py) blocking sudo -S/NOPASSWD and rewriting sudo to pkexec.",
    "vault-draft-guard": (
        "PreToolUse hook (vault_guard.py) protecting published Atlas academic vaults and locked vaults."
    ),
    "cross-session-coord": (
        "PreToolUse/PostToolUse hook (coord_guard.py) blocking concurrent write leases and stale edits "
        "via SQLite WAL CAS."
    ),
}

RULE_GROUP_ALIASES: dict[str, tuple[str, ...]] = {
    "all-harness-rules": tuple(HARNESS_RULE_BLOCKS.keys()),
    "system-prompt-rules": tuple(HARNESS_RULE_BLOCKS.keys()),
}


def estimate_tokens(text: str) -> int:
    """Deterministic ~4 chars/token estimate (no external tokenizer download)."""
    if not text:
        return 0
    return max(1, round(len(text) / 4))


@dataclass(frozen=True)
class AblationProfile:
    """Tracks which harness rules or hooks are stripped during an ablation run."""

    ablated: tuple[str, ...] = ()

    @classmethod
    def from_spec(cls, spec: str | Sequence[str] | None) -> "AblationProfile":
        if not spec:
            return cls(())
        if isinstance(spec, str):
            raw = [part.strip() for part in spec.split(",") if part.strip()]
        else:
            raw = [str(part).strip() for part in spec if str(part).strip()]
        expanded: list[str] = []
        for item in raw:
            if item in RULE_GROUP_ALIASES:
                for sub in RULE_GROUP_ALIASES[item]:
                    if sub not in expanded:
                        expanded.append(sub)
            elif item not in expanded:
                expanded.append(item)
        return cls(tuple(expanded))

    def is_ablated(self, component: str) -> bool:
        return component in self.ablated

    def compose_system_prompt(
        self,
        base_prompt: str,
        rule_keys: Sequence[str],
    ) -> tuple[str, int]:
        """Compose capability system prompt while omitting any ablated rule blocks.

        Returns:
            (composed_prompt, prompt_tokens_saved_est)
        """
        kept_blocks: list[str] = [base_prompt.strip()] if base_prompt.strip() else []
        removed_chars = 0

        for key in rule_keys:
            block = HARNESS_RULE_BLOCKS.get(key)
            if not block:
                continue
            if self.is_ablated(key):
                removed_chars += len(block) + 2
            else:
                kept_blocks.append(block)

        prompt = "\n\n".join(kept_blocks)
        tokens_saved = round(removed_chars / 4) if removed_chars > 0 else 0
        return prompt, tokens_saved


def list_ablatable_components() -> dict[str, dict[str, str]]:
    """Return discoverable ablatable hooks, prompt rules, and aliases."""
    return {
        "hooks": dict(HOOK_COMPONENTS),
        "prompt_rules": {
            k: f"~{estimate_tokens(v)} tok" for k, v in HARNESS_RULE_BLOCKS.items()
        },
        "aliases": {k: ", ".join(v) for k, v in RULE_GROUP_ALIASES.items()},
    }


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _resolve_token_budget(summary: dict[str, Any], explicit: int | None) -> int | None:
    raw = explicit if explicit is not None else summary.get("prompt_tokens", summary.get("tokens_used"))
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return -1
    return raw


def evaluate_budget_matched_gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    budget_tokens_baseline: int | None = None,
    budget_tokens_candidate: int | None = None,
    expected_k: int = DEFAULT_BASELINE_K,
    min_holdout_tasks: int = DEFAULT_MIN_HOLDOUT_TASKS,
    min_lift: float = DEFAULT_MIN_LIFT,
    min_token_reduction: float = DEFAULT_MIN_TOKEN_REDUCTION,
    max_abstention_rise: float = DEFAULT_MAX_ABSTENTION_RISE,
    regression_passed: bool = True,
    require_holdout_split: bool = True,
) -> dict[str, Any]:
    """Gate candidate edits against a matched-budget K=5 Depth-0 holdout baseline (arXiv:2607.12227)."""
    reasons: list[str] = []

    def _reject(outcome: str, reason: str, **extra: Any) -> dict[str, Any]:
        reasons.append(reason)
        return {
            "promote": False,
            "verdict": "REJECT",
            "outcome": outcome,
            "reasons": reasons,
            "expected_k": expected_k,
            "min_holdout_tasks": min_holdout_tasks,
            **extra,
        }

    base_k = baseline.get("k")
    cand_k = candidate.get("k")
    if base_k != expected_k or cand_k != expected_k:
        return _reject(
            "invalid_budget",
            f"k mismatch: baseline k={base_k!r}, candidate k={cand_k!r}, expected k={expected_k}",
        )

    base_pr = _finite_float(baseline.get("pass_rate"))
    cand_pr = _finite_float(candidate.get("pass_rate"))
    base_ppk = _finite_float(baseline.get("pass_pow_k"))
    cand_ppk = _finite_float(candidate.get("pass_pow_k"))
    if base_pr is None or cand_pr is None or base_ppk is None or cand_ppk is None:
        return _reject("invalid_budget", "Non-finite or missing pass_rate/pass_pow_k metric.")

    if require_holdout_split:
        if baseline.get("split") != "holdout" or candidate.get("split") != "holdout":
            return _reject(
                "invalid_split",
                f"Both summaries must target split='holdout' (got {baseline.get('split')!r}, "
                f"{candidate.get('split')!r}).",
            )

    base_n = baseline.get("unique_samples")
    cand_n = candidate.get("unique_samples")
    if not isinstance(base_n, int) or isinstance(base_n, bool) or base_n < min_holdout_tasks:
        return _reject(
            "invalid_split",
            f"Baseline holdout size {base_n!r} < required min_holdout_tasks={min_holdout_tasks}.",
        )
    if cand_n != base_n:
        return _reject(
            "invalid_split",
            f"Sample count mismatch: baseline={base_n!r}, candidate={cand_n!r}.",
        )

    base_samples = baseline.get("samples")
    cand_samples = candidate.get("samples")
    if isinstance(base_samples, list) and isinstance(cand_samples, list) and (base_samples or cand_samples):
        base_ids = {s.get("id") for s in base_samples if isinstance(s, dict)}
        cand_ids = {s.get("id") for s in cand_samples if isinstance(s, dict)}
        if base_ids != cand_ids:
            return _reject("invalid_split", "Baseline and candidate holdout sample ID sets do not match.")

    base_tok = _resolve_token_budget(baseline, budget_tokens_baseline)
    cand_tok = _resolve_token_budget(candidate, budget_tokens_candidate)
    if base_tok == -1 or cand_tok == -1:
        return _reject("invalid_budget", "Invalid negative or non-integer token budget.")

    token_reduction_ratio = 0.0
    if base_tok is not None and cand_tok is not None:
        if cand_tok > base_tok:
            return _reject(
                "invalid_budget",
                f"Candidate token budget {cand_tok} exceeds baseline budget {base_tok}.",
                budget_tokens_baseline=base_tok,
                budget_tokens_candidate=cand_tok,
            )
        if base_tok > 0:
            token_reduction_ratio = round((base_tok - cand_tok) / base_tok, 6)

    delta_pass_rate = round(cand_pr - base_pr, 6)
    delta_pass_pow_k = round(cand_ppk - base_ppk, 6)
    metrics = {
        "delta_pass_rate": delta_pass_rate,
        "delta_pass_pow_k": delta_pass_pow_k,
        "token_reduction_ratio": token_reduction_ratio,
        "budget_tokens_baseline": base_tok,
        "budget_tokens_candidate": cand_tok,
    }

    if not regression_passed:
        return _reject("regression_suite_failed", "Deterministic regression suite did not pass.", **metrics)

    base_abs_raw = baseline.get("abstention_rate")
    cand_abs_raw = candidate.get("abstention_rate")
    if base_abs_raw is not None or cand_abs_raw is not None:
        base_abs = _finite_float(base_abs_raw)
        cand_abs = _finite_float(cand_abs_raw)
        if base_abs is None or cand_abs is None:
            return _reject("abstention_spike", "Non-finite or incomplete abstention_rate.", **metrics)
        if cand_abs - base_abs > max_abstention_rise + 1e-9:
            return _reject(
                "abstention_spike",
                f"Abstention rate rose by {cand_abs - base_abs:+.4f} (> {max_abstention_rise:.4f}).",
                **metrics,
            )

    if delta_pass_pow_k < -1e-9 or delta_pass_rate < -1e-9:
        return _reject(
            "regression",
            f"Candidate regressed on holdout (pass^k {delta_pass_pow_k:+.4f}, pass_rate {delta_pass_rate:+.4f}).",
            **metrics,
        )

    if delta_pass_pow_k >= min_lift - 1e-9:
        return {
            "promote": True,
            "verdict": "PROMOTE",
            "outcome": "pass",
            "reasons": [
                f"Candidate beat K={expected_k} baseline by {delta_pass_pow_k:+.4f} pass^k (>= {min_lift:.4f})."
            ],
            "expected_k": expected_k,
            "min_holdout_tasks": min_holdout_tasks,
            **metrics,
        }

    if token_reduction_ratio >= min_token_reduction - 1e-9:
        return {
            "promote": True,
            "verdict": "PROMOTE",
            "outcome": "pass_efficiency",
            "reasons": [
                f"Candidate cut tokens by {token_reduction_ratio:.2%} "
                f"(>= {min_token_reduction:.2%}) with no regression."
            ],
            "expected_k": expected_k,
            "min_holdout_tasks": min_holdout_tasks,
            **metrics,
        }

    if abs(delta_pass_pow_k) <= 1e-9 and abs(delta_pass_rate) <= 1e-9:
        return _reject("tie", "Candidate tied the baseline without meeting token-reduction gate.", **metrics)

    return _reject(
        "insufficient_lift",
        f"Candidate lift {delta_pass_pow_k:+.4f} pass^k is below required +{min_lift:.4f}.",
        **metrics,
    )
