"""Harness ablation registry for stripping rules/hooks to test token ROI."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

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
