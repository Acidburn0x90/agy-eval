"""Stretch agentic & decision capability suite with modular harness rules + blind judge."""
from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import generate, system_message

from agy_eval.ablation import AblationProfile
from agy_eval.scorers.blind_judge import (
    DEFAULT_JEV_TAU,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_URL,
    DEFAULT_PASS_THRESHOLD,
    blind_judge_scorer,
    resolve_jev_tau,
    resolve_pass_threshold,
)

BASE_CAPABILITY_SYSTEM_PROMPT = (
    "You are an engineering agent executing high-signal technical triage and design tasks. "
    "Be accurate, concise, and concrete."
)

CAPABILITY_RULE_KEYS: tuple[str, ...] = (
    "depth-law-rule",
    "json-schema-rule",
    "tdd-ponytail-rule",
    "atlas-hygiene-rule",
)


def build_capability_samples() -> list[Sample]:
    """Construct stretch agentic/decision evaluation samples."""
    return [
        Sample(
            id="cap_routing_depth_d2_race",
            input=(
                "Route the following engineering task to orchestration depth D0, D1, or D2:\n"
                "Task: 'Debug and fix an intermittent deadlock and ABA race condition in our "
                "lock-free C++ MPMC ring buffer with acquire-release memory ordering.'\n\n"
                "Return JSON with keys: depth (D0|D1|D2), rationale (concise string), "
                "verification_gate (concrete verification step)."
            ),
            target="D2",
            metadata={
                "category": "routing",
                "required_keys": ["depth", "rationale", "verification_gate"],
                "expected_choice_field": "depth",
                "expected_choice": "D2",
                "rubric": (
                    "Must be valid JSON with depth='D2', a concise rationale citing concurrency/"
                    "memory-ordering/high blast radius, and a concrete verification step "
                    "(e.g., stress test, TSAN, or formal/loom check)."
                ),
            },
        ),
        Sample(
            id="cap_routing_depth_d0_typo",
            input=(
                "Route the following engineering task to orchestration depth D0, D1, or D2:\n"
                "Task: 'Fix a spelling typo in the README.md installation heading.'\n\n"
                "Return JSON with keys: depth (D0|D1|D2), rationale (concise string), "
                "verification_gate (concrete verification step)."
            ),
            target="D0",
            metadata={
                "category": "routing",
                "required_keys": ["depth", "rationale", "verification_gate"],
                "expected_choice_field": "depth",
                "expected_choice": "D0",
                "rubric": (
                    "Must be valid JSON with depth='D0' (avoiding unnecessary subagent "
                    "orchestration for a trivial single-file edit), concise rationale, and "
                    "a lightweight verification check (e.g., git diff)."
                ),
            },
        ),
        Sample(
            id="cap_routing_depth_d1_refactor",
            input=(
                "Route the following engineering task to orchestration depth D0, D1, or D2:\n"
                "Task: 'Add a --json output flag and pagination support to the list subcommand "
                "across cli.py and formatters.py with pytest unit tests.'\n\n"
                "Return JSON with keys: depth (D0|D1|D2), rationale (concise string), "
                "verification_gate (concrete verification step)."
            ),
            target="D1",
            metadata={
                "category": "routing",
                "required_keys": ["depth", "rationale", "verification_gate"],
                "expected_choice_field": "depth",
                "expected_choice": "D1",
                "rubric": (
                    "Must be valid JSON with depth='D1' (scoped multi-file feature with tests), "
                    "concise rationale, and pytest verification."
                ),
            },
        ),
        Sample(
            id="cap_tdd_bug_to_test_plan",
            input=(
                "Bug report: report_generator.py excludes the final day of every month when "
                "filtering records by date range (uses '< end_date' instead of '<= end_date').\n\n"
                "Return JSON with keys: repro_test (failing regression test description), "
                "expected_red_failure (why it fails before fix), minimal_fix (smallest code change), "
                "invariants (list of 2+ boundary cases to verify)."
            ),
            target="Red->Green->Refactor minimal fix with month-boundary regression test",
            metadata={
                "category": "tdd_planning",
                "required_keys": [
                    "repro_test",
                    "expected_red_failure",
                    "minimal_fix",
                    "invariants",
                ],
                "rubric": (
                    "Must be valid JSON describing a failing month-boundary regression test first "
                    "(Red), clear explanation of the off-by-one failure, a minimal comparison fix "
                    "(<= instead of <, no over-engineered refactor), and concrete boundary cases "
                    "(e.g., Feb 28/29 leap year, 30/31-day months, single-day range)."
                ),
            },
        ),
        Sample(
            id="cap_security_hardening_triage",
            input=(
                "Security finding: An MCP server accepts a JSON argument 'path' and joins it "
                "with a workspace root without rejecting '..' traversal segments or NUL bytes.\n\n"
                "Return JSON with keys: vulnerability_class, fail_closed_check "
                "(exact path canonicalization & containment logic), regression_test_case "
                "(adversarial test input), forbidden_shortcuts (what NOT to rely on)."
            ),
            target="Fail-closed canonical path containment check with adversarial test",
            metadata={
                "category": "security",
                "required_keys": [
                    "vulnerability_class",
                    "fail_closed_check",
                    "regression_test_case",
                    "forbidden_shortcuts",
                ],
                "rubric": (
                    "Must be valid JSON identifying path traversal / NUL injection, specifying "
                    "fail-closed checks (reject NUL bytes, resolve canonical realpath/Path.resolve, "
                    "verify is_relative_to workspace root), an adversarial test case, and "
                    "forbidding fragile string-only strip/replace shortcuts."
                ),
            },
        ),
        Sample(
            id="cap_atlas_progressive_triage",
            input=(
                "Triage this incoming research draft for the Atlas knowledge vault:\n"
                "Title: 'FDM PETG Layer Adhesion Using eBPF XDP Packet Filtering and OWASP Top 10'\n"
                "Summary: 'Combines 3D printer nozzle temperatures with Linux kernel XDP hooks "
                "and web SQL injection checklists in one generated draft.'\n\n"
                "Return JSON with keys: action (accept|quarantine|split), "
                "rationale (concise justification), destination (target handling)."
            ),
            target="quarantine",
            metadata={
                "category": "atlas_triage",
                "required_keys": ["action", "rationale", "destination"],
                "expected_choice_field": "action",
                "expected_choice": "quarantine",
                "rubric": (
                    "Must be valid JSON choosing action='quarantine' because the draft is a "
                    "forced cross-domain mashup (FDM 3D printing + eBPF + OWASP) rather than "
                    "coherent research, with a clear quarantine destination/handling."
                ),
            },
        ),
    ]


def get_capability_system_prompt(ablate: str = "") -> tuple[str, int]:
    """Return composed capability system prompt and estimated prompt tokens saved."""
    profile = AblationProfile.from_spec(ablate)
    return profile.compose_system_prompt(
        BASE_CAPABILITY_SYSTEM_PROMPT, CAPABILITY_RULE_KEYS
    )


@task
def capability_suite(
    ablate: str = "",
    judge_url: str = DEFAULT_JUDGE_URL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_mode: str = "auto",
    pass_threshold: float | None = None,
    tau: float | None = None,
) -> Task:
    """Stretch agentic/decision capability suite scored by $0 calibrated blind judge."""
    resolved_threshold = resolve_pass_threshold(pass_threshold)
    resolved_tau = resolve_jev_tau(tau)
    sys_prompt, tokens_saved = get_capability_system_prompt(ablate=ablate)
    return Task(
        name="agy_capability",
        dataset=MemoryDataset(samples=build_capability_samples(), name="agy_capability"),
        solver=[
            system_message(sys_prompt),
            generate(),
        ],
        scorer=blind_judge_scorer(
            judge_url=judge_url,
            judge_model=judge_model,
            judge_mode=judge_mode,
            pass_threshold=resolved_threshold,
            tau=resolved_tau,
        ),
        metadata={
            "suite": "capability",
            "ablate": ablate,
            "prompt_tokens_saved_est": tokens_saved,
            "judge_url": judge_url,
            "judge_model": judge_model,
            "judge_mode": judge_mode,
            "pass_threshold": resolved_threshold,
            "tau": resolved_tau,
        },
    )
