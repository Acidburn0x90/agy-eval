"""Stretch agentic & decision capability suite with modular harness rules + blind judge."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import generate, system_message

from agy_eval.ablation import AblationProfile
from agy_eval.scorers.blind_judge import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_URL,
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

DEFAULT_HOLDOUT_DIR: Path = Path.home() / ".local" / "state" / "agy-eval" / "holdout"
VALID_SPLITS: tuple[str, ...] = ("dev", "holdout")


def _build_dev_capability_samples() -> list[Sample]:
    """Construct visible dev agentic/decision evaluation samples."""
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


def _validate_holdout_record(raw: Any, source: Path, dev_ids: set[str], seen_ids: set[str]) -> Sample:
    if not isinstance(raw, dict):
        raise ValueError(f"Holdout task in {source.name} must be a JSON object.")
    task_id = raw.get("id")
    prompt = raw.get("input")
    target = raw.get("target")
    metadata = raw.get("metadata")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"Holdout task in {source.name} missing non-empty string 'id'.")
    if task_id in seen_ids:
        raise ValueError(f"Duplicate holdout task id {task_id!r} in {source.name}.")
    if task_id in dev_ids:
        raise ValueError(f"Holdout task id {task_id!r} overlaps with dev split.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Holdout task {task_id!r} missing non-empty string 'input'.")
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"Holdout task {task_id!r} missing non-empty string 'target'.")
    if not isinstance(metadata, dict):
        raise ValueError(f"Holdout task {task_id!r} missing dict 'metadata'.")
    req_keys = metadata.get("required_keys")
    rubric = metadata.get("rubric")
    if not isinstance(req_keys, list) or not req_keys or not all(isinstance(k, str) and k.strip() for k in req_keys):
        raise ValueError(f"Holdout task {task_id!r} requires non-empty string list metadata['required_keys'].")
    if not isinstance(rubric, str) or not rubric.strip():
        raise ValueError(f"Holdout task {task_id!r} requires non-empty string metadata['rubric'].")
    seen_ids.add(task_id)
    meta = dict(metadata)
    meta["split"] = "holdout"
    return Sample(id=task_id, input=prompt, target=target, metadata=meta)


def load_holdout_samples(holdout_dir: str | Path | None = None) -> list[Sample]:
    """Load and validate sealed holdout samples from outside the public repository."""
    target_dir = Path(holdout_dir).expanduser() if holdout_dir is not None else DEFAULT_HOLDOUT_DIR
    if target_dir.is_symlink():
        raise ValueError(f"Holdout directory must not be a symlink: {target_dir}")
    if not target_dir.exists():
        raise FileNotFoundError(f"Holdout directory does not exist: {target_dir}")
    if not target_dir.is_dir():
        raise ValueError(f"Holdout path is not a directory: {target_dir}")

    json_files = sorted(p for p in target_dir.iterdir() if p.suffix == ".json")
    if not json_files:
        raise ValueError(f"No holdout JSON task files found in {target_dir}")

    dev_ids = {str(s.id) for s in _build_dev_capability_samples()}
    seen_ids: set[str] = set()
    samples: list[Sample] = []
    for path in json_files:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Holdout task file must be a regular non-symlink file: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else [payload]
        for rec in records:
            samples.append(_validate_holdout_record(rec, path, dev_ids, seen_ids))

    if not samples:
        raise ValueError(f"No holdout tasks loaded from {target_dir}")
    return samples


def compute_split_digest(samples: list[Sample]) -> str:
    """Compute a deterministic SHA-256 manifest digest without exposing task content."""
    canonical = [
        {"id": str(s.id), "input": s.input, "target": s.target, "metadata": s.metadata or {}}
        for s in sorted(samples, key=lambda item: str(item.id))
    ]
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_capability_samples(
    split: str = "dev",
    holdout_dir: str | Path | None = None,
) -> list[Sample]:
    """Construct dev or sealed holdout capability samples (dev strictly excludes holdout)."""
    if split == "dev":
        return _build_dev_capability_samples()
    if split == "holdout":
        return load_holdout_samples(holdout_dir=holdout_dir)
    raise ValueError(f"Unknown split {split!r}; expected one of {VALID_SPLITS}")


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
    split: str = "dev",
    holdout_dir: str | Path | None = None,
) -> Task:
    """Stretch agentic/decision capability suite scored by $0 calibrated blind judge."""
    resolved_threshold = resolve_pass_threshold(pass_threshold)
    resolved_tau = resolve_jev_tau(tau)
    sys_prompt, tokens_saved = get_capability_system_prompt(ablate=ablate)
    samples = build_capability_samples(split=split, holdout_dir=holdout_dir)
    task_name = "agy_capability" if split == "dev" else f"agy_capability_{split}"
    task_meta: dict[str, Any] = {
        "suite": "capability",
        "split": split,
        "ablate": ablate,
        "prompt_tokens_saved_est": tokens_saved,
        "judge_url": judge_url,
        "judge_model": judge_model,
        "judge_mode": judge_mode,
        "pass_threshold": resolved_threshold,
        "tau": resolved_tau,
    }
    if split == "holdout":
        task_meta["holdout_sha256"] = compute_split_digest(samples)
    return Task(
        name=task_name,
        dataset=MemoryDataset(samples=samples, name=task_name),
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
        metadata=task_meta,
    )
