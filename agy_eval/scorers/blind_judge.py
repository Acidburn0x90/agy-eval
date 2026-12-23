"""Calibrated $0 local blind-judge scorer targeting http://127.0.0.1:11437/v1.

Strictly blind:
- Strips authorship, model/provider identifiers, and peer-vote / prior-judge leaks.
- Never includes state.model, author metadata, or peer votes in judge prompts.
- Computes calibrated P(PASS) from single-token top_logprobs when supported.
- Gracefully handles offline/mock mode in unit tests and CI.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState

DEFAULT_JUDGE_URL = os.environ.get(
    "AGY_EVAL_JUDGE_URL", "http://127.0.0.1:11437/v1"
).rstrip("/")
DEFAULT_JUDGE_MODEL = os.environ.get(
    "AGY_EVAL_JUDGE_MODEL", "qwen3.5-4b-drafter"
)
# Calibrated against 12-item golden set (100% accuracy vs 83.3% @ 0.50; 0% selective error @ tau=0.70)
DEFAULT_PASS_THRESHOLD: float = 0.77
DEFAULT_JEV_TAU: float = 0.70


def resolve_pass_threshold(explicit: float | None = None) -> float:
    """Resolve calibrated blind-judge pass threshold (explicit > env > 0.77)."""
    if explicit is not None:
        val = float(explicit)
    else:
        raw = os.environ.get("AGY_EVAL_PASS_THRESHOLD")
        val = float(raw) if raw not in (None, "") else DEFAULT_PASS_THRESHOLD
    if not 0.0 <= val <= 1.0:
        raise ValueError(f"pass_threshold must be in [0.0, 1.0], got {val}")
    return val


def resolve_jev_tau(explicit: float | None = None) -> float:
    """Resolve JEV selective-abstention threshold tau (explicit > env > 0.70)."""
    if explicit is not None:
        val = float(explicit)
    else:
        raw = os.environ.get("AGY_EVAL_JEV_TAU") or os.environ.get("AGY_EVAL_TAU")
        val = float(raw) if raw not in (None, "") else DEFAULT_JEV_TAU
    if not 0.5 <= val <= 1.0:
        raise ValueError(f"tau must be in [0.5, 1.0], got {val}")
    return val


_JEV_EPS: float = 1e-12


def is_jev_abstained(p_pass: float, tau: float) -> bool:
    """Return True when P(PASS) falls strictly in the JEV abstention band (1-tau, tau).

    Non-finite or out-of-range inputs fail closed (True). Uses a tiny IEEE-754
    epsilon so exact boundary values P(PASS)==tau and P(PASS)==1-tau do not abstain.
    """
    try:
        p_val = float(p_pass)
        t_val = float(tau)
    except (TypeError, ValueError):
        return True
    if not (math.isfinite(p_val) and math.isfinite(t_val)):
        return True
    if not (0.0 <= p_val <= 1.0):
        return True
    if t_val <= 0.5:
        return False
    return ((1.0 - t_val) + _JEV_EPS) < p_val < (t_val - _JEV_EPS)

# Patterns that could leak authorship, model family, or peer votes to the judge.
_METADATA_LINE_RE = re.compile(
    r"(?im)^\s*(?:author|model|provider|generated\s+by|peer\s+votes?|judge\s+scores?|"
    r"consensus\s+vote|reviewer\s+votes?)\s*[:=].*$"
)
_MODEL_IDENTITY_RE = re.compile(
    r"(?i)\b(?:"
    r"gemini(?:[-\s]\w+)*|"
    r"claude(?:[-\s]\w+)*|"
    r"gpt-[\w.-]+|"
    r"openai|anthropic|google\s+deepmind|"
    r"qwen[\w.-]*|llama[\w.-]*|deepseek[\w.-]*|mistral[\w.-]*|"
    r"mockllm(?:/\w+)?|local-openai(?:/[\w.-]+)?"
    r")\b"
)
_PEER_VOTE_INLINE_RE = re.compile(
    r"(?i)(?:peer\s+votes?\s*[:=]\s*[^.;\n]+|other\s+judges?\s+voted\s+[^.;\n]+)"
)

_PASS_TOKENS = {"pass", "yes", "true", "correct", "1"}
_FAIL_TOKENS = {"fail", "no", "false", "incorrect", "0"}


def sanitize_for_blind_judge(text: str) -> str:
    """Strip authorship headers, model names, and peer-vote leaks before judging."""
    if not text:
        return ""
    cleaned = _METADATA_LINE_RE.sub("", text)
    cleaned = _PEER_VOTE_INLINE_RE.sub("[REDACTED_PEER_INFO]", cleaned)
    cleaned = _MODEL_IDENTITY_RE.sub("[REDACTED_MODEL]", cleaned)
    # Collapse excessive blank lines left by stripped headers
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse raw JSON object, tolerating optional markdown code fences."""
    text = (raw_text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    # Attempt to locate the first balanced JSON object inside prose
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _safe_exp_logprob(raw_lp: Any) -> float | None:
    """Convert a log-probability to a finite probability in [0.0, 1.0], or None if invalid."""
    if raw_lp is None or isinstance(raw_lp, bool):
        return None
    try:
        lp = float(raw_lp)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(lp) or lp > 1e-6:
        return None
    if lp > 0.0:
        lp = 0.0
    try:
        prob = math.exp(lp)
    except OverflowError:
        return None
    return prob if math.isfinite(prob) else None


def parse_calibrated_logprobs(choice: dict[str, Any]) -> tuple[float | None, str]:
    """Extract calibrated P(PASS) from OpenAI-compatible top_logprobs.

    Fails closed (returns None) if a logprobs block is present but malformed,
    non-finite (NaN/Inf), or overflows math.exp, instead of silently falling
    back to optimistic text parsing.
    """
    if not isinstance(choice, dict):
        return None, ""
    message = choice.get("message")
    if not isinstance(message, dict):
        message = {}
    content = str(message.get("content") or "").strip()

    lp_block = choice.get("logprobs")
    if lp_block is not None:
        if not isinstance(lp_block, dict):
            return None, content
        lp_items = lp_block.get("content")
        if lp_items is not None:
            if not isinstance(lp_items, list) or not lp_items or not isinstance(lp_items[0], dict):
                return None, content
            top_lps = lp_items[0].get("top_logprobs")
            if not isinstance(top_lps, list) or not top_lps:
                return None, content
            p_pass_mass = 0.0
            p_fail_mass = 0.0
            for entry in top_lps:
                if not isinstance(entry, dict):
                    return None, content
                tok = str(entry.get("token") or "").strip().lower()
                lp = entry.get("logprob")
                if lp is None:
                    return None, content
                prob = _safe_exp_logprob(lp)
                if prob is None:
                    return None, content
                if tok in _PASS_TOKENS:
                    p_pass_mass += prob
                elif tok in _FAIL_TOKENS:
                    p_fail_mass += prob
            total_mass = p_pass_mass + p_fail_mass
            if math.isfinite(total_mass) and total_mass > 0.0:
                p_pass = p_pass_mass / total_mass
                if math.isfinite(p_pass) and 0.0 <= p_pass <= 1.0:
                    return p_pass, content
            return None, content

    # Text fallback only when server omitted logprobs completely
    first_word = re.split(r"[\s.,:;!?]+", content.lower())[0] if content else ""
    if first_word in _PASS_TOKENS:
        return 1.0, content
    if first_word in _FAIL_TOKENS:
        return 0.0, content
    return None, content


def evaluate_deterministic_rubric(
    candidate_text: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Offline/mock deterministic rubric check for capability tasks."""
    parsed = _extract_json_object(candidate_text)
    required_keys = list(metadata.get("required_keys") or [])
    expected_choice_field = metadata.get("expected_choice_field")
    expected_choice = metadata.get("expected_choice")
    min_nonempty_fields = int(metadata.get("min_nonempty_fields", len(required_keys)))

    if parsed is None:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "Candidate output is not a valid JSON object.",
            "parsed_json": False,
        }

    missing = [k for k in required_keys if k not in parsed]
    if missing:
        return {
            "passed": False,
            "score": 0.25,
            "reason": f"Missing required JSON keys: {missing}",
            "parsed_json": True,
        }

    nonempty = sum(
        1
        for k in required_keys
        if parsed.get(k) not in (None, "", [], {})
    )
    if nonempty < min_nonempty_fields:
        return {
            "passed": False,
            "score": 0.4,
            "reason": f"Only {nonempty}/{min_nonempty_fields} required fields are non-empty.",
            "parsed_json": True,
        }

    if expected_choice_field and expected_choice is not None:
        actual = str(parsed.get(expected_choice_field, "")).strip().lower()
        want = str(expected_choice).strip().lower()
        if actual != want:
            return {
                "passed": False,
                "score": 0.3,
                "reason": (
                    f"Choice mismatch on '{expected_choice_field}': "
                    f"expected {expected_choice!r}, got {parsed.get(expected_choice_field)!r}"
                ),
                "parsed_json": True,
            }

    return {
        "passed": True,
        "score": 1.0,
        "reason": "Structured decision and required rubric fields satisfied.",
        "parsed_json": True,
    }


@dataclass
class BlindJudgeResult:
    passed: bool
    p_pass: float
    judge_mode: str
    reason: str
    sanitized_payload_preview: str
    blind: bool = True
    abstained: bool = False
    pass_threshold: float = DEFAULT_PASS_THRESHOLD
    tau: float = DEFAULT_JEV_TAU


class BlindJudgeClient:
    """Strictly blind $0 local judge client for http://127.0.0.1:11437/v1."""

    def __init__(
        self,
        base_url: str = DEFAULT_JUDGE_URL,
        model: str = DEFAULT_JUDGE_MODEL,
        mode: str = "auto",
        timeout: float = 15.0,
        pass_threshold: float | None = None,
        tau: float | None = None,
    ) -> None:
        if mode not in {"auto", "live", "mock"}:
            raise ValueError(f"Unsupported judge mode: {mode!r}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.mode = mode
        self.timeout = timeout
        self.pass_threshold = resolve_pass_threshold(pass_threshold)
        self.tau = resolve_jev_tau(tau)

    def build_blind_messages(
        self,
        task_prompt: str,
        candidate_output: str,
        rubric: str,
    ) -> list[dict[str, str]]:
        """Build anonymized messages containing ZERO authorship or peer-vote metadata."""
        blind_task = sanitize_for_blind_judge(task_prompt)
        blind_candidate = sanitize_for_blind_judge(candidate_output)
        blind_rubric = sanitize_for_blind_judge(rubric)

        system_msg = (
            "You are a strict, blind technical evaluator. "
            "Evaluate ONLY whether the anonymized candidate response satisfies the rubric. "
            "Ignore style fluff and focus on factual accuracy, completeness, and contract adherence. "
            "Reply with exactly one token: PASS or FAIL."
        )
        user_msg = (
            f"TASK:\n{blind_task}\n\n"
            f"RUBRIC:\n{blind_rubric}\n\n"
            f"ANONYMIZED CANDIDATE RESPONSE:\n{blind_candidate}\n\n"
            "VERDICT (single word PASS or FAIL):"
        )
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    async def judge(
        self,
        task_prompt: str,
        candidate_output: str,
        rubric: str,
        sample_metadata: dict[str, Any] | None = None,
    ) -> BlindJudgeResult:
        meta = sample_metadata or {}
        messages = self.build_blind_messages(task_prompt, candidate_output, rubric)
        preview = messages[1]["content"][:240]

        if self.mode == "mock":
            det = evaluate_deterministic_rubric(candidate_output, meta)
            return BlindJudgeResult(
                passed=bool(det["passed"]),
                p_pass=float(det["score"]),
                judge_mode="mock",
                reason=str(det["reason"]),
                sanitized_payload_preview=preview,
                blind=True,
                abstained=False,
                pass_threshold=self.pass_threshold,
                tau=self.tau,
            )

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 4,
            "logprobs": True,
            "top_logprobs": 10,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = f"{self.base_url}/chat/completions"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            if not isinstance(data, dict):
                raise RuntimeError(
                    f"Blind judge returned non-object JSON payload: {type(data).__name__}"
                )
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise RuntimeError("Blind judge returned empty or malformed choices.")
            p_pass, raw_verdict = parse_calibrated_logprobs(choices[0])
            if p_pass is None or not math.isfinite(p_pass) or not (0.0 <= p_pass <= 1.0):
                raise RuntimeError(
                    f"Unable to parse valid PASS/FAIL probability from judge output: {raw_verdict!r}"
                )
            has_lp = bool(
                isinstance(choices[0].get("logprobs"), dict)
                and (choices[0]["logprobs"].get("content") or [])
            )
            jmode = "live_logprobs" if has_lp else "live_text"
            abstained = is_jev_abstained(p_pass, self.tau)
            passed = (not abstained) and (p_pass >= self.pass_threshold)
            jev_note = f" JEV_ABSTAIN(tau={self.tau:.2f})" if abstained else ""
            return BlindJudgeResult(
                passed=passed,
                p_pass=round(p_pass, 4),
                judge_mode=jmode,
                reason=(
                    f"Blind judge {jmode}: P(PASS)={p_pass:.4f} "
                    f"(thr={self.pass_threshold:.2f}, tau={self.tau:.2f}, raw={raw_verdict!r})"
                    f"{jev_note}"
                ),
                sanitized_payload_preview=preview,
                blind=True,
                abstained=abstained,
                pass_threshold=self.pass_threshold,
                tau=self.tau,
            )
        except httpx.ConnectError as exc:
            if self.mode == "live":
                raise RuntimeError(
                    f"Live blind judge at {url} failed: {exc}"
                ) from exc
            det = evaluate_deterministic_rubric(candidate_output, meta)
            return BlindJudgeResult(
                passed=bool(det["passed"]),
                p_pass=float(det["score"]),
                judge_mode="offline_mock_fallback",
                reason=f"Offline fallback ({type(exc).__name__}): {det['reason']}",
                sanitized_payload_preview=preview,
                blind=True,
                abstained=False,
                pass_threshold=self.pass_threshold,
                tau=self.tau,
            )
        except Exception as exc:
            if self.mode == "live":
                raise RuntimeError(
                    f"Live blind judge at {url} failed: {exc}"
                ) from exc
            return BlindJudgeResult(
                passed=False,
                p_pass=0.0,
                judge_mode="live_error_fail_closed",
                reason=f"Fail-closed judge error ({type(exc).__name__}): {exc}",
                sanitized_payload_preview=preview,
                blind=True,
                abstained=True,
                pass_threshold=self.pass_threshold,
                tau=self.tau,
            )


@scorer(metrics=[accuracy(), stderr()])
def blind_judge_scorer(
    judge_url: str = DEFAULT_JUDGE_URL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_mode: str = "auto",
    pass_threshold: float | None = None,
    tau: float | None = None,
) -> Scorer:
    """inspect_ai scorer combining deterministic structural check + $0 blind local judge."""
    client = BlindJudgeClient(
        base_url=judge_url,
        model=judge_model,
        mode=judge_mode,
        pass_threshold=pass_threshold,
        tau=tau,
    )

    async def score(state: TaskState, target: Target) -> Score:
        meta = dict(state.metadata or {})
        candidate_output = state.output.completion if state.output else ""
        task_prompt = state.input_text or ""
        rubric = str(
            meta.get("rubric")
            or f"Candidate must accurately satisfy target: {target.text}"
        )

        # Deterministic contract check (JSON validity + required keys + expected choice if specified)
        structural = evaluate_deterministic_rubric(candidate_output, meta)
        judge_res = await client.judge(
            task_prompt=task_prompt,
            candidate_output=candidate_output,
            rubric=rubric,
            sample_metadata=meta,
        )

        # Require both structural validity (when required_keys specified) and blind judge pass
        require_structure = bool(meta.get("required_keys"))
        passed = judge_res.passed and (structural["passed"] if require_structure else True)
        jev_decision = (
            "escalate" if judge_res.abstained else ("pass" if passed else "fail")
        )

        combined_reason = (
            f"{judge_res.reason} | structure={'OK' if structural['passed'] else structural['reason']}"
            if require_structure
            else judge_res.reason
        )

        return Score(
            value=CORRECT if passed else INCORRECT,
            answer=candidate_output[:400],
            explanation=combined_reason,
            metadata={
                "grader": "blind_judge",
                "blind": judge_res.blind,
                "judge_mode": judge_res.judge_mode,
                "p_pass": judge_res.p_pass,
                "pass_threshold": judge_res.pass_threshold,
                "tau": judge_res.tau,
                "abstained": judge_res.abstained,
                "jev_decision": jev_decision,
                "structural_pass": structural["passed"],
                "structural_reason": structural["reason"],
            },
        )

    return score
