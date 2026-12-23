"""Unit tests for pass@k, pass^k, EvalLog summarization, and ablation deltas."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agy_eval.metrics import (
    binomial_pass_pow_k,
    compute_ablation_delta,
    is_score_pass,
    pass_at_k,
    pass_pow_k,
    summarize_eval_log,
)


def test_pass_at_k_exact_values() -> None:
    assert pass_at_k(n=3, c=0, k=3) == pytest.approx(0.0)
    assert pass_at_k(n=3, c=1, k=3) == pytest.approx(1.0)
    assert pass_at_k(n=3, c=3, k=3) == pytest.approx(1.0)
    # n=5, c=2, k=2 -> 1 - comb(3,2)/comb(5,2) = 1 - 3/10 = 0.7
    assert pass_at_k(n=5, c=2, k=2) == pytest.approx(0.7)
    # At k=1, pass@1 equals c/n
    assert pass_at_k(n=4, c=3, k=1) == pytest.approx(0.75)


def test_pass_pow_k_exact_values_and_monotonicity() -> None:
    assert pass_pow_k(n=3, c=0, k=3) == pytest.approx(0.0)
    assert pass_pow_k(n=3, c=2, k=3) == pytest.approx(0.0)
    assert pass_pow_k(n=3, c=3, k=3) == pytest.approx(1.0)
    # n=5, c=3, k=2 -> comb(3,2)/comb(5,2) = 3/10 = 0.3
    assert pass_pow_k(n=5, c=3, k=2) == pytest.approx(0.3)
    # At k=1, pass^1 == pass@1 == c/n
    assert pass_pow_k(n=5, c=3, k=1) == pytest.approx(0.6)
    # Monotonicity: pass^k <= pass@1 <= pass@k
    for c in range(0, 6):
        p_pow = pass_pow_k(5, c, 3)
        p_1 = pass_at_k(5, c, 1)
        p_at = pass_at_k(5, c, 3)
        assert 0.0 <= p_pow <= p_1 <= p_at <= 1.0


def test_binomial_pass_pow_k() -> None:
    assert binomial_pass_pow_k(n=4, c=2, k=3) == pytest.approx(0.125)
    assert binomial_pass_pow_k(n=3, c=3, k=3) == pytest.approx(1.0)


def test_metric_input_validation() -> None:
    with pytest.raises(ValueError):
        pass_at_k(n=0, c=0, k=1)
    with pytest.raises(ValueError):
        pass_at_k(n=2, c=1, k=3)
    with pytest.raises(ValueError):
        pass_pow_k(n=3, c=4, k=2)


def test_is_score_pass_variants() -> None:
    assert is_score_pass("C") is True
    assert is_score_pass("CORRECT") is True
    assert is_score_pass("I") is False
    assert is_score_pass("INCORRECT") is False
    assert is_score_pass(1.0) is True
    assert is_score_pass(0.49) is False
    assert is_score_pass(True) is True
    assert is_score_pass(False) is False


def test_summarize_eval_log_multi_epoch() -> None:
    def _sample(sid: str, epoch: int, val: str) -> SimpleNamespace:
        return SimpleNamespace(
            id=sid,
            epoch=epoch,
            scores={"primary": SimpleNamespace(value=val, explanation="ok", metadata={})},
        )

    fake_log = SimpleNamespace(
        status="success",
        location="logs/fake.eval",
        eval=SimpleNamespace(task="demo_task", model="mockllm/model"),
        samples=[
            # s1: 3/3 pass -> pass@3=1.0, pass^3=1.0
            _sample("s1", 1, "C"),
            _sample("s1", 2, "C"),
            _sample("s1", 3, "C"),
            # s2: 1/3 pass -> pass@3=1.0, pass^3=0.0
            _sample("s2", 1, "C"),
            _sample("s2", 2, "I"),
            _sample("s2", 3, "I"),
            # s3: 0/3 pass -> pass@3=0.0, pass^3=0.0
            _sample("s3", 1, "I"),
            _sample("s3", 2, "I"),
            _sample("s3", 3, "I"),
        ],
    )

    summary = summarize_eval_log(fake_log, k=3)
    assert summary["unique_samples"] == 3
    assert summary["total_trials"] == 9
    assert summary["total_passed"] == 4
    # Mean pass_rate: (1 + 1/3 + 0) / 3 = 0.4444
    assert summary["pass_rate"] == pytest.approx(0.4444, abs=1e-4)
    # Mean pass@3: (1 + 1 + 0) / 3 = 0.6667
    assert summary["pass_at_k"] == pytest.approx(0.6667, abs=1e-4)
    # Mean pass^3: (1 + 0 + 0) / 3 = 0.3333
    assert summary["pass_pow_k"] == pytest.approx(0.3333, abs=1e-4)


def test_compute_ablation_delta_verdicts() -> None:
    base = {
        "task": "agy_regression",
        "k": 2,
        "pass_rate": 1.0,
        "pass_at_k": 1.0,
        "pass_pow_k": 1.0,
        "samples": [
            {"id": "a", "pass_rate": 1.0, "pass_at_k": 1.0, "pass_pow_k": 1.0},
            {"id": "b", "pass_rate": 1.0, "pass_at_k": 1.0, "pass_pow_k": 1.0},
        ],
    }
    degraded = {
        "task": "agy_regression",
        "k": 2,
        "pass_rate": 0.5,
        "pass_at_k": 0.5,
        "pass_pow_k": 0.5,
        "samples": [
            {"id": "a", "pass_rate": 1.0, "pass_at_k": 1.0, "pass_pow_k": 1.0},
            {"id": "b", "pass_rate": 0.0, "pass_at_k": 0.0, "pass_pow_k": 0.0},
        ],
    }
    keep_delta = compute_ablation_delta(base, degraded, "token-budget-guard")
    assert keep_delta["verdict"] == "KEEP"
    assert keep_delta["delta_pass_rate"] == pytest.approx(-0.5)
    assert len(keep_delta["changed_samples"]) == 1

    prune_delta = compute_ablation_delta(
        base, base, "unused-prompt-rule", prompt_tokens_saved_est=45
    )
    assert prune_delta["verdict"] == "CANDIDATE_PRUNE"
    assert prune_delta["prompt_tokens_saved_est"] == 45
