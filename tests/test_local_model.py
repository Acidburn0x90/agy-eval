"""Hermetic unit tests for agy_eval.local_model (RT-34 Bearer auth + MockTransport)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig

from agy_eval import local_model
from agy_eval.local_model import (
    LocalOpenAIAPI,
    _messages_to_openai,
    is_local_endpoint_online,
    resolve_local_api_key,
)


def _clear_auth_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AGY_LOCAL_LLM_KEY", raising=False)
    monkeypatch.delenv("AGY_LOCAL_LLM_KEY_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))


def test_resolve_local_api_key_absent_returns_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_auth_env(monkeypatch, tmp_path)
    assert resolve_local_api_key() is None


def test_resolve_local_api_key_precedence_explicit_env_file_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_auth_env(monkeypatch, tmp_path)

    default_file = tmp_path / ".config" / "keys" / "router_api_key"
    default_file.parent.mkdir(parents=True)
    default_file.write_text("home-default-token\n", encoding="utf-8")
    assert resolve_local_api_key() == "home-default-token"

    alt_file = tmp_path / "custom_key.txt"
    alt_file.write_text("  file-env-token \n", encoding="utf-8")
    monkeypatch.setenv("AGY_LOCAL_LLM_KEY_FILE", str(alt_file))
    assert resolve_local_api_key() == "file-env-token"

    monkeypatch.setenv("AGY_LOCAL_LLM_KEY", "  direct-env-token ")
    assert resolve_local_api_key() == "direct-env-token"

    assert resolve_local_api_key("  explicit-arg-token ") == "explicit-arg-token"


def test_resolve_local_api_key_missing_or_empty_key_file_returns_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_auth_env(monkeypatch, tmp_path)

    # Even if default home key exists, explicit AGY_LOCAL_LLM_KEY_FILE should not silently leak it
    default_file = tmp_path / ".config" / "keys" / "router_api_key"
    default_file.parent.mkdir(parents=True)
    default_file.write_text("home-token\n", encoding="utf-8")

    monkeypatch.setenv("AGY_LOCAL_LLM_KEY_FILE", str(tmp_path / "does_not_exist"))
    assert resolve_local_api_key() is None

    empty_file = tmp_path / "empty_key"
    empty_file.write_text("   \n", encoding="utf-8")
    monkeypatch.setenv("AGY_LOCAL_LLM_KEY_FILE", str(empty_file))
    assert resolve_local_api_key() is None

    # OSError when reading path (e.g. directory or unreadable file) returns None
    def _raise_oserror(self: Path, *args: Any, **kwargs: Any) -> str:
        raise OSError("permission denied")

    empty_file.write_text("ignored", encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", _raise_oserror)
    assert resolve_local_api_key() is None


def test_is_local_endpoint_online_attaches_or_omits_bearer_and_handles_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_auth_env(monkeypatch, tmp_path)
    captured: list[dict[str, Any]] = []

    def _fake_get(url: str, *, headers: dict[str, str] | None = None, timeout: float = 1.5) -> Any:
        captured.append({"url": url, "headers": headers, "timeout": timeout})
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(local_model.httpx, "get", _fake_get)
    assert is_local_endpoint_online("http://127.0.0.1:11437/v1/") is True
    assert captured[-1]["url"] == "http://127.0.0.1:11437/v1/models"
    assert not captured[-1]["headers"] or "Authorization" not in captured[-1]["headers"]

    monkeypatch.setenv("AGY_LOCAL_LLM_KEY", "health-secret-token")
    assert is_local_endpoint_online("http://127.0.0.1:11437/v1") is True
    assert captured[-1]["headers"] == {"Authorization": "Bearer health-secret-token"}

    monkeypatch.setattr(
        local_model.httpx,
        "get",
        lambda url, **kwargs: SimpleNamespace(status_code=503),
    )
    assert is_local_endpoint_online("http://127.0.0.1:11437/v1") is False

    def _boom(url: str, **kwargs: Any) -> Any:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(local_model.httpx, "get", _boom)
    assert is_local_endpoint_online("http://127.0.0.1:11437/v1") is False


def test_messages_to_openai_handles_chat_messages_and_fallbacks() -> None:
    msgs: list[Any] = [
        ChatMessageSystem(content="You are concise."),
        ChatMessageUser(content="Ping"),
        SimpleNamespace(role="assistant", text=None, content="Pong"),
        SimpleNamespace(role="user", text=None, content=["part1"]),
    ]
    converted = _messages_to_openai(msgs)
    assert converted == [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Ping"},
        {"role": "assistant", "content": "Pong"},
        {"role": "user", "content": "['part1']"},
    ]


def test_local_openai_api_generate_omits_auth_when_absent_and_parses_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_auth_env(monkeypatch, tmp_path)
    seen_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "  hello world  "},
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 5,
                    "total_tokens": 17,
                },
            },
        )

    transport = httpx.MockTransport(_handler)
    api = LocalOpenAIAPI(
        model_name="qwen3.5-4b-drafter",
        base_url="http://127.0.0.1:11437/v1",
        transport=transport,
        enable_thinking=True,
        timeout=5.0,
    )
    assert api.api_key is None

    out = asyncio.run(
        api.generate(
            input=[ChatMessageUser(content="hi")],
            tools=[],
            tool_choice="none",
            config=GenerateConfig(temperature=0.2, max_tokens=64, seed=42, top_p=0.9),
        )
    )
    assert len(seen_requests) == 1
    req = seen_requests[0]
    assert str(req.url) == "http://127.0.0.1:11437/v1/chat/completions"
    assert "authorization" not in {k.lower() for k in req.headers}
    body = json.loads(req.content.decode("utf-8"))
    assert body["model"] == "qwen3.5-4b-drafter"
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 64
    assert body["seed"] == 42
    assert body["top_p"] == 0.9
    assert body["chat_template_kwargs"] == {"enable_thinking": True}

    assert out.completion == "hello world"
    assert out.stop_reason == "max_tokens"
    assert out.usage is not None
    assert out.usage.input_tokens == 12
    assert out.usage.output_tokens == 5
    assert out.usage.total_tokens == 17


@pytest.mark.parametrize(
    ("source", "expected_token"),
    [
        ("env", "tok-from-env"),
        ("file", "tok-from-file"),
        ("home", "tok-from-home"),
        ("explicit", "tok-from-arg"),
    ],
)
def test_local_openai_api_generate_attaches_bearer_when_present(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: str,
    expected_token: str,
) -> None:
    _clear_auth_env(monkeypatch, tmp_path)
    explicit_arg: str | None = None
    if source == "env":
        monkeypatch.setenv("AGY_LOCAL_LLM_KEY", expected_token)
    elif source == "file":
        key_file = tmp_path / "router.key"
        key_file.write_text(f"{expected_token}\n", encoding="utf-8")
        monkeypatch.setenv("AGY_LOCAL_LLM_KEY_FILE", str(key_file))
    elif source == "home":
        home_key = tmp_path / ".config" / "keys" / "router_api_key"
        home_key.parent.mkdir(parents=True)
        home_key.write_text(f"{expected_token}\n", encoding="utf-8")
    else:
        explicit_arg = expected_token

    seen_auth: list[str | None] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization"))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )

    api = LocalOpenAIAPI(
        model_name="qwen3.5-4b-drafter",
        base_url="http://127.0.0.1:11437/v1",
        api_key=explicit_arg,
        transport=httpx.MockTransport(_handler),
    )
    out = asyncio.run(
        api.generate(
            input=[ChatMessageUser(content="ping")],
            tools=[],
            tool_choice="none",
            config=GenerateConfig(),
        )
    )
    assert seen_auth == [f"Bearer {expected_token}"]
    assert out.completion == "ok"
    assert out.stop_reason == "stop"


def test_local_openai_api_generate_empty_choices_and_http_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_auth_env(monkeypatch, tmp_path)

    empty_api = LocalOpenAIAPI(
        model_name="qwen3.5-4b-drafter",
        base_url="http://127.0.0.1:11437/v1",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"choices": []})),
    )
    out = asyncio.run(
        empty_api.generate(
            input=[ChatMessageUser(content="empty")],
            tools=[],
            tool_choice="none",
            config=GenerateConfig(),
        )
    )
    assert out.completion == ""
    assert out.stop_reason == "unknown"
    assert out.error == "Local endpoint returned empty choices list"

    err_api = LocalOpenAIAPI(
        model_name="qwen3.5-4b-drafter",
        base_url="http://127.0.0.1:11437/v1",
        transport=httpx.MockTransport(lambda req: httpx.Response(500, text="boom")),
    )
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(
            err_api.generate(
                input=[ChatMessageUser(content="fail")],
                tools=[],
                tool_choice="none",
                config=GenerateConfig(),
            )
        )
