"""Lightweight inspect_ai ModelAPI provider for local OpenAI-compatible endpoints ($0)."""
from __future__ import annotations

import os
from typing import Any

import httpx
from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    ModelUsage,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

DEFAULT_LOCAL_BASE_URL = os.environ.get(
    "AGY_EVAL_LOCAL_URL", "http://127.0.0.1:11437/v1"
).rstrip("/")
DEFAULT_LOCAL_MODEL = os.environ.get(
    "AGY_EVAL_LOCAL_MODEL", "qwen3.5-4b-drafter"
)


def is_local_endpoint_online(
    base_url: str = DEFAULT_LOCAL_BASE_URL,
    timeout: float = 1.5,
) -> bool:
    """Fast health check against local OpenAI-compatible /models endpoint."""
    url = f"{base_url.rstrip('/')}/models"
    try:
        resp = httpx.get(url, timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def _messages_to_openai(messages: list[ChatMessage]) -> list[dict[str, str]]:
    converted: list[dict[str, str]] = []
    for msg in messages:
        role = getattr(msg, "role", "user")
        text = getattr(msg, "text", None)
        if text is None:
            content = getattr(msg, "content", "")
            text = content if isinstance(content, str) else str(content)
        converted.append({"role": role, "content": text})
    return converted


@modelapi(name="local-openai")
class LocalOpenAIAPI(ModelAPI):
    """Zero-cost local OpenAI-compatible ModelAPI (e.g., llama.cpp on 127.0.0.1:11437)."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_vars: list[str] | None = None,
        config: GenerateConfig | None = None,
        **model_args: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            base_url=base_url or DEFAULT_LOCAL_BASE_URL,
            api_key=api_key or "local-no-key",
            api_key_vars=list(api_key_vars) if api_key_vars is not None else [],
            config=config if config is not None else GenerateConfig(),
        )
        self._timeout = float(model_args.get("timeout", 60.0))
        self._enable_thinking = bool(model_args.get("enable_thinking", False))

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        base = (self.base_url or DEFAULT_LOCAL_BASE_URL).rstrip("/")
        url = f"{base}/chat/completions"

        temperature = config.temperature if config.temperature is not None else 0.0
        max_tokens = config.max_tokens if config.max_tokens is not None else 512

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": _messages_to_openai(input),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": self._enable_thinking},
        }
        if config.seed is not None:
            payload["seed"] = config.seed
        if config.top_p is not None:
            payload["top_p"] = config.top_p

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            return ModelOutput.from_content(
                model=self.model_name,
                content="",
                stop_reason="unknown",
                error="Local endpoint returned empty choices list",
            )

        choice = choices[0]
        message = choice.get("message") or {}
        content = str(message.get("content") or "").strip()
        finish = choice.get("finish_reason") or "stop"
        stop_map = {
            "stop": "stop",
            "length": "max_tokens",
            "tool_calls": "tool_calls",
            "content_filter": "content_filter",
        }
        output = ModelOutput.from_content(
            model=self.model_name,
            content=content,
            stop_reason=stop_map.get(finish, "unknown"),
        )
        usage = data.get("usage")
        if isinstance(usage, dict):
            output.usage = ModelUsage(
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                total_tokens=int(usage.get("total_tokens") or 0),
            )
        return output
