"""Minimal OpenAI-compatible chat client shared by the HTTP target and the LLM judge (`llm` extra)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EndpointParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://api.openai.com/v1"
    model: str
    api_key_env: str = Field("OPENAI_API_KEY", description="Name of the env var holding the key.")
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_s: float = 60.0
    input_price_per_mtok: float = 0.0
    output_price_per_mtok: float = 0.0


@dataclass
class ChatReply:
    text: str
    cost_usd: float


class ChatClient:
    def __init__(self, params: EndpointParams, transport: Any = None):
        try:
            import httpx
        except ImportError as e:
            raise ImportError("LLM stages need the `llm` extra: uv sync --extra llm") from e
        key = os.environ.get(params.api_key_env, "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.params = params
        self.http = httpx.Client(
            base_url=params.base_url.rstrip("/"),
            headers=headers,
            timeout=params.timeout_s,
            transport=transport,
        )

    def chat(self, messages: list[dict[str, str]], json_mode: bool = False) -> ChatReply:
        body: dict[str, Any] = {
            "model": self.params.model,
            "messages": messages,
            "temperature": self.params.temperature,
            "max_tokens": self.params.max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = self.http.post("/chat/completions", json=body)
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        cost = (
            usage.get("prompt_tokens", 0) * self.params.input_price_per_mtok
            + usage.get("completion_tokens", 0) * self.params.output_price_per_mtok
        ) / 1e6
        return ChatReply(text=data["choices"][0]["message"]["content"] or "", cost_usd=cost)
