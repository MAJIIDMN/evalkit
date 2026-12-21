"""Target that sends each input to an OpenAI-compatible chat endpoint (`llm` extra)."""

from __future__ import annotations

import time
from typing import Any

from evalkit.core.registry import TARGETS
from evalkit.core.schemas import Example, TargetOutput
from evalkit.llm import ChatClient, EndpointParams


class OpenAIHttpParams(EndpointParams):
    system_prompt: str = ""


@TARGETS.register("openai_http", OpenAIHttpParams)
class OpenAIHttpTarget:
    """Any OpenAI-compatible /chat/completions endpoint (OpenAI, OpenRouter, vLLM, Ollama)."""

    def __init__(self, params: OpenAIHttpParams, transport: Any = None):
        self.system_prompt = params.system_prompt
        self.client = ChatClient(params, transport=transport)

    def run(self, example: Example) -> TargetOutput:
        messages = [{"role": "user", "content": example.input}]
        if self.system_prompt:
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        start = time.perf_counter()
        try:
            reply = self.client.chat(messages)
        except Exception as e:  # network and HTTP errors become a scored failure
            return TargetOutput(error=f"{type(e).__name__}: {e}")
        return TargetOutput(
            output=reply.text,
            latency_ms=(time.perf_counter() - start) * 1000,
            cost_usd=reply.cost_usd,
        )
