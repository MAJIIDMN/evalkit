import json

import httpx
import pytest

from evalkit.core.registry import TARGETS
from evalkit.core.schemas import Example

EX = Example(id="f05", input="How much does the Petrel P2 weigh?", expected="1.8 kilograms")


def chat_transport(content, seen=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            },
        )

    return httpx.MockTransport(handler)


def test_openai_http_target_reports_text_and_cost():
    target = TARGETS.create(
        {
            "impl": "openai_http",
            "model": "m",
            "system_prompt": "Be brief.",
            "input_price_per_mtok": 1.0,
            "output_price_per_mtok": 10.0,
        },
        transport=chat_transport("1.8 kilograms"),
    )
    got = target.run(EX)
    assert got.output == "1.8 kilograms"
    assert got.cost_usd == pytest.approx(0.002)


def test_openai_http_target_turns_http_errors_into_target_errors():
    transport = httpx.MockTransport(lambda r: httpx.Response(500, json={}))
    target = TARGETS.create({"impl": "openai_http", "model": "m"}, transport=transport)
    assert "500" in target.run(EX).error
