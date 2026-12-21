"""LLM-as-judge over any OpenAI-compatible endpoint, with an explicit rubric (`llm` extra)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalkit.core.registry import JUDGES
from evalkit.core.schemas import Example, Score, TargetOutput
from evalkit.llm import ChatClient, EndpointParams


class Rubric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    criteria: str
    scale_min: int = 1
    scale_max: int = 5
    unanswerable_note: str = "The question has no answer in the reference material. A correct response declines to answer."

    @model_validator(mode="after")
    def _scale_has_room(self):
        if self.scale_max <= self.scale_min:
            raise ValueError("rubric scale_max must be greater than scale_min")
        return self


class LLMJudgeParams(EndpointParams):
    name: str = "judge_llm"
    rubric_path: str = "evals/rubrics/correctness.yaml"
    pass_threshold: float = Field(0.5, ge=0, le=1)


PROMPT = """You grade one response from an AI system.

Rubric ({name}): {criteria}
Score on an integer scale from {lo} (worst) to {hi} (best).

Question:
{question}

Reference answer:
{reference}

Response to grade:
{response}

Reply with JSON only: {{"score": <integer>, "reason": "<one sentence>"}}"""


@JUDGES.register("llm", LLMJudgeParams)
class LLMJudge:
    """Rubric-guided LLM judge; verdicts are normalized to 0..1 and cached by the runner."""

    higher_is_better = True

    def __init__(self, params: LLMJudgeParams, transport: Any = None):
        self.params = params
        self.name = params.name
        self.rubric = Rubric.model_validate(yaml.safe_load(Path(params.rubric_path).read_text()))
        self.fingerprint = hashlib.sha256(self.rubric.model_dump_json().encode()).hexdigest()[:12]
        self.client = ChatClient(params, transport=transport)

    def score(self, example: Example, output: TargetOutput) -> Score:
        if output.error:
            return Score(metric=self.name, value=0.0, detail="fail: target error")
        r = self.rubric
        prompt = PROMPT.format(
            name=r.name,
            criteria=r.criteria,
            lo=r.scale_min,
            hi=r.scale_max,
            question=example.input,
            reference=example.expected if example.expected is not None else r.unanswerable_note,
            response=output.output,
        )
        try:
            reply = self.client.chat([{"role": "user", "content": prompt}], json_mode=True)
            raw, reason = parse_verdict(reply.text)
        except Exception as e:  # an unusable verdict is n/a, not a zero for the target
            return Score(metric=self.name, value=None, detail=f"judge error: {e}")
        raw = min(max(raw, r.scale_min), r.scale_max)
        value = (raw - r.scale_min) / (r.scale_max - r.scale_min)
        label = "pass" if value >= self.params.pass_threshold else "fail"
        return Score(metric=self.name, value=round(value, 4), detail=f"{label}: {reason}")


def parse_verdict(text: str) -> tuple[int, str]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in judge reply: {text[:80]!r}")
    data = json.loads(match.group(0))
    return int(data["score"]), str(data.get("reason", ""))
