"""A scripted QA bot over a small knowledge base, with knobs that degrade it on purpose.

It exists so the harness can be demonstrated and tested offline: the baseline config uses it as a
"good" system, and the bad configs flip one knob each to simulate a regression a real PR could cause.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evalkit.core.registry import TARGETS
from evalkit.core.schemas import Example, TargetOutput

ABSTAIN_TEXT = "I don't know: the knowledge base has no answer to that."


class Fact(BaseModel):
    id: str
    text: str
    entities: list[str]
    aspects: list[str]

    def matches(self, query: str) -> bool:
        q = query.lower()
        return any(e in q for e in self.entities) and any(a in q for a in self.aspects)


class ToyBotParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kb_path: str = "evals/datasets/toy_kb.jsonl"
    hops: int = Field(2, ge=1, description="Retrieval rounds; round n queries with earlier facts.")
    cite: bool = True
    abstain: bool = Field(
        True, description="False: guess with the first fact instead of abstaining."
    )
    format: Literal["json", "text"] = "json"
    max_chars: int | None = Field(None, ge=1, description="Truncate the answer text.")
    noise: float = Field(0.0, ge=0, le=1, description="Share of answers swapped for a wrong fact.")
    seed: int = 0
    base_latency_ms: float = 120.0
    cost_per_call_usd: float = 0.0


@TARGETS.register("toy_bot", ToyBotParams)
class ToyBot:
    """Scripted keyword QA bot over evals/datasets/toy_kb.jsonl; deterministic for a given seed."""

    def __init__(self, params: ToyBotParams):
        self.p = params
        lines = Path(params.kb_path).read_text().splitlines()
        self.facts = [Fact.model_validate_json(line) for line in lines if line.strip()]

    def retrieve(self, question: str) -> list[Fact]:
        found: list[Fact] = []
        query = question
        for _ in range(self.p.hops):
            new = [f for f in self.facts if f not in found and f.matches(query)]
            if not new:
                break
            found.extend(new)
            query = " ".join([question, *(f.text for f in new)])
        return found

    def run(self, example: Example) -> TargetOutput:
        facts = self.retrieve(example.input)
        if not facts and not self.p.abstain:
            facts = [self.facts[0]]
        if facts and self._noisy(example.id):
            facts = [self._wrong_fact(example.id, facts)]

        if facts:
            answer = " ".join(f.text for f in facts)
            citations = [f.id for f in facts] if self.p.cite else []
        else:
            answer, citations = ABSTAIN_TEXT, []
        if self.p.max_chars is not None:
            answer = answer[: self.p.max_chars]

        if self.p.format == "json":
            output = json.dumps({"answer": answer, "citations": citations})
        else:
            output = answer + "".join(f" [{c}]" for c in citations)
        return TargetOutput(
            output=output,
            latency_ms=self.p.base_latency_ms + 0.5 * len(answer),
            cost_usd=self.p.cost_per_call_usd,
        )

    def _draw(self, example_id: str, salt: str) -> float:
        digest = hashlib.sha256(f"{self.p.seed}:{salt}:{example_id}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    def _noisy(self, example_id: str) -> bool:
        return self._draw(example_id, "noise") < self.p.noise

    def _wrong_fact(self, example_id: str, right: list[Fact]) -> Fact:
        others = [f for f in self.facts if f not in right]
        return others[int(self._draw(example_id, "pick") * len(others))]
