"""Offline rubric judge: token overlap with the reference plus a keyword rubric."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from evalkit.core.registry import JUDGES
from evalkit.core.schemas import Example, Score, TargetOutput
from evalkit.scorers.response import parse_response

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


class HeuristicJudgeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "judge_correctness"
    pass_threshold: float = Field(0.5, ge=0, le=1, description="Score at or above = pass label.")


@JUDGES.register("heuristic", HeuristicJudgeParams)
class HeuristicJudge:
    """Recall of reference and rubric-keyword tokens in the answer; abstention judged by `expected`."""

    higher_is_better = True

    def __init__(self, params: HeuristicJudgeParams):
        self.params = params
        self.name = params.name

    def score(self, example: Example, output: TargetOutput) -> Score:
        if output.error:
            return Score(metric=self.name, value=0.0, detail="fail: target error")
        resp = parse_response(output.output)
        if example.expected is None:
            ok = resp.abstained
            return Score(
                metric=self.name, value=float(ok), detail="pass" if ok else "fail: answered"
            )
        if resp.abstained:
            return Score(metric=self.name, value=0.0, detail="fail: abstained")
        phrases = [example.expected, *example.metadata.get("must_include", [])]
        phrases += example.metadata.get("rubric_keywords", [])
        wanted = set().union(*(tokens(p) for p in phrases))
        value = len(wanted & tokens(resp.answer)) / len(wanted) if wanted else 0.0
        label = "pass" if value >= self.params.pass_threshold else "fail"
        return Score(metric=self.name, value=round(value, 4), detail=label)
