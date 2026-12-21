"""Typed records passed between stages and written to results.json."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Example(BaseModel):
    """One dataset row. `expected=None` means the question is unanswerable: abstaining is correct."""

    model_config = ConfigDict(extra="forbid")

    id: str
    input: str
    expected: str | None = None
    category: str = "default"
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def answerable(self) -> bool:
        return self.expected is not None


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any = None


class Trajectory(BaseModel):
    """What an agent did: its tool calls in order and the state of the world afterwards."""

    steps: list[ToolCall] = Field(default_factory=list)
    final_state: dict[str, Any] = Field(default_factory=dict)


class TargetOutput(BaseModel):
    """What a target returned for one example. `output` is the raw text the system produced."""

    output: str = ""
    trajectory: Trajectory | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    error: str | None = None
    cached: bool = False


class Score(BaseModel):
    """One metric value for one example. `value=None` means the metric does not apply."""

    metric: str
    value: float | None
    detail: str = ""


class TrialResult(BaseModel):
    output: TargetOutput
    scores: dict[str, float | None]


class ExampleResult(BaseModel):
    """Scores of one example. With `trials: k > 1`, `scores` holds each metric's mean over the
    trials (pass@1 for 0/1 metrics) plus `<metric>^k` = 1.0 when every trial passed, `output` is
    the first trial's, and `trials` keeps every trial."""

    example_id: str
    category: str
    input: str
    expected: str | None
    output: TargetOutput
    scores: dict[str, float | None]
    details: dict[str, str] = Field(default_factory=dict)
    trials: list[TrialResult] = Field(default_factory=list)


class MetricSummary(BaseModel):
    metric: str
    n: int
    mean: float | None
    ci_low: float | None
    ci_high: float | None
    higher_is_better: bool = True


class RunResult(BaseModel):
    """Everything `evalkit run` produced. Compare and gate read only this file."""

    name: str
    config_hash: str
    dataset_version: str
    dataset_split: str
    created_at: str
    metrics: dict[str, MetricSummary]
    by_category: dict[str, dict[str, MetricSummary]] = Field(default_factory=dict)
    examples: list[ExampleResult]

    def values(self, metric: str) -> dict[str, float]:
        """Per-example values of one metric, keyed by example id, skipping n/a."""
        out: dict[str, float] = {}
        for ex in self.examples:
            v = ex.scores.get(metric)
            if v is not None:
                out[ex.example_id] = v
        return out
