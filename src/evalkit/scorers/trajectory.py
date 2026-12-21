"""Scorers for agent trajectories: which tools were called, with which arguments, and the end state.

Expectations live in the example's metadata (`required_tools`, `forbidden_tools`, `expected_calls`,
`expected_state`); a scorer skips examples that set none of its keys.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from evalkit.core.registry import SCORERS
from evalkit.core.schemas import Example, Score, TargetOutput, Trajectory
from evalkit.scorers.deterministic import BaseScorer, ScorerParams


class TrajectoryScorer(BaseScorer):
    keys: tuple[str, ...] = ()

    def _score(self, example: Example, output: TargetOutput) -> Score:
        if not any(k in example.metadata for k in self.keys):
            return self._skip("no trajectory expectations")
        if output.trajectory is None:
            return self._result(False, "target returned no trajectory")
        return self._check(example.metadata, output.trajectory)

    def _check(self, meta: dict[str, Any], traj: Trajectory) -> Score:
        raise NotImplementedError


class ToolCallsParams(ScorerParams):
    ordered: bool = Field(False, description="Required tools must first appear in listed order.")


@SCORERS.register("tool_calls", ToolCallsParams)
class ToolCalls(TrajectoryScorer):
    """Every `required_tools` entry was called and no `forbidden_tools` entry was."""

    impl = "tool_calls"
    keys = ("required_tools", "forbidden_tools")

    def _check(self, meta, traj):
        called = [s.name for s in traj.steps]
        required = meta.get("required_tools", [])
        missing = [t for t in required if t not in called]
        forbidden = sorted({t for t in meta.get("forbidden_tools", []) if t in called})
        problems = []
        if missing:
            problems.append(f"missing: {missing}")
        if forbidden:
            problems.append(f"forbidden: {forbidden}")
        if not problems and self.params.ordered:
            first_seen = [called.index(t) for t in required]
            if first_seen != sorted(first_seen):
                problems.append(f"out of order: {called}")
        return self._result(not problems, "; ".join(problems))


@SCORERS.register("tool_args", ScorerParams)
class ToolArgs(TrajectoryScorer):
    """Each `expected_calls` entry {name, args} matches a call whose args include those values."""

    impl = "tool_args"
    keys = ("expected_calls",)

    def _check(self, meta, traj):
        unmatched = [
            call["name"]
            for call in meta["expected_calls"]
            if not any(
                s.name == call["name"] and _includes(s.args, call.get("args", {}))
                for s in traj.steps
            )
        ]
        return self._result(not unmatched, f"no matching call: {unmatched}" if unmatched else "")


@SCORERS.register("end_state", ScorerParams)
class EndState(TrajectoryScorer):
    """The final state contains every key and value of `expected_state` (nested, subset match)."""

    impl = "end_state"
    keys = ("expected_state",)

    def _check(self, meta, traj):
        diffs = state_diff(meta["expected_state"], traj.final_state)
        return self._result(not diffs, "; ".join(diffs))


def _includes(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    return not state_diff(expected, actual)


def state_diff(expected: Any, actual: Any, path: str = "") -> list[str]:
    """Paths where `actual` lacks or differs from `expected`; extra keys in `actual` are fine."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        diffs: list[str] = []
        for key, value in expected.items():
            sub = f"{path}.{key}" if path else str(key)
            if key not in actual:
                diffs.append(f"{sub}: missing")
            else:
                diffs += state_diff(value, actual[key], sub)
        return diffs
    if expected != actual:
        return [f"{path or '<root>'}: expected {expected!r}, got {actual!r}"]
    return []
