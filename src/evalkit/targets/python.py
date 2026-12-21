"""Targets that call Python code or replay recorded outputs."""

from __future__ import annotations

import importlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from evalkit.core.registry import TARGETS
from evalkit.core.schemas import Example, TargetOutput


def to_output(value: Any) -> TargetOutput:
    """str -> raw output; dict with `output` -> TargetOutput fields; any other dict -> JSON text."""
    if isinstance(value, TargetOutput):
        return value
    if isinstance(value, str):
        return TargetOutput(output=value)
    if isinstance(value, dict):
        if "output" in value:
            fields = dict(value)
            if not isinstance(fields["output"], str):
                fields["output"] = json.dumps(fields["output"])
            return TargetOutput.model_validate(fields)
        return TargetOutput(output=json.dumps(value))
    raise TypeError(f"Target returned {type(value).__name__}; expected str, dict or TargetOutput")


class PythonParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    kwargs: dict[str, Any] = {}


def import_callable(path: str) -> Callable[..., Any]:
    module_name, sep, attr = path.partition(":")
    if not sep:
        raise ValueError(f"Expected 'module:function', got {path!r}")
    fn = getattr(importlib.import_module(module_name), attr)
    if not callable(fn):
        raise TypeError(f"{path} is not callable")
    return fn


@TARGETS.register("python", PythonParams)
class PythonTarget:
    """Calls `module:function(input, **kwargs)`; it returns str, dict or TargetOutput."""

    def __init__(self, params: PythonParams):
        self.fn = import_callable(params.path)
        self.kwargs = params.kwargs

    def run(self, example: Example) -> TargetOutput:
        start = time.perf_counter()
        try:
            out = to_output(self.fn(example.input, **self.kwargs))
        except Exception as e:  # a crashing target is a scored failure, not a crashed run
            return TargetOutput(error=f"{type(e).__name__}: {e}")
        if not out.latency_ms:
            out.latency_ms = (time.perf_counter() - start) * 1000
        return out


class RecordedParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str


@TARGETS.register("recorded", RecordedParams)
class RecordedTarget:
    """Replays outputs from a JSONL of {id, output, latency_ms?, cost_usd?}."""

    def __init__(self, params: RecordedParams):
        self.records: dict[str, TargetOutput] = {}
        for line in Path(params.path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                self.records[str(row.pop("id"))] = to_output(row)

    def run(self, example: Example) -> TargetOutput:
        rec = self.records.get(example.id)
        if rec is None:
            return TargetOutput(error=f"no recorded output for id {example.id!r}")
        return rec.model_copy()
