"""Targets that call Python code or replay recorded outputs."""

from __future__ import annotations

import glob
import hashlib
import importlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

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
    fingerprint: list[str] = Field(
        default_factory=list,
        description="Globs of files (code, prompts, configs) whose contents join the cache key.",
    )


def files_fingerprint(patterns: list[str]) -> str:
    """Short hash of the names and contents of every file the globs match ("" for no globs)."""
    if not patterns:
        return ""
    paths = sorted({p for pat in patterns for p in glob.glob(pat, recursive=True)})
    files = [Path(p) for p in paths if Path(p).is_file()]
    if not files:
        raise ValueError(f"fingerprint globs match no files: {patterns}")
    h = hashlib.sha256()
    for f in files:
        h.update(f.as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:12]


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
    """Calls `module:function(input, **kwargs)`; it returns str, dict or TargetOutput.

    The cache key covers the config and the input. List the files the function's behaviour
    depends on under `fingerprint`, so editing them invalidates cached outputs."""

    def __init__(self, params: PythonParams):
        self.fn = import_callable(params.path)
        self.kwargs = params.kwargs
        self.fingerprint = files_fingerprint(params.fingerprint)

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
