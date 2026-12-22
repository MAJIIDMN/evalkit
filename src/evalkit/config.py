"""Run and gate configuration.

A run config may `extends:` another file; mappings are deep-merged and lists replaced, so a candidate
config lists only what it changes. A stage whose `impl` changes is replaced whole, since the old
implementation's params mean nothing to the new one.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from evalkit.core.registry import StageSpec


class StatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence: float = Field(0.95, gt=0, lt=1)
    resamples: int = Field(
        2000, ge=100, description="Bootstrap resamples for confidence intervals."
    )
    permutations: int = Field(5000, ge=100, description="Sign flips for the paired test.")
    seed: int = 0


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    plugins: list[str] = Field(
        default_factory=list,
        description="Modules imported first, so project-specific stages can register themselves.",
    )
    dataset: StageSpec
    target: StageSpec
    scorers: list[StageSpec] = Field(min_length=1)
    judge: StageSpec | None = None
    judges: list[StageSpec] = Field(
        default_factory=list,
        description="More judges, e.g. correctness and faithfulness; each needs its own name.",
    )
    trials: int = Field(
        1, ge=1, description="Runs per example; k > 1 adds pass^k for every 0/1 metric."
    )
    cache: StageSpec = StageSpec(impl="none")
    stats: StatsConfig = StatsConfig()
    output_dir: str = "runs"

    @field_validator("plugins")
    @classmethod
    def _import_plugins(cls, modules: list[str]) -> list[str]:
        for module in modules:
            try:
                importlib.import_module(module)
            except ImportError as e:
                raise ValueError(f"Cannot import plugin {module!r}: {e}") from e
        return modules

    def all_judges(self) -> list[StageSpec]:
        """`judge` (if set) followed by `judges`."""
        return [*([self.judge] if self.judge else []), *self.judges]

    def config_hash(self) -> str:
        payload = self.model_dump(mode="json", exclude={"name", "description", "output_dir"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


class GateRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: str
    max_drop: float = Field(0.0, ge=0, description="Allowed worsening, in metric units.")
    require_significance: bool = True
    alpha: float = Field(0.05, gt=0, lt=1)
    min_samples: int = Field(20, ge=1)


class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rules: list[GateRule] = Field(min_length=1)
    correction: Literal["holm", "bonferroni", "none"] = Field(
        "holm",
        description="Multiple-comparison adjustment of p-values across the significance rules.",
    )
    stats: StatsConfig = StatsConfig()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        old = out.get(key)
        if (
            isinstance(value, dict)
            and isinstance(old, dict)
            and value.get("impl", old.get("impl")) == old.get("impl")
        ):
            out[key] = deep_merge(old, value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Config extends cycle: {' -> '.join(str(p) for p in (*seen, path))}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    return deep_merge(_read_yaml(path.parent / parent, (*seen, path)), data)


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """`a.b=1` -> {"a": {"b": 1}}. Values are parsed as YAML, so `true`, `3` and `[x]` work."""
    out: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Override must be key.path=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        node = out
        *parents, leaf = key.strip().split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(raw)
    return out


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> RunConfig:
    data = deep_merge(_read_yaml(Path(path)), overrides or {})
    return RunConfig.model_validate(data)


def load_gate(path: str | Path) -> GateConfig:
    return GateConfig.model_validate(yaml.safe_load(Path(path).read_text()) or {})
