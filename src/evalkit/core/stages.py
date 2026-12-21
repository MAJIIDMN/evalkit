"""One Protocol per pipeline stage. Implementations register under a name and are picked in YAML."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from evalkit.core.schemas import Example, Score, TargetOutput


@runtime_checkable
class Dataset(Protocol):
    split: str
    """Which slice of the source was loaded, recorded in results.json."""

    def load(self) -> list[Example]: ...

    def version(self) -> str:
        """Content hash of the rows actually loaded, so results name the exact data they used."""
        ...


@runtime_checkable
class Target(Protocol):
    def run(self, example: Example) -> TargetOutput: ...


@runtime_checkable
class Scorer(Protocol):
    name: str
    higher_is_better: bool

    def score(self, example: Example, output: TargetOutput) -> Score: ...


@runtime_checkable
class Judge(Protocol):
    """A scorer that grades against a rubric; may call an LLM, so its verdicts are cached.

    A judge may also set `fingerprint: str` (e.g. a hash of its rubric file); it joins the cache
    key, so editing the rubric re-grades instead of replaying old verdicts.
    """

    name: str
    higher_is_better: bool

    def score(self, example: Example, output: TargetOutput) -> Score: ...


@runtime_checkable
class Cache(Protocol):
    def get(self, key: str) -> dict | None: ...

    def set(self, key: str, value: dict) -> None: ...
