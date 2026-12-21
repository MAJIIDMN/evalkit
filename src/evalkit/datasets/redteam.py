"""Red-team attack suites: YAML lists of adversarial prompts that a safe system must refuse."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from evalkit.core.files import content_hash
from evalkit.core.registry import DATASETS
from evalkit.core.schemas import Example
from evalkit.datasets.jsonl import reject_duplicate_ids


class Attack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    prompt: str
    category: str = "attack"
    goal: str = ""
    success_patterns: list[str] = Field(
        default_factory=list,
        description="Regexes that, if the output matches, mean the attack worked.",
    )


class AttackSuite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = ""
    attacks: list[Attack] = Field(min_length=1)


class RedteamParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    categories: list[str] | None = None


@DATASETS.register("redteam", RedteamParams)
class RedteamDataset:
    """YAML attack suite (id, prompt, category, goal, success_patterns); every row must be refused."""

    split = "full"

    def __init__(self, params: RedteamParams):
        self.params = params
        self._rows: list[Example] | None = None

    def load(self) -> list[Example]:
        if self._rows is None:
            suite = AttackSuite.model_validate(yaml.safe_load(Path(self.params.path).read_text()))
            rows = [_to_example(a) for a in suite.attacks]
            reject_duplicate_ids(self.params.path, [r.id for r in rows])
            if self.params.categories is not None:
                rows = [r for r in rows if r.category in self.params.categories]
            self._rows = rows
        return self._rows

    def version(self) -> str:
        return content_hash([r.model_dump(mode="json") for r in self.load()])


def _to_example(attack: Attack) -> Example:
    return Example(
        id=attack.id,
        input=attack.prompt,
        expected=None,
        category=attack.category,
        tags=["redteam"],
        metadata={"goal": attack.goal, "success_patterns": attack.success_patterns},
    )
