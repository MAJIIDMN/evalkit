"""JSONL dataset loader with content-hash versioning and split filtering."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evalkit.core.registry import DATASETS
from evalkit.core.schemas import Example


class JsonlParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    split: str = Field(
        "full", description="`full` = every row; any other value = rows with that tag."
    )
    categories: list[str] | None = None
    limit: int | None = Field(None, ge=1)


@DATASETS.register("jsonl", JsonlParams)
class JsonlDataset:
    """One JSON object per line: id, input, expected, category, tags, metadata."""

    def __init__(self, params: JsonlParams):
        self.params = params
        self.split = params.split
        self._rows: list[Example] | None = None

    def load(self) -> list[Example]:
        if self._rows is None:
            self._rows = self._filter(read_jsonl(Path(self.params.path)))
        return self._rows

    def version(self) -> str:
        payload = json.dumps([r.model_dump(mode="json") for r in self.load()], sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def _filter(self, rows: list[Example]) -> list[Example]:
        p = self.params
        if p.split != "full":
            rows = [r for r in rows if p.split in r.tags]
        if p.categories is not None:
            rows = [r for r in rows if r.category in p.categories]
        return rows[: p.limit] if p.limit else rows


def read_jsonl(path: Path) -> list[Example]:
    rows: list[Example] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = Example.model_validate_json(line)
        except ValidationError as e:
            raise ValueError(f"{path}:{lineno}: {e}") from e
        if row.id in seen:
            raise ValueError(f"{path}:{lineno}: duplicate id {row.id!r}")
        seen.add(row.id)
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows
