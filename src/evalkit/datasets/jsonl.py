"""JSONL dataset loader with content-hash versioning and split filtering."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from evalkit.core.files import content_hash, read_jsonl_models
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
        return content_hash([r.model_dump(mode="json") for r in self.load()])

    def _filter(self, rows: list[Example]) -> list[Example]:
        p = self.params
        if p.split != "full":
            rows = [r for r in rows if p.split in r.tags]
        if p.categories is not None:
            rows = [r for r in rows if r.category in p.categories]
        return rows[: p.limit] if p.limit else rows


def read_jsonl(path: Path) -> list[Example]:
    rows = read_jsonl_models(path, Example)
    if not rows:
        raise ValueError(f"{path} has no rows")
    reject_duplicate_ids(path, [r.id for r in rows])
    return rows


def reject_duplicate_ids(source: str | Path, ids: list[str]) -> None:
    seen: set[str] = set()
    for i in ids:
        if i in seen:
            raise ValueError(f"{source}: duplicate id {i!r}")
        seen.add(i)
