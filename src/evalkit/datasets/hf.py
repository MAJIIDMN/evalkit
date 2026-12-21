"""Hugging Face Hub datasets mapped onto evalkit examples (`hf` extra)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evalkit.core.registry import DATASETS
from evalkit.core.schemas import Example


class HfParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Hub dataset id, e.g. `org/name`.")
    name: str | None = Field(None, description="Dataset config name.")
    data_files: str | list[str] | None = Field(
        None, description="Local or remote files, with a builder `path` such as `json` or `csv`."
    )
    split: str = "test"
    revision: str | None = Field(None, description="Pin a commit so the rows cannot drift.")
    input_field: str
    expected_field: str | None = None
    id_field: str | None = Field(None, description="Defaults to the row index.")
    category_field: str | None = None
    limit: int | None = Field(None, ge=1)


@DATASETS.register("hf", HfParams)
class HfDataset:
    """Rows of a Hugging Face Hub dataset, mapped by field name; other fields go to metadata."""

    def __init__(self, params: HfParams):
        self.params = params
        self.split = params.split
        self._rows: list[Example] | None = None

    def load(self) -> list[Example]:
        if self._rows is None:
            try:
                from datasets import load_dataset
            except ImportError as e:
                raise ImportError("The hf dataset needs the `hf` extra: uv sync --extra hf") from e
            p = self.params
            data = load_dataset(
                p.path, name=p.name, split=p.split, revision=p.revision, data_files=p.data_files
            )
            rows = [self._example(i, dict(row)) for i, row in enumerate(data)]
            self._rows = rows[: p.limit] if p.limit else rows
        return self._rows

    def version(self) -> str:
        rows = [r.model_dump(mode="json") for r in self.load()]
        payload = json.dumps({"revision": self.params.revision, "rows": rows}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def _example(self, index: int, row: dict[str, Any]) -> Example:
        p = self.params
        expected = row.pop(p.expected_field, None) if p.expected_field else None
        return Example(
            id=str(row[p.id_field]) if p.id_field else str(index),
            input=str(row.pop(p.input_field)),
            expected=None if expected is None else str(expected),
            category=str(row[p.category_field]) if p.category_field else "default",
            metadata=row,
        )
