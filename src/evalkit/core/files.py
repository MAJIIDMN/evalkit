"""Reading JSONL into validated models, id checks, and short content hashes used as versions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)


def read_jsonl_models(path: str | Path, model: type[M]) -> list[M]:
    """One model per non-blank line; a bad line raises ValueError naming `path:line`."""
    path = Path(path)
    rows: list[M] = []
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(model.model_validate_json(line))
        except ValidationError as e:
            raise ValueError(f"{path}:{lineno}: {e}") from e
    return rows


def reject_duplicate_ids(source: str | Path, ids: list[str]) -> None:
    seen: set[str] = set()
    for i in ids:
        if i in seen:
            raise ValueError(f"{source}: duplicate id {i!r}")
        seen.add(i)


def content_hash(data: Any) -> str:
    """First 12 hex digits of the SHA-256 of `data` as canonical JSON."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]
