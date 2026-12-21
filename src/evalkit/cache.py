"""Caches for target outputs and judge verdicts, so re-runs and CI repeat no paid calls."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from evalkit.core.registry import CACHES


def cache_key(*parts: Any) -> str:
    payload = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


@CACHES.register("none")
class NoCache:
    """Disabled: every call goes to the target."""

    def __init__(self, params: BaseModel):
        pass

    def get(self, key: str) -> dict | None:
        return None

    def set(self, key: str, value: dict) -> None:
        pass


class JsonDirParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = ".evalkit_cache"


@CACHES.register("json_dir", JsonDirParams)
class JsonDirCache:
    """One JSON file per key under `path`; safe to commit or restore with actions/cache."""

    def __init__(self, params: JsonDirParams):
        self.root = Path(params.path)

    def _file(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        try:
            return json.loads(self._file(key).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def set(self, key: str, value: dict) -> None:
        path = self._file(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so a killed run never leaves a half-written entry.
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as fh:
            json.dump(value, fh, sort_keys=True)
        os.replace(tmp, path)
