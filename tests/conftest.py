from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch):
    """Configs use repo-relative paths, as `make` targets do."""
    monkeypatch.chdir(ROOT)
