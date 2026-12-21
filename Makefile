# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep the extras that `make setup` installed.
RUN := uv run --no-sync

.PHONY: setup hooks test lint format

setup:            ## core + httpx (LLM adapters) + dev tools; enough for tests and the offline demo
	uv sync --extra llm

hooks:
	$(RUN) pre-commit install

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

format:
	$(RUN) ruff check --fix src tests
	$(RUN) ruff format src tests
