# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep the extras that `make setup` installed.
RUN := uv run --no-sync
CONFIG ?= configs/toy.yaml
GATE ?= configs/gate.yaml
BASE ?= runs/toy
CAND ?= runs/demo/wrong_facts

.PHONY: setup hooks test lint format eval eval-agent gate demo-gate calibrate redteam stages clean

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

eval:             ## run CONFIG (default: toy baseline) -> runs/<name>/results.json + summary.md
	$(RUN) evalkit run -c $(CONFIG)

eval-agent:       ## toy support agent, 3 trials per task: trajectory scorers and pass^3
	$(RUN) evalkit run -c configs/agent.yaml

gate:             ## gate CAND against BASE with GATE rules; exit 1 on regression
	$(RUN) evalkit gate $(BASE) $(CAND) -c $(GATE)

demo-gate:        ## 5 degraded + 3 neutral candidates vs the toy baseline -> runs/demo/
	RUN="$(RUN)" GATE=$(GATE) ./scripts/demo_gate.sh

calibrate:        ## judge vs human labels (kappa, alpha, TPR/TNR) and pairwise position bias
	$(RUN) evalkit run -c configs/calibrate.yaml > /dev/null
	$(RUN) evalkit calibrate runs/calibrate --labels evals/calibration/human_labels.jsonl
	$(RUN) evalkit position-bias evals/calibration/pairwise_verdicts.jsonl

redteam:          ## toy bot vs the toy attack suite: attack success rate per category
	$(RUN) evalkit run -c configs/redteam.yaml

stages:
	$(RUN) evalkit stages

clean:            ## remove run outputs and the local cache
	rm -rf runs .evalkit_cache
