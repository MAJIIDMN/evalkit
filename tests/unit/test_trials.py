"""Repeated trials: per-trial scores, pass@1 as the mean and pass^k as "every trial passed"."""

import pytest

from evalkit.config import RunConfig
from evalkit.core.registry import TARGETS
from evalkit.core.schemas import Example, TargetOutput
from evalkit.runner import run_eval


@TARGETS.register("test_flaky")
class FlakyTarget:
    """Answers right except on trial 1 of examples whose id ends in an odd digit."""

    def __init__(self, params):
        pass

    def run(self, example: Example) -> TargetOutput:
        trial = example.metadata["trial"]
        wrong = trial == 1 and int(example.id[-1]) % 2 == 1
        return TargetOutput(output="nope" if wrong else (example.expected or ""))


def config(tmp_path, trials):
    data = tmp_path / "d.jsonl"
    data.write_text(
        "".join(f'{{"id": "e{i}", "input": "q{i}", "expected": "a{i}"}}\n' for i in range(4))
    )
    return RunConfig.model_validate(
        {
            "name": "flaky",
            "dataset": {"impl": "jsonl", "path": str(data)},
            "target": {"impl": "test_flaky"},
            "scorers": [{"impl": "exact"}, {"impl": "latency"}],
            "trials": trials,
        }
    )


def test_three_trials_report_pass_at_1_and_pass_hat_k(tmp_path):
    run = run_eval(config(tmp_path, trials=3))
    assert run.metrics["exact"].mean == pytest.approx(10 / 12)
    assert run.metrics["exact^3"].mean == pytest.approx(0.5)
    assert "latency^3" not in run.metrics  # pass^k only for 0/1 metrics
    e1 = next(r for r in run.examples if r.example_id == "e1")
    assert [t.scores["exact"] for t in e1.trials] == [1.0, 0.0, 1.0]
    assert e1.scores["exact"] == pytest.approx(2 / 3)
    assert e1.scores["exact^3"] == 0.0


def test_a_single_trial_keeps_the_plain_result_shape(tmp_path):
    run = run_eval(config(tmp_path, trials=1))
    assert set(run.metrics) == {"exact", "latency"}
    assert all(r.trials == [] for r in run.examples)
