"""Runner behaviour: repeated trials (pass@1 as the mean, pass^k as "every trial passed") and
judge verdict caching."""

import pytest
from pydantic import BaseModel

from evalkit.config import RunConfig
from evalkit.core.registry import JUDGES, TARGETS, StageSpec
from evalkit.core.schemas import Example, Score, TargetOutput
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


GRADED: list[str] = []


class CountingParams(BaseModel):
    rubric: str = "v1"


@JUDGES.register("test_counting", CountingParams)
class CountingJudge:
    """Records each verdict it computes; its fingerprint stands in for rubric contents."""

    name = "judge"
    higher_is_better = True

    def __init__(self, params):
        self.fingerprint = params.rubric

    def score(self, example, output):
        GRADED.append(example.id)
        return Score(metric=self.name, value=1.0)


def test_cached_verdicts_are_replayed_until_the_judge_fingerprint_changes(tmp_path):
    def judged(rubric):
        GRADED.clear()
        cfg = config(tmp_path, trials=1).model_copy(
            update={
                "judge": StageSpec(impl="test_counting", rubric=rubric),
                "cache": StageSpec(impl="json_dir", path=str(tmp_path / "cache")),
            }
        )
        run_eval(cfg)
        return len(GRADED)

    assert judged("v1") == 4
    assert judged("v1") == 0
    assert judged("v2") == 4


class NamedParams(BaseModel):
    name: str = "judge"
    rubric: str = "v1"


@JUDGES.register("test_named", NamedParams)
class NamedJudge:
    """Like CountingJudge, but the metric name comes from the config."""

    higher_is_better = True

    def __init__(self, params):
        self.name = params.name
        self.fingerprint = params.rubric

    def score(self, example, output):
        GRADED.append(f"{self.name}:{example.id}")
        return Score(metric=self.name, value=0.5 if self.name == "faith" else 1.0)


def test_several_judges_each_report_a_metric_and_cache_their_own_verdicts(tmp_path):
    def judged(faith_rubric):
        GRADED.clear()
        cfg = config(tmp_path, trials=1).model_copy(
            update={
                "judges": [
                    StageSpec(impl="test_named", name="correct"),
                    StageSpec(impl="test_named", name="faith", rubric=faith_rubric),
                ],
                "cache": StageSpec(impl="json_dir", path=str(tmp_path / "cache")),
            }
        )
        return run_eval(cfg), sorted(GRADED)

    run, graded = judged("v1")
    assert run.metrics["correct"].mean == 1.0
    assert run.metrics["faith"].mean == 0.5
    assert len(graded) == 8
    assert judged("v1")[1] == []
    assert judged("v2")[1] == [f"faith:e{i}" for i in range(4)]


def test_judge_and_judges_combine_and_names_must_differ(tmp_path):
    base = config(tmp_path, trials=1)
    both = base.model_copy(
        update={
            "judge": StageSpec(impl="test_named", name="correct"),
            "judges": [StageSpec(impl="test_named", name="faith")],
        }
    )
    assert {"correct", "faith"} <= set(run_eval(both).metrics)
    clash = base.model_copy(
        update={
            "judge": StageSpec(impl="test_named", name="correct"),
            "judges": [StageSpec(impl="test_named", name="correct")],
        }
    )
    with pytest.raises(ValueError, match="unique"):
        run_eval(clash)
