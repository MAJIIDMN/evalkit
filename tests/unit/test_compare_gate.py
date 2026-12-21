from evalkit.compare import compare_runs
from evalkit.config import GateConfig
from evalkit.gate import run_gate
from tests.unit.runs import make_run

N = 40
BASE = make_run(
    "base", {"contains": [1.0] * N, "latency": [100.0] * N}, lower_is_better={"latency"}
)


def cand(contains, latency=None):
    return make_run(
        "cand",
        {"contains": contains, "latency": latency or [100.0] * N},
        lower_is_better={"latency"},
    )


def gate(rules):
    return GateConfig.model_validate({"rules": rules})


def test_comparison_pairs_by_id_and_lists_flipped_examples():
    c = compare_runs(BASE, cand([0.0] * 10 + [1.0] * 30))
    mc = c.metrics["contains"]
    assert mc.n_pairs == N
    assert mc.mean_diff == -0.25
    assert mc.worsening == 0.25
    assert mc.p_value < 0.01
    assert [f.example_id for f in c.regressions] == [f"e{i}" for i in range(10)]


def test_lower_is_better_metrics_worsen_when_they_grow():
    c = compare_runs(BASE, cand([1.0] * N, latency=[150.0] * N))
    assert c.metrics["latency"].worsening == 50.0


def test_gate_fails_on_significant_drop_beyond_threshold():
    report = run_gate(
        compare_runs(BASE, cand([0.0] * 10 + [1.0] * 30)),
        gate([{"metric": "contains", "max_drop": 0.05}]),
    )
    assert not report.passed
    assert report.exit_code == 1
    assert "worse by 0.25" in report.verdicts[0].reason


def test_gate_passes_drop_that_is_not_significant():
    noisy = [0.0, 0.0] + [1.0] * (N - 2)
    report = run_gate(
        compare_runs(BASE, cand(noisy)), gate([{"metric": "contains", "max_drop": 0.01}])
    )
    assert report.passed
    assert "noise" in report.verdicts[0].reason


def test_gate_without_significance_uses_threshold_only():
    noisy = [0.0, 0.0] + [1.0] * (N - 2)
    rule = {"metric": "contains", "max_drop": 0.01, "require_significance": False}
    assert not run_gate(compare_runs(BASE, cand(noisy)), gate([rule])).passed


def test_gate_fails_safe_on_small_samples_and_missing_metrics():
    small = make_run("s", {"contains": [1.0] * 5})
    report = run_gate(
        compare_runs(small, small),
        gate([{"metric": "contains"}, {"metric": "judge_correctness"}]),
    )
    assert [v.status for v in report.verdicts] == ["fail", "fail"]
    assert "only 5" in report.verdicts[0].reason
    assert "missing" in report.verdicts[1].reason


def test_improvement_passes():
    worse_base = make_run(
        "b",
        {"contains": [0.0] * 20 + [1.0] * 20, "latency": [100.0] * N},
        lower_is_better={"latency"},
    )
    assert run_gate(
        compare_runs(worse_base, cand([1.0] * N)), gate([{"metric": "contains"}])
    ).passed
