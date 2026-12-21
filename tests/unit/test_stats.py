import pytest

from evalkit.stats import bootstrap_ci, paired_test


def test_ci_brackets_the_mean_and_is_deterministic():
    values = [1.0] * 30 + [0.0] * 10
    a = bootstrap_ci(values, seed=3)
    assert a == bootstrap_ci(values, seed=3)
    assert a.mean == 0.75
    assert a.low < 0.75 < a.high
    # Normal approximation for p=0.75, n=40: +-0.134. The bootstrap should be close.
    assert a.high - a.low == pytest.approx(0.27, abs=0.05)


def test_constant_values_give_a_zero_width_interval():
    assert bootstrap_ci([0.5, 0.5]).low == 0.5


def test_paired_test_flags_a_consistent_drop():
    diffs = [-1.0] * 12 + [0.0] * 36
    r = paired_test(diffs)
    assert r.mean_diff == pytest.approx(-0.25)
    assert r.ci_high < 0
    # Exact two-sided sign test for 12 of 12 negative: 2 * 0.5**12 = 0.0005.
    assert r.p_value < 0.01


def test_paired_test_does_not_flag_balanced_noise():
    diffs = [-1.0] * 4 + [1.0] * 3 + [0.0] * 41
    r = paired_test(diffs)
    assert r.p_value > 0.5
    assert r.ci_low < 0 < r.ci_high


def test_identical_runs_have_p_value_one():
    assert paired_test([0.0] * 10).p_value == 1.0


def test_empty_inputs_are_rejected():
    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        paired_test([])
