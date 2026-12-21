"""Bootstrap confidence intervals and a paired sign-flip permutation test (stdlib only, seeded)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from statistics import fmean


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class PairedResult:
    n: int
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("no values")
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap_ci(
    values: list[float], confidence: float = 0.95, resamples: int = 2000, seed: int = 0
) -> Interval:
    """Percentile bootstrap interval for the mean."""
    if not values:
        raise ValueError("bootstrap_ci needs at least one value")
    mean = fmean(values)
    if len(set(values)) == 1:
        return Interval(mean, mean, mean)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(fmean(rng.choices(values, k=n)) for _ in range(resamples))
    alpha = (1 - confidence) / 2
    return Interval(mean, _percentile(means, alpha), _percentile(means, 1 - alpha))


def paired_test(
    diffs: list[float],
    confidence: float = 0.95,
    resamples: int = 2000,
    permutations: int = 5000,
    seed: int = 0,
) -> PairedResult:
    """Mean of per-example differences, its bootstrap CI, and a two-sided sign-flip p-value.

    Under the null the two systems are exchangeable per example, so each difference is equally
    likely to have either sign; this needs no normality and suits 0/1 scores.
    """
    if not diffs:
        raise ValueError("paired_test needs at least one pair")
    ci = bootstrap_ci(diffs, confidence, resamples, seed)
    observed = abs(fmean(diffs))
    nonzero = [d for d in diffs if d != 0]
    if not nonzero:
        return PairedResult(len(diffs), ci.mean, ci.low, ci.high, 1.0)
    rng = random.Random(seed + 1)
    n = len(diffs)
    hits = 0
    for _ in range(permutations):
        total = sum(d if rng.random() < 0.5 else -d for d in nonzero)
        if abs(total / n) >= observed - 1e-12:
            hits += 1
    return PairedResult(n, ci.mean, ci.low, ci.high, (hits + 1) / (permutations + 1))
