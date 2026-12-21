"""Pair two runs by example id and compare every metric they share."""

from __future__ import annotations

from pydantic import BaseModel

from evalkit.config import StatsConfig
from evalkit.core.schemas import MetricSummary, RunResult
from evalkit.stats import paired_test


class MetricComparison(BaseModel):
    metric: str
    higher_is_better: bool
    base: MetricSummary
    cand: MetricSummary
    n_pairs: int
    mean_diff: float | None
    diff_ci_low: float | None
    diff_ci_high: float | None
    p_value: float | None

    @property
    def worsening(self) -> float | None:
        """How much worse the candidate is, in metric units; negative means it improved."""
        if self.mean_diff is None:
            return None
        return -self.mean_diff if self.higher_is_better else self.mean_diff


class Flip(BaseModel):
    example_id: str
    metric: str
    base: float
    cand: float


class Comparison(BaseModel):
    base_name: str
    cand_name: str
    base_dataset: str
    cand_dataset: str
    metrics: dict[str, MetricComparison]
    regressions: list[Flip]

    @property
    def same_dataset(self) -> bool:
        return self.base_dataset == self.cand_dataset


def compare_runs(base: RunResult, cand: RunResult, stats: StatsConfig | None = None) -> Comparison:
    stats = stats or StatsConfig()
    metrics: dict[str, MetricComparison] = {}
    flips: list[Flip] = []
    for name in [m for m in base.metrics if m in cand.metrics]:
        b, c = base.values(name), cand.values(name)
        shared = sorted(set(b) & set(c))
        hib = base.metrics[name].higher_is_better
        diffs = [c[i] - b[i] for i in shared]
        paired = (
            paired_test(diffs, stats.confidence, stats.resamples, stats.permutations, stats.seed)
            if diffs
            else None
        )
        metrics[name] = MetricComparison(
            metric=name,
            higher_is_better=hib,
            base=base.metrics[name],
            cand=cand.metrics[name],
            n_pairs=len(shared),
            mean_diff=paired.mean_diff if paired else None,
            diff_ci_low=paired.ci_low if paired else None,
            diff_ci_high=paired.ci_high if paired else None,
            p_value=paired.p_value if paired else None,
        )
        for i in shared:
            worse = c[i] < b[i] if hib else c[i] > b[i]
            if worse and _is_binary(b[i]) and _is_binary(c[i]):
                flips.append(Flip(example_id=i, metric=name, base=b[i], cand=c[i]))
    return Comparison(
        base_name=base.name,
        cand_name=cand.name,
        base_dataset=base.dataset_version,
        cand_dataset=cand.dataset_version,
        metrics=metrics,
        regressions=flips,
    )


def _is_binary(v: float) -> bool:
    return v in (0.0, 1.0)
