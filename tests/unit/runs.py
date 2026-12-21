"""Build small RunResult objects for compare/gate/report tests."""

from statistics import fmean

from evalkit.core.schemas import ExampleResult, MetricSummary, RunResult, TargetOutput


def make_run(name, scores, lower_is_better=(), dataset="d1"):
    """scores: {metric: [value per example]}; example ids are e0, e1, ..."""
    n = len(next(iter(scores.values())))
    examples = [
        ExampleResult(
            example_id=f"e{i}",
            category="factual",
            input=f"q{i}",
            expected="a",
            output=TargetOutput(output="a"),
            scores={m: vals[i] for m, vals in scores.items()},
        )
        for i in range(n)
    ]
    metrics = {}
    for m, vals in scores.items():
        present = [v for v in vals if v is not None]
        mean = fmean(present) if present else None
        metrics[m] = MetricSummary(
            metric=m,
            n=len(present),
            mean=mean,
            ci_low=mean,
            ci_high=mean,
            higher_is_better=m not in lower_is_better,
        )
    return RunResult(
        name=name,
        config_hash="h",
        dataset_version=dataset,
        dataset_split="full",
        created_at="2026-01-01T00:00:00Z",
        metrics=metrics,
        examples=examples,
    )
