"""Run one config end to end: dataset -> target (cached) -> scorers + judge -> summaries."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from evalkit.cache import cache_key
from evalkit.config import RunConfig, StatsConfig
from evalkit.core.registry import CACHES, DATASETS, JUDGES, SCORERS, TARGETS
from evalkit.core.schemas import (
    Example,
    ExampleResult,
    MetricSummary,
    RunResult,
    Score,
    TargetOutput,
)
from evalkit.core.stages import Cache, Judge, Scorer, Target
from evalkit.report import run_summary_md
from evalkit.stats import bootstrap_ci


def run_eval(
    cfg: RunConfig, on_example: Callable[[ExampleResult], None] | None = None
) -> RunResult:
    dataset = DATASETS.create(cfg.dataset)
    target: Target = TARGETS.create(cfg.target)
    scorers: list[Scorer] = [SCORERS.create(s) for s in cfg.scorers]
    judge: Judge | None = JUDGES.create(cfg.judge) if cfg.judge else None
    cache: Cache = CACHES.create(cfg.cache)

    graders: list[Scorer | Judge] = [*scorers, *([judge] if judge else [])]
    names = [g.name for g in graders]
    if len(set(names)) != len(names):
        raise ValueError(f"Metric names must be unique, got {names}; set `name:` on duplicates")

    target_spec = cfg.target.model_dump(mode="json")
    judge_spec = cfg.judge.model_dump(mode="json") if cfg.judge else None
    results: list[ExampleResult] = []
    for ex in dataset.load():
        output = _target_output(target, target_spec, cache, ex)
        scores = [s.score(ex, output) for s in scorers]
        if judge is not None:
            scores.append(_judge_score(judge, judge_spec, cache, ex, output))
        result = ExampleResult(
            example_id=ex.id,
            category=ex.category,
            input=ex.input,
            expected=ex.expected,
            output=output,
            scores={s.metric: s.value for s in scores},
            details={s.metric: s.detail for s in scores if s.detail},
        )
        results.append(result)
        if on_example:
            on_example(result)

    directions = {g.name: g.higher_is_better for g in graders}
    by_category: dict[str, list[ExampleResult]] = defaultdict(list)
    for r in results:
        by_category[r.category].append(r)
    return RunResult(
        name=cfg.name,
        config_hash=cfg.config_hash(),
        dataset_version=dataset.version(),
        dataset_split=cfg.dataset.params.get("split", "full"),
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        metrics=summarize(results, directions, cfg.stats),
        by_category={
            cat: summarize(rows, directions, cfg.stats) for cat, rows in by_category.items()
        },
        examples=results,
    )


def _target_output(target: Target, spec: dict, cache: Cache, ex: Example) -> TargetOutput:
    key = cache_key("target", spec, ex.input)
    hit = cache.get(key)
    if hit is not None:
        return TargetOutput.model_validate({**hit, "cached": True})
    output = target.run(ex)
    if not output.error:  # errors are retried on the next run instead of being replayed
        cache.set(key, output.model_dump(exclude={"cached"}))
    return output


def _judge_score(
    judge: Judge, spec: dict | None, cache: Cache, ex: Example, out: TargetOutput
) -> Score:
    key = cache_key("judge", spec, ex.model_dump(mode="json"), out.output, out.error)
    hit = cache.get(key)
    if hit is not None:
        return Score.model_validate(hit)
    score = judge.score(ex, out)
    if score.value is not None:
        cache.set(key, score.model_dump())
    return score


def summarize(
    results: list[ExampleResult], directions: dict[str, bool], stats: StatsConfig
) -> dict[str, MetricSummary]:
    out: dict[str, MetricSummary] = {}
    for metric, higher in directions.items():
        values = [r.scores[metric] for r in results if r.scores.get(metric) is not None]
        if values:
            ci = bootstrap_ci(values, stats.confidence, stats.resamples, stats.seed)
            mean, low, high = ci.mean, ci.low, ci.high
        else:
            mean = low = high = None
        out[metric] = MetricSummary(
            metric=metric,
            n=len(values),
            mean=mean,
            ci_low=low,
            ci_high=high,
            higher_is_better=higher,
        )
    return out


def write_run(run: RunResult, output_dir: str | Path) -> Path:
    """Write results.json and summary.md under <output_dir>/<run name>/ and return the folder."""
    folder = Path(output_dir) / run.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(run.model_dump_json(indent=2))
    (folder / "summary.md").write_text(run_summary_md(run))
    return folder


def load_run(path: str | Path) -> RunResult:
    path = Path(path)
    if path.is_dir():
        path = path / "results.json"
    return RunResult.model_validate_json(path.read_text())
