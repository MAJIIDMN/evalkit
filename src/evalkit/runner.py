"""Run one config end to end: dataset -> target (cached) -> scorers + judge -> summaries."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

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
    TrialResult,
)
from evalkit.core.stages import Cache, Dataset, Judge, Scorer, Target
from evalkit.html_report import run_report_html
from evalkit.report import run_summary_md
from evalkit.stats import bootstrap_ci


def run_eval(cfg: RunConfig) -> RunResult:
    dataset: Dataset = DATASETS.create(cfg.dataset)
    target: Target = TARGETS.create(cfg.target)
    scorers: list[Scorer] = [SCORERS.create(s) for s in cfg.scorers]
    judge_specs = cfg.all_judges()
    judges: list[Judge] = [JUDGES.create(j) for j in judge_specs]
    cache: Cache = CACHES.create(cfg.cache)

    graders: list[Scorer | Judge] = [*scorers, *judges]
    names = [g.name for g in graders]
    if len(set(names)) != len(names):
        raise ValueError(f"Metric names must be unique, got {names}; set `name:` on duplicates")

    target_spec = cfg.target.model_dump(mode="json")
    judge_dumps = [j.model_dump(mode="json") for j in judge_specs]
    results: list[ExampleResult] = []
    for ex in dataset.load():
        trials: list[TrialResult] = []
        details: dict[str, str] = {}
        for t in range(cfg.trials):
            # Each call sees its trial number, so seeded targets can vary between trials.
            trial_ex = ex.model_copy(update={"metadata": {**ex.metadata, "trial": t}})
            output = _target_output(target, target_spec, cache, trial_ex, t)
            scores = [s.score(trial_ex, output) for s in scorers]
            for judge, spec in zip(judges, judge_dumps, strict=True):
                scores.append(_judge_score(judge, spec, cache, trial_ex, output))
            trials.append(TrialResult(output=output, scores={s.metric: s.value for s in scores}))
            for s in scores:
                if s.detail:
                    details.setdefault(s.metric, s.detail)
        results.append(
            ExampleResult(
                example_id=ex.id,
                category=ex.category,
                input=ex.input,
                expected=ex.expected,
                output=trials[0].output,
                scores=trials[0].scores,
                details=details,
                trials=trials if cfg.trials > 1 else [],
            )
        )

    directions = {g.name: g.higher_is_better for g in graders}
    if cfg.trials > 1:
        directions |= _aggregate_trials(results, directions, cfg.trials)
    by_category: dict[str, list[ExampleResult]] = defaultdict(list)
    for r in results:
        by_category[r.category].append(r)
    return RunResult(
        name=cfg.name,
        config_hash=cfg.config_hash(),
        dataset_version=dataset.version(),
        dataset_split=dataset.split,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        metrics=summarize(results, directions, cfg.stats),
        by_category={
            cat: summarize(rows, directions, cfg.stats) for cat, rows in by_category.items()
        },
        examples=results,
    )


def _aggregate_trials(
    results: list[ExampleResult], directions: dict[str, bool], k: int
) -> dict[str, bool]:
    """Set each example's scores to trial means; add `<metric>^k` for higher-is-better 0/1 metrics."""
    metrics = list(directions)
    binary = [
        m
        for m in metrics
        if directions[m]
        and all(t.scores.get(m) in (None, 0.0, 1.0) for r in results for t in r.trials)
    ]
    for r in results:
        scores: dict[str, float | None] = {}
        for m in metrics:
            values = [t.scores[m] for t in r.trials if t.scores.get(m) is not None]
            scores[m] = fmean(values) if values else None
            if m in binary:
                scores[f"{m}^{k}"] = float(all(v == 1.0 for v in values)) if values else None
        r.scores = scores
    return {f"{m}^{k}": True for m in binary}


def _target_output(
    target: Target, spec: dict, cache: Cache, ex: Example, trial: int
) -> TargetOutput:
    fingerprint = getattr(target, "fingerprint", "")  # optional: hash of the code it runs
    key = cache_key(
        "target",
        spec,
        ex.input,
        *([trial] if trial else []),
        *([fingerprint] if fingerprint else []),
    )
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
    fingerprint = getattr(judge, "fingerprint", "")
    key = cache_key("judge", spec, fingerprint, ex.model_dump(mode="json"), out.output, out.error)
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
    """Write results.json, summary.md and report.html under <output_dir>/<run name>/."""
    folder = Path(output_dir) / run.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(run.model_dump_json(indent=2))
    (folder / "summary.md").write_text(run_summary_md(run))
    (folder / "report.html").write_text(run_report_html(run))
    return folder


def load_run(path: str | Path) -> RunResult:
    path = Path(path)
    if path.is_dir():
        path = path / "results.json"
    return RunResult.model_validate_json(path.read_text())
