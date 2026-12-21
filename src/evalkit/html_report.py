"""Self-contained HTML pages: one run (metrics with CI bars, categories, every example) and a trend
across runs (one sparkline per metric)."""

from __future__ import annotations

from html import escape

from evalkit.core.schemas import ExampleResult, MetricSummary, RunResult
from evalkit.report import chronological, fmt, trend_metrics

STYLE = """
body { font: 14px/1.45 system-ui, sans-serif; margin: 2rem auto; max-width: 72rem; color: #1d1d1f; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0 2rem; }
th, td { border-bottom: 1px solid #e3e3e8; padding: .35rem .6rem; text-align: left; vertical-align: top; }
th { background: #f5f5f7; }
td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
tr.fail td:first-child { border-left: 4px solid #c9372c; }
.bar { position: relative; width: 10rem; height: .7rem; background: #ececf1; border-radius: 3px; }
.bar span { position: absolute; top: 0; bottom: 0; background: #8fb3e8; border-radius: 3px; }
.bar i { position: absolute; top: -2px; bottom: -2px; width: 2px; background: #1d4f91; }
.zero { color: #c9372c; font-weight: 600; }
pre { white-space: pre-wrap; margin: 0; max-width: 40rem; }
.meta { color: #6e6e73; }
"""


def run_report_html(run: RunResult) -> str:
    title = f"evalkit run: {run.name}"
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>{escape(title)}</title><style>{STYLE}</style></head><body>",
        f"<h1>{escape(title)}</h1>",
        f'<p class="meta">Dataset <code>{escape(run.dataset_version)}</code> '
        f"(split <code>{escape(run.dataset_split)}</code>), {len(run.examples)} examples, "
        f"config <code>{escape(run.config_hash)}</code>, {escape(run.created_at)}.</p>",
        "<h2>Metrics</h2>",
        _metrics_table(run),
    ]
    if run.by_category:
        parts += ["<h2>By category</h2>", _category_table(run)]
    parts += ["<h2>Examples</h2>", _examples_table(run), "</body></html>"]
    return "\n".join(parts) + "\n"


def _metrics_table(run: RunResult) -> str:
    rows = [
        "<table><tr><th>Metric</th><th>Mean</th><th>95% CI</th><th></th><th>n</th><th>Better</th></tr>"
    ]
    for s in run.metrics.values():
        rows.append(
            f"<tr><td>{escape(s.metric)}</td><td class=num>{fmt(s.mean)}</td>"
            f"<td class=num>[{fmt(s.ci_low)}, {fmt(s.ci_high)}]</td><td>{_bar(s)}</td>"
            f"<td class=num>{s.n}</td><td>{'higher' if s.higher_is_better else 'lower'}</td></tr>"
        )
    return "\n".join(rows) + "</table>"


def _bar(s: MetricSummary) -> str:
    """CI band and mean on a 0..1 axis; metrics outside that range (latency, cost) get no bar."""
    values = (s.mean, s.ci_low, s.ci_high)
    if any(v is None or not 0 <= v <= 1 for v in values):
        return ""
    lo, hi = s.ci_low * 100, s.ci_high * 100
    return (
        f'<div class="bar"><span style="left:{lo:.1f}%;width:{hi - lo:.1f}%"></span>'
        f'<i style="left:{s.mean * 100:.1f}%"></i></div>'
    )


def _category_table(run: RunResult) -> str:
    metrics = list(run.metrics)
    head = "".join(f"<th>{escape(m)}</th>" for m in metrics)
    rows = [f"<table><tr><th>Category</th>{head}</tr>"]
    for cat, summaries in run.by_category.items():
        cells = "".join(
            f"<td class=num>{fmt(summaries[m].mean) if m in summaries else '—'}</td>"
            for m in metrics
        )
        rows.append(f"<tr><td>{escape(cat)}</td>{cells}</tr>")
    return "\n".join(rows) + "</table>"


def _failed(run: RunResult, ex: ExampleResult) -> bool:
    return any(
        v == 0.0 and run.metrics[m].higher_is_better
        for m, v in ex.scores.items()
        if m in run.metrics
    )


def _examples_table(run: RunResult) -> str:
    rows = [
        "<table><tr><th>Id</th><th>Category</th><th>Input</th><th>Expected</th>"
        "<th>Output</th><th>Scores</th></tr>"
    ]
    for ex in run.examples:
        cls = ' class="fail"' if _failed(run, ex) else ""
        scores = "<br>".join(_score_cell(m, v, ex.details.get(m)) for m, v in ex.scores.items())
        output = ex.output.output if ex.output.error is None else f"error: {ex.output.error}"
        rows.append(
            f"<tr{cls}><td>{escape(ex.example_id)}</td><td>{escape(ex.category)}</td>"
            f"<td>{escape(ex.input)}</td><td>{escape(ex.expected or '—')}</td>"
            f"<td><pre>{escape(output)}</pre></td><td class=num>{scores}</td></tr>"
        )
    return "\n".join(rows) + "</table>"


def _score_cell(metric: str, value: float | None, detail: str | None) -> str:
    text = f"{escape(metric)}: {fmt(value)}"
    if value == 0.0:
        text = f'<span class="zero">{text}</span>'
    if detail:
        text += f' <span class="meta">({escape(detail)})</span>'
    return text


def trend_html(runs: list[RunResult]) -> str:
    ordered = chronological(runs)
    metrics = trend_metrics(ordered)
    head = "".join(f"<th>{escape(m)}</th>" for m in metrics)
    spark = "".join(f"<td>{_sparkline([r.metrics.get(m) for r in ordered])}</td>" for m in metrics)
    rows = [f"<table><tr><th>Run</th><th>Created</th>{head}</tr>"]
    rows.append(f"<tr><td></td><td class=meta>trend</td>{spark}</tr>")
    for r in ordered:
        cells = "".join(
            f"<td class=num>{fmt(r.metrics[m].mean) if m in r.metrics else '—'}</td>"
            for m in metrics
        )
        rows.append(f"<tr><td>{escape(r.name)}</td><td>{escape(r.created_at)}</td>{cells}</tr>")
    return (
        "\n".join(
            [
                "<!doctype html>",
                '<html lang="en"><head><meta charset="utf-8">',
                f"<title>evalkit trend</title><style>{STYLE}</style></head><body>",
                f"<h1>evalkit trend over {len(ordered)} runs</h1>",
                "\n".join(rows) + "</table>",
                "</body></html>",
            ]
        )
        + "\n"
    )


def _sparkline(summaries: list[MetricSummary | None], width: int = 120, height: int = 28) -> str:
    """Polyline of the means, scaled to their own range; empty with fewer than two points."""
    points = [(i, s.mean) for i, s in enumerate(summaries) if s is not None and s.mean is not None]
    if len(points) < 2:
        return ""
    lo, hi = min(v for _, v in points), max(v for _, v in points)
    span = (hi - lo) or 1.0
    last = len(summaries) - 1 or 1
    coords = " ".join(
        f"{i / last * (width - 4) + 2:.1f},{height - 2 - (v - lo) / span * (height - 4):.1f}"
        for i, v in points
    )
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">'
        f'<polyline points="{coords}" fill="none" stroke="#1d4f91" stroke-width="1.5"/></svg>'
    )
