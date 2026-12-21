"""`evalkit` command line."""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel

from evalkit.core.registry import REGISTRIES

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Run config YAML.")]
OverrideOpt = Annotated[
    list[str] | None, typer.Option("--override", "-o", help="key.path=value, repeatable.")
]
RunArg = Annotated[Path, typer.Argument(help="results.json or the run folder holding it.")]
OutOpt = Annotated[Path | None, typer.Option("--out", help="Also write the output to this file.")]


class Format(StrEnum):
    md = "md"
    json = "json"


class ReportFormat(StrEnum):
    md = "md"
    html = "html"


@app.callback()
def main() -> None:
    """Run, score, compare and gate LLM evals."""


def _emit(text: str, out: Path | None) -> None:
    typer.echo(text, nl=False)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)


def _emit_model(model: BaseModel, render_md: Callable[[Any], str], fmt: Format, out: Path | None):
    _emit(model.model_dump_json(indent=2) + "\n" if fmt is Format.json else render_md(model), out)


@app.command()
def stages() -> None:
    """List every registered implementation per stage."""
    for kind, registry in REGISTRIES.items():
        typer.echo(f"{kind}:")
        for name in registry.names():
            typer.echo(f"  {name:<18} {registry.describe(name)}")


@app.command()
def run(
    config: ConfigOpt,
    override: OverrideOpt = None,
    output_dir: Annotated[
        Path | None, typer.Option("--output-dir", help="Overrides `output_dir` in the config.")
    ] = None,
) -> None:
    """Run CONFIG over its dataset; write <output_dir>/<name>/results.json and summary.md."""
    from evalkit.config import load_config, parse_overrides
    from evalkit.report import run_summary_md
    from evalkit.runner import run_eval, write_run

    cfg = load_config(config, parse_overrides(override or []))
    result = run_eval(cfg)
    folder = write_run(result, output_dir or cfg.output_dir)
    cached = sum(r.output.cached for r in result.examples)
    errors = sum(r.output.error is not None for r in result.examples)
    judge_errors = sum(
        any(d.startswith("judge error") for d in r.details.values()) for r in result.examples
    )
    typer.echo(run_summary_md(result))
    typer.echo(
        f"{len(result.examples)} examples ({cached} from cache, {errors} target errors, "
        f"{judge_errors} judge errors)"
    )
    typer.echo(f"wrote {folder / 'results.json'}")


@app.command()
def report(
    results: RunArg,
    fmt: Annotated[
        ReportFormat, typer.Option("--format", help="md summary or a self-contained html page.")
    ] = ReportFormat.md,
    out: OutOpt = None,
) -> None:
    """Summary of one run, as Markdown or as an HTML page listing every example."""
    from evalkit.html_report import run_report_html
    from evalkit.report import run_summary_md
    from evalkit.runner import load_run

    run = load_run(results)
    _emit(run_report_html(run) if fmt is ReportFormat.html else run_summary_md(run), out)


@app.command()
def trend(
    results: Annotated[list[Path], typer.Argument(help="Run folders or results.json files.")],
    fmt: Annotated[
        ReportFormat, typer.Option("--format", help="md table or html page with sparklines.")
    ] = ReportFormat.md,
    out: OutOpt = None,
) -> None:
    """Metric means across several runs, oldest first."""
    from evalkit.html_report import trend_html
    from evalkit.report import trend_md
    from evalkit.runner import load_run

    runs = [load_run(p) for p in results]
    _emit(trend_html(runs) if fmt is ReportFormat.html else trend_md(runs), out)


@app.command()
def compare(
    base: RunArg,
    cand: RunArg,
    fmt: Annotated[Format, typer.Option("--format", help="md table or full json.")] = Format.md,
    out: OutOpt = None,
) -> None:
    """Paired comparison of every shared metric: means, CIs, delta and p-value."""
    from evalkit.compare import compare_runs
    from evalkit.report import comparison_table_md
    from evalkit.runner import load_run

    _emit_model(compare_runs(load_run(base), load_run(cand)), comparison_table_md, fmt, out)


@app.command()
def gate(
    base: RunArg,
    cand: RunArg,
    config: Annotated[Path, typer.Option("--config", "-c", help="Gate rules YAML.")],
    out: OutOpt = None,
) -> None:
    """Apply gate rules to BASE vs CAND; print the PR comment; exit 1 on regression, 2 on bad input."""
    from evalkit.compare import compare_runs
    from evalkit.config import load_gate
    from evalkit.gate import run_gate
    from evalkit.report import pr_comment_md
    from evalkit.runner import load_run

    try:
        gate_cfg = load_gate(config)
        base_run, cand_run = load_run(base), load_run(cand)
    except (OSError, ValueError) as e:  # pydantic's ValidationError is a ValueError
        typer.echo(f"evalkit: cannot gate: {e}", err=True)
        raise typer.Exit(2) from e
    cmp = compare_runs(base_run, cand_run, gate_cfg.stats)
    result = run_gate(cmp, gate_cfg)
    _emit(pr_comment_md(cmp, result), out)
    raise typer.Exit(result.exit_code)


@app.command()
def calibrate(
    results: RunArg,
    labels: Annotated[Path, typer.Option("--labels", help="Human labels JSONL {id, label}.")],
    metric: Annotated[str, typer.Option("--metric", help="Judge metric to check.")] = (
        "judge_correctness"
    ),
    threshold: Annotated[float, typer.Option(help="Judge value at or above = pass.")] = 0.5,
    fmt: Annotated[Format, typer.Option("--format", help="md table or full json.")] = Format.md,
    out: OutOpt = None,
) -> None:
    """Agreement of a run's judge with human labels: kappa, alpha, TPR/TNR, confusion matrix."""
    from evalkit.calibrate import calibrate as run_calibration
    from evalkit.calibrate import read_labels
    from evalkit.report import calibration_md
    from evalkit.runner import load_run

    rep = run_calibration(load_run(results), read_labels(labels), metric, threshold)
    _emit_model(rep, calibration_md, fmt, out)


@app.command("position-bias")
def position_bias(
    verdicts: Annotated[
        Path, typer.Argument(help="Pairwise verdicts JSONL {id, first, second, winner}.")
    ],
    fmt: Annotated[Format, typer.Option("--format", help="md table or full json.")] = Format.md,
    out: OutOpt = None,
) -> None:
    """Check a pairwise judge for position bias: order consistency and first-slot win rate."""
    from evalkit.calibrate import position_bias as check_position_bias
    from evalkit.calibrate import read_pairwise
    from evalkit.report import position_bias_md

    _emit_model(check_position_bias(read_pairwise(verdicts)), position_bias_md, fmt, out)


class ExportFormat(StrEnum):
    inspect = "inspect"
    promptfoo = "promptfoo"


@app.command()
def export(
    config: ConfigOpt,
    fmt: Annotated[
        ExportFormat, typer.Option("--format", help="inspect (JSONL) or promptfoo (tests YAML).")
    ],
    override: OverrideOpt = None,
    out: OutOpt = None,
) -> None:
    """Write CONFIG's dataset as Inspect AI samples or promptfoo test cases."""
    from evalkit.config import load_config, parse_overrides
    from evalkit.core.registry import DATASETS
    from evalkit.export import WRITERS

    cfg = load_config(config, parse_overrides(override or []))
    _emit(WRITERS[fmt.value](DATASETS.create(cfg.dataset).load()), out)
