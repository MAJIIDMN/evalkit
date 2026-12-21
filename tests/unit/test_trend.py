from typer.testing import CliRunner

from evalkit.cli import app
from evalkit.html_report import trend_html
from evalkit.report import trend_md
from tests.unit.runs import make_run


def runs():
    older = make_run("v1", {"contains": [1.0, 0.0], "latency": [100.0, 100.0]})
    newer = make_run("v2", {"contains": [1.0, 1.0], "judge": [0.5, 0.5]})
    older.created_at, newer.created_at = "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z"
    return [newer, older]


def test_trend_md_orders_runs_by_time_and_marks_missing_metrics():
    md = trend_md(runs())
    lines = md.splitlines()
    assert lines[0] == "| Run | Created | contains | latency | judge |"
    assert lines[2].startswith("| v1 | 2026-01-01T00:00:00Z | 0.500 | 100.0 | — |")
    assert lines[3].startswith("| v2 | 2026-02-01T00:00:00Z | 1.000 | — | 0.500 |")


def test_trend_html_draws_one_sparkline_per_metric_with_two_points():
    html = trend_html(runs())
    assert html.count("<svg") == 1  # contains has two points; latency and judge have one
    assert "<td>v1</td>" in html


def test_trend_command_reads_several_runs(tmp_path):
    paths = []
    for run in runs():
        (tmp_path / run.name).mkdir()
        (tmp_path / run.name / "results.json").write_text(run.model_dump_json())
        paths.append(str(tmp_path / run.name))
    result = CliRunner().invoke(app, ["trend", *paths])
    assert result.exit_code == 0, result.output
    assert "| v1 |" in result.output
