from html.parser import HTMLParser

from typer.testing import CliRunner

from evalkit.cli import app
from evalkit.core.schemas import TargetOutput
from evalkit.html_report import run_report_html
from tests.unit.runs import make_run


class Parsed(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.tags: list[str] = []
        self.text: list[str] = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)

    def handle_data(self, data):
        self.text.append(data)


def run_with_hostile_output():
    run = make_run("toy", {"contains": [1.0, 0.0, None], "latency": [100.0, 120.0, 90.0]})
    run.examples[1].output = TargetOutput(output="<script>alert(1)</script> wrong")
    run.examples[1].details = {"contains": "missing: ['a']"}
    return run


def test_html_report_escapes_outputs_and_lists_metrics_and_failures():
    html = run_report_html(run_with_hostile_output())
    parsed = Parsed(html)
    assert "script" not in parsed.tags
    assert "<script>alert(1)</script> wrong" in "".join(parsed.text)
    assert "contains" in html and "latency" in html
    assert html.count('class="fail"') == 1  # only e1 failed a 0/1 metric
    assert "missing: [&#x27;a&#x27;]" in html


def test_report_command_writes_html(tmp_path):
    (tmp_path / "results.json").write_text(run_with_hostile_output().model_dump_json())
    out = tmp_path / "report.html"
    result = CliRunner().invoke(
        app, ["report", str(tmp_path), "--format", "html", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert out.read_text().startswith("<!doctype html>")
