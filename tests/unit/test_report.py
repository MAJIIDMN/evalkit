from evalkit.compare import compare_runs
from evalkit.config import GateConfig
from evalkit.gate import run_gate
from evalkit.report import PR_MARKER, comparison_table_md, fmt, fmt_p, pr_comment_md, run_summary_md
from tests.unit.runs import make_run

BASE = make_run(
    "toy", {"contains": [1.0] * 30, "latency": [120.0] * 30}, lower_is_better={"latency"}
)
CAND = make_run(
    "no_citations",
    {"contains": [0.0] * 8 + [1.0] * 22, "latency": [120.0] * 30},
    lower_is_better={"latency"},
    dataset="d2",
)


def test_fmt_handles_small_large_and_missing():
    assert fmt(0.75) == "0.750"
    assert fmt(152.25) == "152.2"
    assert fmt(-0.25, signed=True) == "-0.250"
    assert fmt(None) == "—"
    assert fmt_p(0.0002) == "<0.001"
    assert fmt_p(0.25) == "0.250"


def test_run_summary_lists_each_metric_with_direction():
    md = run_summary_md(BASE)
    assert "| contains | 1.000 [1.000, 1.000] | 30 | higher |" in md
    assert "| latency | 120.0 [120.0, 120.0] | 30 | lower |" in md


def test_comparison_table_shows_delta_and_p():
    md = comparison_table_md(compare_runs(BASE, CAND))
    row = next(line for line in md.splitlines() if line.startswith("| contains"))
    assert "-0.267" in row and "| 30 |" in row


def test_pr_comment_has_marker_verdict_rules_and_flipped_examples():
    cmp = compare_runs(BASE, CAND)
    report = run_gate(
        cmp, GateConfig.model_validate({"rules": [{"metric": "contains", "max_drop": 0.05}]})
    )
    md = pr_comment_md(cmp, report, max_examples=3)
    assert md.startswith(PR_MARKER)
    assert "evalkit gate: FAIL" in md
    assert "Datasets differ" in md
    assert "8 pass-to-fail flips on gated metrics" in md
    assert "… 5 more" in md
