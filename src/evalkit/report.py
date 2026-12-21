"""Markdown renderers: a run summary, a baseline-vs-candidate table, and the PR comment."""

from __future__ import annotations

from evalkit.compare import Comparison
from evalkit.core.schemas import MetricSummary, RunResult
from evalkit.gate import GateReport

PR_MARKER = "<!-- evalkit-gate -->"


def fmt(v: float | None, signed: bool = False) -> str:
    if v is None:
        return "—"
    spec = ".1f" if abs(v) >= 100 else ".3f"
    return format(v, ("+" if signed else "") + spec)


def fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _ci(s: MetricSummary) -> str:
    return f"{fmt(s.mean)} [{fmt(s.ci_low)}, {fmt(s.ci_high)}]"


def run_summary_md(run: RunResult) -> str:
    lines = [
        f"## evalkit run: {run.name}",
        "",
        f"Dataset `{run.dataset_version}` (split `{run.dataset_split}`), "
        f"{len(run.examples)} examples, config `{run.config_hash}`, {run.created_at}.",
        "",
        "| Metric | Mean [95% CI] | n | Better |",
        "|---|---|---|---|",
    ]
    for s in run.metrics.values():
        better = "higher" if s.higher_is_better else "lower"
        lines.append(f"| {s.metric} | {_ci(s)} | {s.n} | {better} |")
    if run.by_category:
        metrics = list(run.metrics)
        lines += ["", "| Category | " + " | ".join(metrics) + " |"]
        lines.append("|---" * (len(metrics) + 1) + "|")
        for cat, summaries in run.by_category.items():
            cells = [fmt(summaries[m].mean) if m in summaries else "—" for m in metrics]
            lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def comparison_table_md(cmp: Comparison) -> str:
    lines = [
        f"| Metric | Baseline `{cmp.base_name}` | Candidate `{cmp.cand_name}` | Δ [95% CI] | p | n |",
        "|---|---|---|---|---|---|",
    ]
    for mc in cmp.metrics.values():
        delta = (
            f"{fmt(mc.mean_diff, True)} [{fmt(mc.diff_ci_low, True)}, {fmt(mc.diff_ci_high, True)}]"
        )
        p = fmt_p(mc.p_value)
        lines.append(
            f"| {mc.metric} | {_ci(mc.base)} | {_ci(mc.cand)} | {delta} | {p} | {mc.n_pairs} |"
        )
    return "\n".join(lines) + "\n"


def pr_comment_md(cmp: Comparison, gate: GateReport, max_examples: int = 10) -> str:
    verdict = "PASS" if gate.passed else "FAIL: quality regression"
    lines = [PR_MARKER, f"### evalkit gate: {verdict}", ""]
    if not cmp.same_dataset:
        lines += [
            f"> Datasets differ (`{cmp.base_dataset}` vs `{cmp.cand_dataset}`); "
            "only shared example ids are compared.",
            "",
        ]
    lines += ["| Rule | Status | Worse by | p | Reason |", "|---|---|---|---|---|"]
    for v in gate.verdicts:
        p = fmt_p(v.p_value)
        lines.append(f"| {v.metric} | {v.status} | {fmt(v.worsening)} | {p} | {v.reason} |")
    lines += ["", comparison_table_md(cmp)]
    gated = {v.metric for v in gate.verdicts}
    flips = [f for f in cmp.regressions if f.metric in gated]
    if flips:
        lines += [
            f"<details><summary>{len(flips)} pass-to-fail flips on gated metrics</summary>",
            "",
            "| Example | Metric |",
            "|---|---|",
        ]
        lines += [f"| {f.example_id} | {f.metric} |" for f in flips[:max_examples]]
        if len(flips) > max_examples:
            lines.append(f"| … {len(flips) - max_examples} more | |")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"
