"""Markdown renderers: run summary, comparison table, PR comment, trend, judge calibration."""

from __future__ import annotations

from evalkit.calibrate import CalibrationReport, PositionBiasReport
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


def chronological(runs: list[RunResult]) -> list[RunResult]:
    return sorted(runs, key=lambda r: r.created_at)


def trend_metrics(runs: list[RunResult]) -> list[str]:
    """Every metric seen in any run, in first-seen order."""
    return list(dict.fromkeys(m for r in chronological(runs) for m in r.metrics))


def trend_md(runs: list[RunResult]) -> str:
    """One row per run, oldest first, one column per metric mean."""
    metrics = trend_metrics(runs)
    lines = [
        "| Run | Created | " + " | ".join(metrics) + " |",
        "|---|---" + "|---" * len(metrics) + "|",
    ]
    for r in chronological(runs):
        cells = [fmt(r.metrics[m].mean) if m in r.metrics else "—" for m in metrics]
        lines.append(f"| {r.name} | {r.created_at} | " + " | ".join(cells) + " |")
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
    lines += ["| Rule | Status | Worse by | p | Adjusted p | Reason |", "|---|---|---|---|---|---|"]
    for v in gate.verdicts:
        p, adj = fmt_p(v.p_value), fmt_p(v.p_adjusted)
        lines.append(f"| {v.metric} | {v.status} | {fmt(v.worsening)} | {p} | {adj} | {v.reason} |")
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


def calibration_md(rep: CalibrationReport, max_examples: int = 10) -> str:
    c = rep.confusion
    lines = [
        f"## Judge calibration: `{rep.metric}` in run `{rep.run_name}`",
        "",
        f"{rep.n} examples with both a judge verdict (pass = value >= {rep.threshold:g}) "
        f"and a human label; {rep.unmatched} labels unmatched.",
        "",
        "| Statistic | Value |",
        "|---|---|",
        f"| Raw agreement | {fmt(rep.agreement)} |",
        f"| Cohen's kappa | {fmt(rep.kappa)} |",
        f"| Krippendorff's alpha (nominal) | {fmt(rep.alpha)} |",
        f"| TPR (judge passes what humans pass) | {fmt(rep.tpr)} |",
        f"| TNR (judge fails what humans fail) | {fmt(rep.tnr)} |",
        "",
        "| | Human pass | Human fail |",
        "|---|---|---|",
        f"| Judge pass | {c['tp']} | {c['fp']} |",
        f"| Judge fail | {c['fn']} | {c['tn']} |",
    ]
    if rep.disagreements:
        shown = ", ".join(rep.disagreements[:max_examples])
        more = len(rep.disagreements) - max_examples
        lines += ["", f"Disagreements: {shown}" + (f" (+{more} more)" if more > 0 else "")]
    return "\n".join(lines) + "\n"


def position_bias_md(rep: PositionBiasReport, max_examples: int = 10) -> str:
    lines = [
        "## Pairwise judge position bias",
        "",
        f"{rep.n_pairs} pairs judged in both orders; {rep.n_decisive} non-tie verdicts.",
        "",
        "| Statistic | Value |",
        "|---|---|",
        f"| Order consistency | {fmt(rep.consistency)} |",
        f"| First-slot win rate | {fmt(rep.first_slot_rate)} |",
        f"| p (first-slot rate = 0.5) | {fmt_p(rep.p_value)} |",
    ]
    if rep.inconsistent:
        shown = ", ".join(rep.inconsistent[:max_examples])
        more = len(rep.inconsistent) - max_examples
        lines += [
            "",
            f"Verdict flips with order: {shown}" + (f" (+{more} more)" if more > 0 else ""),
        ]
    return "\n".join(lines) + "\n"
