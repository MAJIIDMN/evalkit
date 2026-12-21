"""Turn a comparison into pass/fail per rule and an exit code."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from evalkit.compare import Comparison
from evalkit.config import GateConfig, GateRule


class RuleVerdict(BaseModel):
    metric: str
    status: Literal["pass", "fail"]
    reason: str
    worsening: float | None = None
    p_value: float | None = None
    p_adjusted: float | None = None
    n_pairs: int = 0


class GateReport(BaseModel):
    passed: bool
    verdicts: list[RuleVerdict]

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1


def adjust_p_values(p_values: list[float], method: str) -> list[float]:
    """Bonferroni or Holm step-down adjusted p-values, in input order."""
    m = len(p_values)
    if method == "none" or m == 0:
        return list(p_values)
    if method == "bonferroni":
        return [min(1.0, p * m) for p in p_values]
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda i: p_values[i])):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def check_rule(
    rule: GateRule, comparison: Comparison, p_adjusted: float | None = None
) -> RuleVerdict:
    mc = comparison.metrics.get(rule.metric)
    if mc is None:
        return RuleVerdict(metric=rule.metric, status="fail", reason="metric missing in one run")
    p = mc.p_value if p_adjusted is None else p_adjusted
    common = {
        "metric": rule.metric,
        "n_pairs": mc.n_pairs,
        "p_value": mc.p_value,
        "p_adjusted": p_adjusted,
    }
    if mc.n_pairs < rule.min_samples:
        reason = f"only {mc.n_pairs} paired examples (< {rule.min_samples})"
        return RuleVerdict(status="fail", reason=reason, **common)
    worse = mc.worsening or 0.0
    common["worsening"] = worse
    if worse <= rule.max_drop:
        return RuleVerdict(status="pass", reason=f"change within {rule.max_drop:g}", **common)
    if rule.require_significance and (p is None or p >= rule.alpha):
        label = "adjusted p" if p_adjusted is not None else "p"
        reason = f"worse by {worse:.3g} but {label}={p:.3g} >= {rule.alpha:g} (noise)"
        return RuleVerdict(status="pass", reason=reason, **common)
    return RuleVerdict(
        status="fail", reason=f"worse by {worse:.3g} (> {rule.max_drop:g})", **common
    )


def run_gate(comparison: Comparison, config: GateConfig) -> GateReport:
    """Check every rule; p-values of the rules that test significance are adjusted as a family."""
    family = [
        i
        for i, rule in enumerate(config.rules)
        if rule.require_significance
        and rule.metric in comparison.metrics
        and comparison.metrics[rule.metric].p_value is not None
    ]
    raw = [comparison.metrics[config.rules[i].metric].p_value for i in family]
    adjusted: dict[int, float] = {}
    if config.correction != "none":
        adjusted = dict(zip(family, adjust_p_values(raw, config.correction), strict=True))
    verdicts = [
        check_rule(rule, comparison, adjusted.get(i)) for i, rule in enumerate(config.rules)
    ]
    return GateReport(passed=all(v.status == "pass" for v in verdicts), verdicts=verdicts)
