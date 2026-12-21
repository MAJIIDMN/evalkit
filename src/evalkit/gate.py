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
    n_pairs: int = 0


class GateReport(BaseModel):
    passed: bool
    verdicts: list[RuleVerdict]

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1


def check_rule(rule: GateRule, comparison: Comparison) -> RuleVerdict:
    mc = comparison.metrics.get(rule.metric)
    if mc is None:
        return RuleVerdict(metric=rule.metric, status="fail", reason="metric missing in one run")
    common = {"metric": rule.metric, "n_pairs": mc.n_pairs, "p_value": mc.p_value}
    if mc.n_pairs < rule.min_samples:
        reason = f"only {mc.n_pairs} paired examples (< {rule.min_samples})"
        return RuleVerdict(status="fail", reason=reason, **common)
    worse = mc.worsening or 0.0
    common["worsening"] = worse
    if worse <= rule.max_drop:
        return RuleVerdict(status="pass", reason=f"change within {rule.max_drop:g}", **common)
    if rule.require_significance and (mc.p_value is None or mc.p_value >= rule.alpha):
        reason = f"worse by {worse:.3g} but p={mc.p_value:.3g} >= {rule.alpha:g} (noise)"
        return RuleVerdict(status="pass", reason=reason, **common)
    return RuleVerdict(
        status="fail", reason=f"worse by {worse:.3g} (> {rule.max_drop:g})", **common
    )


def run_gate(comparison: Comparison, config: GateConfig) -> GateReport:
    verdicts = [check_rule(rule, comparison) for rule in config.rules]
    return GateReport(passed=all(v.status == "pass" for v in verdicts), verdicts=verdicts)
