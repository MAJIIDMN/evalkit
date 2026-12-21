"""How far a judge can be trusted: agreement with human labels, and position bias in pairwise verdicts."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from evalkit.core.schemas import RunResult

Label = Literal["pass", "fail"]


class HumanLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: Label
    note: str = ""


class CalibrationReport(BaseModel):
    run_name: str
    metric: str
    threshold: float
    n: int
    unmatched: int
    agreement: float | None
    kappa: float | None
    alpha: float | None
    tpr: float | None
    tnr: float | None
    confusion: dict[str, int]
    disagreements: list[str]


def read_labels(path: str | Path) -> dict[str, Label]:
    """JSONL of {id, label: pass|fail, note?}, keyed by example id."""
    path = Path(path)
    labels: dict[str, Label] = {}
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = HumanLabel.model_validate_json(line)
        except ValidationError as e:
            raise ValueError(f"{path}:{lineno}: {e}") from e
        labels[row.id] = row.label
    return labels


def cohens_kappa(a: list[str], b: list[str]) -> float | None:
    """Agreement beyond chance for two raters; None when chance agreement is total."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[c] * cb[c] for c in ca) / n**2
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def krippendorff_alpha(a: list[str], b: list[str]) -> float | None:
    """Nominal Krippendorff's alpha for two raters with no missing values."""
    totals = Counter(a) + Counter(b)
    pairable = 2 * len(a)
    disagreeing_pairs = 2 * sum(x != y for x, y in zip(a, b, strict=True))
    expected = sum(totals[c] * totals[k] for c in totals for k in totals if c != k)
    if expected == 0:
        return None
    return 1 - (pairable - 1) * disagreeing_pairs / expected


def calibrate(
    run: RunResult, labels: dict[str, Label], metric: str, threshold: float = 0.5
) -> CalibrationReport:
    """Compare a run's judge verdicts (value >= threshold = pass) with human labels by id."""
    if metric not in run.metrics:
        raise ValueError(f"Run {run.name!r} has no metric {metric!r}; has {sorted(run.metrics)}")
    values = run.values(metric)
    ids = [i for i in labels if i in values]
    judge = ["pass" if values[i] >= threshold else "fail" for i in ids]
    human = [labels[i] for i in ids]
    cells = Counter(zip(judge, human, strict=True))
    tp, fp = cells["pass", "pass"], cells["pass", "fail"]
    fn, tn = cells["fail", "pass"], cells["fail", "fail"]
    return CalibrationReport(
        run_name=run.name,
        metric=metric,
        threshold=threshold,
        n=len(ids),
        unmatched=len(labels) - len(ids),
        agreement=(tp + tn) / len(ids) if ids else None,
        kappa=cohens_kappa(judge, human) if ids else None,
        alpha=krippendorff_alpha(judge, human) if ids else None,
        tpr=tp / (tp + fn) if tp + fn else None,
        tnr=tn / (tn + fp) if tn + fp else None,
        confusion={"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        disagreements=[i for i, j, h in zip(ids, judge, human, strict=True) if j != h],
    )


class PairwiseVerdict(BaseModel):
    """One pairwise judgment: which of two responses shown in this order won."""

    model_config = ConfigDict(extra="forbid")

    id: str
    first: str
    second: str
    winner: Literal["first", "second", "tie"]

    @property
    def preferred(self) -> str:
        return {"first": self.first, "second": self.second, "tie": "tie"}[self.winner]


class PositionBiasReport(BaseModel):
    n_pairs: int
    consistency: float | None
    inconsistent: list[str]
    n_decisive: int
    first_slot_rate: float | None
    p_value: float | None


def read_pairwise(path: str | Path) -> list[PairwiseVerdict]:
    path = Path(path)
    rows: list[PairwiseVerdict] = []
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(PairwiseVerdict.model_validate_json(line))
        except ValidationError as e:
            raise ValueError(f"{path}:{lineno}: {e}") from e
    return rows


def position_bias(verdicts: list[PairwiseVerdict]) -> PositionBiasReport:
    """Same pair judged in both orders: does the verdict follow the content or the slot?

    `consistency` is the share of ids whose preferred response survives swapping the order.
    `first_slot_rate` is the share of non-tie verdicts won by whichever response came first,
    with an exact two-sided binomial p-value against 0.5.
    """
    by_id: dict[str, dict[tuple[str, str], str]] = defaultdict(dict)
    for v in verdicts:
        by_id[v.id].setdefault((v.first, v.second), v.preferred)
    pairs: list[tuple[str, bool]] = []
    for id_, orders in by_id.items():
        swapped = next(((a, b) for a, b in orders if (b, a) in orders), None)
        if swapped is not None:
            a, b = swapped
            pairs.append((id_, orders[a, b] == orders[b, a]))
    decisive = [v for v in verdicts if v.winner != "tie"]
    firsts = sum(v.winner == "first" for v in decisive)
    return PositionBiasReport(
        n_pairs=len(pairs),
        consistency=sum(ok for _, ok in pairs) / len(pairs) if pairs else None,
        inconsistent=[id_ for id_, ok in pairs if not ok],
        n_decisive=len(decisive),
        first_slot_rate=firsts / len(decisive) if decisive else None,
        p_value=_binomial_two_sided(firsts, len(decisive)) if decisive else None,
    )


def _binomial_two_sided(k: int, n: int) -> float:
    """Exact two-sided test against p=0.5: total probability of outcomes no likelier than k."""
    probs = [math.comb(n, i) / 2**n for i in range(n + 1)]
    return min(1.0, sum(p for p in probs if p <= probs[k] * (1 + 1e-9)))
