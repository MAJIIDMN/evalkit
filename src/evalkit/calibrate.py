"""How far a judge can be trusted: agreement between its verdicts and human labels."""

from __future__ import annotations

from collections import Counter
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
