import json

import pytest
from typer.testing import CliRunner

from evalkit.calibrate import calibrate, cohens_kappa, krippendorff_alpha, read_labels
from evalkit.cli import app
from tests.unit.runs import make_run


def test_kappa_and_alpha_match_a_worked_example():
    # Worked by hand: observed agreement 3/4, chance agreement 1/2 -> kappa 0.5;
    # coincidence counts o(1,0)=o(0,1)=1, n1=3, n0=5, N=8 -> alpha = 1 - 7*2/30.
    judge = ["pass", "pass", "fail", "fail"]
    human = ["pass", "fail", "fail", "fail"]
    assert cohens_kappa(judge, human) == pytest.approx(0.5)
    assert krippendorff_alpha(judge, human) == pytest.approx(1 - 14 / 30)


def test_perfect_agreement_scores_one_and_a_single_category_is_undefined():
    assert cohens_kappa(["pass", "fail"], ["pass", "fail"]) == pytest.approx(1.0)
    assert krippendorff_alpha(["pass", "fail"], ["pass", "fail"]) == pytest.approx(1.0)
    assert cohens_kappa(["pass", "pass"], ["pass", "pass"]) is None
    assert krippendorff_alpha(["pass", "pass"], ["pass", "pass"]) is None


def test_calibrate_thresholds_the_judge_and_pairs_with_labels_by_id():
    run = make_run("r", {"judge": [0.9, 0.6, 0.2, 0.1, None]})
    labels = {"e0": "pass", "e1": "fail", "e2": "fail", "e3": "pass", "e4": "pass", "zz": "pass"}
    rep = calibrate(run, labels, metric="judge", threshold=0.5)
    assert rep.n == 4
    assert rep.unmatched == 2  # e4 has no judge value, zz is not in the run
    assert rep.confusion == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert rep.tpr == pytest.approx(0.5)
    assert rep.tnr == pytest.approx(0.5)
    assert rep.agreement == pytest.approx(0.5)
    assert rep.disagreements == ["e1", "e3"]


def test_calibrate_rejects_an_unknown_metric():
    run = make_run("r", {"judge": [1.0]})
    with pytest.raises(ValueError, match="no metric 'other'"):
        calibrate(run, {"e0": "pass"}, metric="other")


def test_read_labels_validates_each_line(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text('{"id": "a", "label": "pass"}\n{"id": "b", "label": "maybe"}\n')
    with pytest.raises(ValueError, match=r"labels.jsonl:2"):
        read_labels(path)


def test_calibrate_command_prints_the_agreement_table(tmp_path):
    run = make_run("r", {"judge": [1.0, 0.0, 1.0, 0.0]})
    (tmp_path / "results.json").write_text(run.model_dump_json())
    labels = tmp_path / "labels.jsonl"
    rows = [("e0", "pass"), ("e1", "fail"), ("e2", "pass"), ("e3", "pass")]
    labels.write_text("".join(json.dumps({"id": i, "label": lab}) + "\n" for i, lab in rows))
    result = CliRunner().invoke(
        app, ["calibrate", str(tmp_path), "--labels", str(labels), "--metric", "judge"]
    )
    assert result.exit_code == 0, result.output
    assert "| Cohen's kappa | 0.500 |" in result.output
    assert "| TPR (judge passes what humans pass) | 0.667 |" in result.output
