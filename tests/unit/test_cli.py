from pathlib import Path

from typer.testing import CliRunner

from evalkit.cli import app
from evalkit.core.registry import JUDGES
from evalkit.core.schemas import Score

runner = CliRunner()


def test_stages_lists_every_stage_kind():
    result = runner.invoke(app, ["stages"])
    assert result.exit_code == 0, result.output
    for kind in ("dataset:", "target:", "scorer:", "judge:", "cache:"):
        assert kind in result.output


def test_gate_exits_2_when_its_inputs_cannot_be_read(tmp_path):
    # 1 means "regression"; a missing run or a broken rules file must not look like one.
    result = runner.invoke(
        app, ["gate", str(tmp_path / "nope"), str(tmp_path / "nope"), "-c", "configs/gate.yaml"]
    )
    assert result.exit_code == 2
    assert "cannot gate" in result.output


@JUDGES.register("test_unreachable")
class UnreachableJudge:
    """Fails every verdict, like an LLM judge whose endpoint rejects the key."""

    name = "judge"
    higher_is_better = True

    def __init__(self, params):
        pass

    def score(self, example, output):
        return Score(metric=self.name, value=None, detail="judge error: 401 Unauthorized")


def test_run_reports_judge_errors(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "extends: "
        + str(Path("configs/toy.yaml").resolve())
        + "\nname: j\njudge: {impl: test_unreachable}\ncache: {impl: none}\n"
    )
    result = runner.invoke(app, ["run", "-c", str(cfg), "--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "48 judge errors" in result.output
