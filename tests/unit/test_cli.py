from typer.testing import CliRunner

from evalkit.cli import app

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
