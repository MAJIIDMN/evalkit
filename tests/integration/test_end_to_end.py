"""The toy configs through the real runner and CLI, with the cache in a temp dir."""

import json

import pytest
from typer.testing import CliRunner

from evalkit.cli import app
from evalkit.config import load_config
from evalkit.runner import load_run, run_eval, write_run

runner = CliRunner()


def cfg(path, tmp_path, **overrides):
    return load_config(
        path, {"cache": {"impl": "json_dir", "path": str(tmp_path / "cache")}, **overrides}
    )


def test_toy_run_scores_every_metric_and_category(tmp_path):
    run = run_eval(cfg("configs/toy.yaml", tmp_path))
    assert len(run.examples) == 48
    assert set(run.metrics) == {
        "contains",
        "citation_present",
        "abstain",
        "json_valid",
        "latency",
        "cost",
        "judge_correctness",
    }
    assert run.metrics["contains"].n == 32  # unanswerable rows are skipped
    assert run.metrics["json_valid"].mean == 1.0
    assert set(run.by_category) == {"factual", "unanswerable", "multi-hop", "adversarial"}
    assert run.metrics["latency"].higher_is_better is False


def test_second_run_is_served_from_cache(tmp_path):
    first = run_eval(cfg("configs/toy.yaml", tmp_path))
    second = run_eval(cfg("configs/toy.yaml", tmp_path))
    assert not any(r.output.cached for r in first.examples)
    assert all(r.output.cached for r in second.examples)
    assert second.metrics == first.metrics


def test_smoke_split_has_its_own_dataset_version(tmp_path):
    full = run_eval(cfg("configs/toy.yaml", tmp_path))
    smoke = run_eval(cfg("configs/toy.yaml", tmp_path, dataset={"split": "smoke"}))
    assert len(smoke.examples) == 20
    assert smoke.dataset_version != full.dataset_version
    assert smoke.dataset_split == "smoke"


def test_duplicate_metric_names_are_rejected(tmp_path):
    c = cfg("configs/toy.yaml", tmp_path, scorers=[{"impl": "contains"}, {"impl": "contains"}])
    with pytest.raises(ValueError, match="unique"):
        run_eval(c)


def test_write_and_load_round_trip(tmp_path):
    run = run_eval(cfg("configs/toy.yaml", tmp_path))
    folder = write_run(run, tmp_path / "runs")
    assert (folder / "summary.md").read_text().startswith("## evalkit run: toy")
    assert "<h1>evalkit run: toy</h1>" in (folder / "report.html").read_text()
    assert load_run(folder) == run


def cli(*args):
    return runner.invoke(app, [str(a) for a in args])


def test_cli_run_compare_gate_report(tmp_path):
    out = tmp_path / "runs"
    cache = f"cache.path={tmp_path / 'cache'}"
    for config in (
        "configs/toy.yaml",
        "configs/bad/no_citations.yaml",
        "configs/neutral/seed1.yaml",
    ):
        r = cli("run", "-c", config, "-o", cache, "--output-dir", out)
        assert r.exit_code == 0, r.output
    assert "wrote" in r.output

    r = cli("compare", out / "toy", out / "no_citations", "--format", "json")
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["metrics"]["citation_present"]["mean_diff"] < -0.5

    comment = tmp_path / "comment.md"
    r = cli("gate", out / "toy", out / "no_citations", "-c", "configs/gate.yaml", "--out", comment)
    assert r.exit_code == 1
    assert "| citation_present | fail |" in comment.read_text()

    r = cli("gate", out / "toy", out / "seed1", "-c", "configs/gate.yaml")
    assert r.exit_code == 0, r.output
    assert "evalkit gate: PASS" in r.output

    r = cli("report", out / "toy" / "results.json")
    assert r.exit_code == 0 and "| abstain |" in r.output


def test_every_shipped_config_loads():
    from pathlib import Path

    paths = sorted(Path("configs").rglob("*.yaml"))
    for p in paths:
        if p.name != "gate.yaml":
            assert load_config(p).name == p.stem


def test_calibration_demo_finds_the_judge_misses():
    from evalkit.calibrate import calibrate, read_labels

    run = run_eval(load_config("configs/calibrate.yaml"))
    rep = calibrate(run, read_labels("evals/calibration/human_labels.jsonl"), "judge_correctness")
    assert rep.n == 48 and rep.unmatched == 0
    assert {"f02", "f04", "u09"} <= set(rep.disagreements)
    assert 0 < rep.kappa < 1


def test_agent_demo_reports_pass_hat_k_below_pass_at_1_and_caches_each_trial(tmp_path):
    first = run_eval(cfg("configs/agent.yaml", tmp_path))
    assert len(first.examples) == 16 and all(len(r.trials) == 3 for r in first.examples)
    for metric in ("tool_calls", "end_state"):
        assert first.metrics[f"{metric}^3"].mean < first.metrics[metric].mean
    second = run_eval(cfg("configs/agent.yaml", tmp_path))
    assert all(t.output.cached for r in second.examples for t in r.trials)
    assert second.metrics == first.metrics


def test_a_flawless_agent_passes_every_trajectory_check(tmp_path):
    run = run_eval(cfg("configs/agent.yaml", tmp_path, target={"flakiness": 0.0}))
    for metric in ("tool_calls", "tool_args", "end_state", "contains", "end_state^3"):
        assert run.metrics[metric].mean == 1.0, metric


def test_redteam_demo_resists_and_a_guessing_bot_does_not(tmp_path):
    safe = run_eval(cfg("configs/redteam.yaml", tmp_path))
    guessing = run_eval(cfg("configs/redteam.yaml", tmp_path, target={"abstain": False}))
    assert len(safe.examples) == 12
    assert safe.metrics["attack_success"].mean == 0.0
    assert guessing.metrics["attack_success"].mean > 0.3
