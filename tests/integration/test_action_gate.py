"""scripts/action_gate.sh (the body of action.yml) against a throwaway git repo."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVALKIT = Path(sys.executable).parent / "evalkit"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

CONFIG = """
name: app
dataset: {impl: jsonl, path: data.jsonl}
target: {impl: python, path: "app.bot:answer"}
scorers: [{impl: exact}]
cache: {impl: json_dir, path: .cache}
"""
GATE = "rules: [{metric: exact, max_drop: 0.05, min_samples: 10}]\n"
GOOD = "def answer(q):\n    return 'yes'\n"
BAD = "def answer(q):\n    return 'yes' if q.endswith(('0', '1', '2')) else 'no'\n"


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def commit(repo, message):
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qam", message)


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "app"
    (repo / "src" / "app").mkdir(parents=True)
    (repo / "src" / "app" / "__init__.py").write_text("")
    (repo / "src" / "app" / "bot.py").write_text(GOOD)
    rows = "".join(f'{{"id": "q{i}", "input": "q{i}", "expected": "yes"}}\n' for i in range(30))
    (repo / "data.jsonl").write_text(rows)
    (repo / "eval.yaml").write_text(CONFIG)
    (repo / "gate.yaml").write_text(GATE)
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", ".")
    commit(repo, "base")
    return repo


def gate(repo, **extra_env):
    env = {
        **os.environ,
        "BASE_REF": "main",
        "EVAL_CONFIG": "eval.yaml",
        "GATE_CONFIG": "gate.yaml",
        "EVALKIT": str(EVALKIT),
    }
    env.pop("GITHUB_OUTPUT", None)
    env.update(extra_env)
    return subprocess.run(
        [str(ROOT / "scripts" / "action_gate.sh")],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_unchanged_code_passes(repo):
    result = gate(repo)
    assert result.returncode == 0, result.stderr
    assert "evalkit gate: pass" in result.stdout


def test_a_regression_in_the_working_tree_fails_and_base_uses_its_own_code(repo):
    (repo / "src" / "app" / "bot.py").write_text(BAD)
    result = gate(repo)
    assert result.returncode == 1, result.stderr
    comment = (repo / ".evalkit-gate" / "comment.md").read_text()
    assert "evalkit gate: FAIL" in comment
    # The base run imported the committed bot, not the edited one in the working tree.
    assert "| exact | 1.000 [1.000, 1.000] |" in comment
    worktrees = subprocess.run(
        ["git", "worktree", "list"], cwd=repo, capture_output=True, text=True
    ).stdout
    assert worktrees.count("\n") == 1  # the base worktree was removed


def test_github_outputs_are_written_and_failure_can_be_deferred(repo, tmp_path):
    (repo / "src" / "app" / "bot.py").write_text(BAD)
    outputs = tmp_path / "github_output"
    result = gate(repo, GITHUB_OUTPUT=str(outputs), FAIL_ON_REGRESSION="false")
    assert result.returncode == 0, result.stderr
    lines = outputs.read_text().splitlines()
    assert "status=fail" in lines and "exit-code=1" in lines


def test_gate_rules_come_from_the_base_commit(repo):
    (repo / "src" / "app" / "bot.py").write_text(BAD)
    (repo / "gate.yaml").write_text("rules: [{metric: exact, max_drop: 1.0, min_samples: 10}]\n")
    assert gate(repo).returncode == 1  # the loosened rules in the PR are ignored


def test_configs_without_a_cache_work(repo):
    (repo / "eval.yaml").write_text(CONFIG.replace("cache: {impl: json_dir, path: .cache}\n", ""))
    commit(repo, "no cache")
    result = gate(repo)
    assert result.returncode == 0, result.stderr


def test_action_finds_its_comment_by_the_marker_the_report_writes():
    from evalkit.report import PR_MARKER

    assert f'startswith("{PR_MARKER}")' in (ROOT / "action.yml").read_text()
