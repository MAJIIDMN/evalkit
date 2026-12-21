# GitHub Actions example

[`evalkit-gate.yml`](evalkit-gate.yml) uses the composite action in this repository's
[`action.yml`](../../action.yml). On each PR it evaluates the base commit and the PR head with
the same config, runs `evalkit gate` on the pair, posts the Markdown table as one PR comment
(updated on later pushes), and fails the check when a gated metric regresses.

To adopt it:

1. Add evalkit to the project (`uv add "evalkit[llm] @ git+https://github.com/MAJIIDMN/evalkit@v0.1.0"`).
2. Write `configs/eval.yaml` (a run config, see `configs/toy.yaml`) and `configs/gate.yaml`.
3. Add `OPENAI_API_KEY` (or the variable your config's `api_key_env` names) as a repository secret.
4. Copy the workflow to `.github/workflows/evalkit-gate.yml` and adjust `paths:`.

## Action inputs

| Input | Default | Meaning |
|---|---|---|
| `config` | required | Run config, relative to the repository root |
| `gate-config` | required | Gate rules |
| `base-ref` | PR base commit | Commit to compare against |
| `working-directory` | `.` | Project directory inside the checkout |
| `install` | `uv sync --frozen` | Installs the project, with evalkit, into `.venv` |
| `import-dirs` | `src .` | Put first on `PYTHONPATH` for each side, so the base run imports the base code |
| `comment` | `true` | Post or update the PR comment |
| `fail-on-regression` | `true` | Fail the job when the gate fails |

Outputs: `status` (`pass` or `fail`) and `comment-path`.

## How it runs

The action calls [`scripts/action_gate.sh`](../../scripts/action_gate.sh), which also runs
locally from a project checkout:

```bash
BASE_REF=main EVAL_CONFIG=configs/eval.yaml GATE_CONFIG=configs/gate.yaml \
  path/to/evalkit/scripts/action_gate.sh
```

It checks out `BASE_REF` into a git worktree under `.evalkit-gate/`, runs the config there and in
the current checkout, and gates the pair. Each side has its own cache under
`.evalkit-gate/cache/`: the cache key covers the config and the input, not your code, so a shared
cache would replay the base outputs for a PR that only changed code.

The repository is private: a workflow in another repository can use the action only if that
repository may access this one (Settings → Actions → Access).
