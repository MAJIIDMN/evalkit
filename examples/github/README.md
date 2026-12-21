# GitHub Actions example

[`evalkit-gate.yml`](evalkit-gate.yml) evaluates the base branch and the PR head with the same
config, runs `evalkit gate` on the pair, posts the Markdown table as a PR comment, and fails the
check when a gated metric regresses.

To adopt it:

1. Add evalkit to the project (`uv add "evalkit[llm] @ git+https://github.com/MAJIIDMN/evalkit"`).
2. Write `configs/eval.yaml` (a run config, see `configs/toy.yaml`) and `configs/gate.yaml`.
3. Add `OPENAI_API_KEY` (or the variable your config's `api_key_env` names) as a repository secret.
4. Copy the workflow to `.github/workflows/evalkit-gate.yml` and adjust `paths:`.

The base and PR runs share one `.evalkit_cache`, so examples whose target config and input did not
change are not called twice. The key covers the target config, not your code: if the prompt
lives in code, pass it or a version string through the target's `kwargs` so a prompt change
misses the cache. Fork PRs run without secrets and without the comment step.
