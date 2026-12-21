# Architecture

evalkit is a pipeline of stages. Each stage is a `typing.Protocol` in
[`core/stages.py`](../src/evalkit/core/stages.py). Implementations register under a name in a
registry ([`core/registry.py`](../src/evalkit/core/registry.py)), and a YAML config picks them by
name. The runner never branches on implementation names.

```mermaid
flowchart TB
    subgraph run ["evalkit run (one config)"]
        DS[Dataset.load] --> EX{for each example}
        EX --> TR{for each trial 0..k-1}
        TR --> CK{cache hit?}
        CK -- yes --> OUT[TargetOutput<br/>+ trajectory]
        CK -- no --> TG[Target.run] --> OUT
        OUT --> SC[Scorer.score x N]
        OUT --> JG[Judge.score, cached]
        SC --> AG[per example: trial means,<br/>metric^k when k > 1]
        JG --> AG
        AG --> SM[summarize: mean + bootstrap CI,<br/>overall and per category]
        SM --> RJ[results.json + summary.md + report.html]
    end
    RJ --> CMP[compare_runs: pair by id,<br/>paired bootstrap + permutation test]
    RB[baseline results.json] --> CMP
    CMP --> GT[run_gate: rules,<br/>Holm-adjusted p] --> PR[pr_comment_md + exit code]
    RJ --> CAL[calibrate: judge vs human labels]
    RJ --> TRD[trend: several runs]
```

## Contracts

| Stage | Protocol | Input -> output |
|---|---|---|
| dataset | `Dataset` | `load() -> list[Example]`, `version() -> str` (content hash of the loaded rows), `split` |
| target | `Target` | `run(Example) -> TargetOutput` (`output`, `trajectory`, `latency_ms`, `cost_usd`, `error`) |
| scorer | `Scorer` | `score(Example, TargetOutput) -> Score` (`value`, or `None` for n/a) plus `name`, `higher_is_better` |
| judge | `Judge` | same as a scorer; the runner caches its verdicts because it may call an LLM. An optional `fingerprint` (the LLM judge hashes its rubric) joins the cache key |
| cache | `Cache` | `get(key) -> dict | None`, `set(key, dict)` |

`results.json` (a `RunResult`) is the only thing `compare`, `gate`, `report`, `trend` and
`calibrate` read, so a run made on one machine can be gated on another.

A trajectory (`core/schemas.py`) is a list of `ToolCall(name, args, result)` and a
`final_state` dict. Trajectory scorers read their expectations from the example's metadata
(`required_tools`, `forbidden_tools`, `expected_calls`, `expected_state`) and skip rows that set
none, so QA rows and agent tasks can share one dataset.

## Decisions

- **Own harness instead of wrapping promptfoo, Inspect AI or DeepEval.** The kit has to run
  offline on a small CPU box, match the Protocol + registry shape of the other kits, and treat
  paired statistics and gating as first-class. `evalkit export` writes datasets in the
  Inspect AI and promptfoo formats for teams that also use those tools.
- **Paired comparison.** Both runs score the same example ids, so per-question difficulty
  cancels out. The p-value comes from a sign-flip permutation test on the per-example
  differences. Its only assumption is that, under no change, each difference is equally likely
  to be positive or negative. That holds for 0/1 metrics, where a t-test does not fit well.
- **Gate rule = threshold AND significance.** A rule fails only when the candidate is worse by
  more than `max_drop` and p < `alpha` (unless `require_significance: false`). Too few paired
  examples or a missing metric fails the rule, so a broken eval cannot pass silently. Exit code
  1 means a regression; 2 means the inputs could not be read.
- **Holm correction by default.** The p-values of all significance rules are adjusted as one
  family (`correction: holm | bonferroni | none`). Six rules at alpha 0.05 each would otherwise
  fail neutral PRs by noise far more often than 5%.
- **pass^k from repeated trials.** With `trials: k`, each example runs k times, each trial under
  its own cache key, and the target sees `metadata.trial`. Per-example scores are trial means
  (pass@1). Each higher-is-better 0/1 metric gains a `<metric>^k` twin that is 1 only when
  every trial passed. Both are ordinary metrics, so compare and gate handle them unchanged.
- **Stdlib statistics, fixed seeds.** No numpy or scipy; bootstrap and permutations use
  `random.Random(seed)`, so the same inputs give the same verdict on every CI re-run. Kappa,
  Krippendorff's alpha and the exact binomial test in `calibrate.py` are stdlib too.
- **JSON-file cache.** One file per key, written atomically, easy to inspect or commit. Keys
  hash the stage config plus the example input, not your code; the GitHub action therefore
  keeps the base and head caches in their own checkouts.
- **Errors are scores.** A target exception becomes `TargetOutput.error`, and the run continues.
  Scorers give it the worst value in their direction (0 for quality, 1 for `attack_success`).
  Errors are not cached. An LLM judge reply that cannot be parsed is `None` (n/a), not 0, so a
  flaky judge does not look like a regression of the target; `evalkit run` counts these judge
  errors.
- **Optional heavy dependencies stay optional.** The `llm` extra (httpx) backs the HTTP target
  and the LLM judge. The `hf` extra (datasets, with pyarrow and pandas) backs the Hugging Face
  loader. CI installs only `llm`; the hf loader is tested against a stand-in module.

## The GitHub action

[`action.yml`](../action.yml) is a composite action around
[`scripts/action_gate.sh`](../scripts/action_gate.sh):

1. Install the consumer project (which depends on evalkit) into `.venv`.
2. Check out the PR base into a git worktree. Run the config there with the worktree's `src/`
   first on `PYTHONPATH`, so it imports the base code rather than the head's editable install.
3. Run the same config in the head checkout.
4. Gate the pair with the rules file from the base commit, so a PR cannot loosen its own gate.
5. On same-repository PRs, update the comment that starts with `<!-- evalkit-gate -->`, or
   create it.
6. Fail the job on a regression.

The script runs locally the same way and is tested against a throwaway git repository in
`tests/integration/test_action_gate.py`.

## Extension points

- New implementation: register a class with `@SCORERS.register("name", ParamsModel)` (or
  `TARGETS`, `JUDGES`, `DATASETS`, `CACHES`) in your own module, and list the module under
  `plugins:` in the config.
- New metric direction: set `higher_is_better = False` on the scorer; compare and gate follow it.
- New agent checks: subclass `TrajectoryScorer` in
  [`scorers/trajectory.py`](../src/evalkit/scorers/trajectory.py), set the metadata `keys` it
  reads, and implement `_check(metadata, trajectory)`.
- Different statistics: `stats:` in the run config sets the CI level, resample counts and seed;
  the gate config has its own `stats:` block for the paired test.
