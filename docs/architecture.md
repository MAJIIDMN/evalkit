# Architecture

evalkit is a pipeline of stages. Each stage is a `typing.Protocol` in
[`core/stages.py`](../src/evalkit/core/stages.py); implementations register under a name in a
registry ([`core/registry.py`](../src/evalkit/core/registry.py)) and a YAML config picks them by
name. The runner never branches on implementation names.

```mermaid
flowchart TB
    subgraph run ["evalkit run (one config)"]
        DS[Dataset.load] --> EX{for each example}
        EX --> CK{cache hit?}
        CK -- yes --> OUT[TargetOutput]
        CK -- no --> TG[Target.run] --> OUT
        OUT --> SC[Scorer.score x N]
        OUT --> JG[Judge.score, cached]
        SC --> AG[summarize: mean + bootstrap CI,<br/>overall and per category]
        JG --> AG
        AG --> RJ[results.json + summary.md]
    end
    RJ --> CMP[compare_runs: pair by id,<br/>paired bootstrap + permutation test]
    RB[baseline results.json] --> CMP
    CMP --> GT[run_gate: rules] --> PR[pr_comment_md + exit code]
```

## Contracts

| Stage | Protocol | Input -> output |
|---|---|---|
| dataset | `Dataset` | `load() -> list[Example]`, `version() -> str` (content hash of the loaded rows) |
| target | `Target` | `run(Example) -> TargetOutput` (`output`, `latency_ms`, `cost_usd`, `error`) |
| scorer | `Scorer` | `score(Example, TargetOutput) -> Score` (`value` or `None` for n/a) plus `name`, `higher_is_better` |
| judge | `Judge` | same as a scorer; the runner caches its verdicts because it may call an LLM |
| cache | `Cache` | `get(key) -> dict | None`, `set(key, dict)` |

`results.json` (a `RunResult`) is the only thing `compare`, `gate` and `report` read, so a run
made on one machine can be gated on another.

## Decisions

- **Own harness instead of wrapping promptfoo, Inspect AI or DeepEval.** The kit has to run
  offline on a small CPU box, match the Protocol + registry shape of the other kits, and treat
  paired statistics and gating as first-class. Exporting to those tools is on the roadmap.
- **Paired comparison.** Both runs score the same example ids, so per-question difficulty
  cancels out. The p-value comes from a sign-flip permutation test on the per-example
  differences: it assumes only that, under no change, each difference is equally likely to be
  positive or negative, which holds for 0/1 metrics where a t-test does not fit well.
- **Gate rule = threshold AND significance.** A rule fails only when the candidate is worse by
  more than `max_drop` and p < `alpha` (unless `require_significance: false`). Too few paired
  examples or a missing metric fails the rule, so a broken eval cannot pass silently.
- **Stdlib statistics, fixed seeds.** No numpy or scipy; bootstrap and permutations use
  `random.Random(seed)`, so the same inputs give the same verdict on every CI re-run.
- **JSON-file cache.** One file per key, written atomically. It is easy to inspect, to restore
  with `actions/cache`, or to commit. Keys hash the stage config plus the example input.
- **Errors are scores.** A target exception becomes `TargetOutput.error`; quality scorers give
  it 0 and the run continues. Errors are not cached. An LLM judge reply that cannot be parsed is
  `None` (n/a), not 0, so a flaky judge does not look like a regression of the target.

## Extension points

- New implementation: register a class with `@SCORERS.register("name", ParamsModel)` (or
  `TARGETS`, `JUDGES`, `DATASETS`, `CACHES`) in your own module and list the module under
  `plugins:` in the config.
- New metric direction: set `higher_is_better = False` on the scorer; compare and gate follow it.
- Different statistics: `stats:` in the run config sets the CI level, resample counts and seed;
  the gate config has its own `stats:` block for the paired test.
