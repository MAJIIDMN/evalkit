# evalkit

Run an LLM app over a versioned dataset, compare it to a baseline with confidence intervals, and fail the PR on a real regression.

[![ci](https://github.com/MAJIIDMN/evalkit/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/evalkit/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

This is the PR comment `evalkit gate` wrote for a candidate that cuts answers at 30 characters (trimmed, from `make demo-gate`):

```markdown
### evalkit gate: FAIL: quality regression

| Rule | Status | Worse by | p | Reason |
|---|---|---|---|---|
| contains | fail | 0.875 | <0.001 | worse by 0.875 (> 0.05) |
| citation_present | pass | 0.000 | 1.000 | change within 0.05 |
| judge_correctness | fail | 0.573 | <0.001 | worse by 0.573 (> 0.05) |

| Metric | Baseline `toy` | Candidate `truncated` | Δ [95% CI] | p | n |
|---|---|---|---|---|---|
| contains | 0.906 [0.781, 1.000] | 0.031 [0.000, 0.094] | -0.875 [-0.969, -0.750] | <0.001 | 32 |
| judge_correctness | 0.917 [0.833, 0.979] | 0.344 [0.208, 0.479] | -0.573 [-0.708, -0.438] | <0.001 | 48 |
```

## Why

Prompts, models and retrieval settings change every week, and a change that reads fine in three
manual tries can still break a fifth of the answers. A single eval score does not settle it
either: on 40 questions, two runs of the same system can differ by several points. evalkit pairs
the baseline and the candidate example by example, runs a permutation test on the differences,
and fails the check only when a metric is worse by more than your threshold *and* the drop is
unlikely to be noise.

It is a small Python harness with swappable stages, in the same shape as the other kits
([ragkit](https://github.com/MAJIIDMN/ragkit), researchkit, mcpkit), so any of them can be gated
by it. The baseline runs offline with no API key and no GPU.

## Results on the toy set

Smoke test on the bundled toy data, not a benchmark. `make demo-gate` gates five deliberately
degraded candidates and three neutral ones (same system, different noise seed) against the
baseline in `configs/toy.yaml`:

| Candidate | Kind | Gate | Failed rules |
|---|---|---|---|
| answers_unanswerable | bad | FAIL | abstain, judge_correctness |
| broken_json | bad | FAIL | json_valid |
| no_citations | bad | FAIL | citation_present |
| truncated | bad | FAIL | contains, judge_correctness |
| wrong_facts | bad | FAIL | contains, citation_present, judge_correctness |
| seed1 | neutral | pass | none |
| seed2 | neutral | pass | none |
| seed3 | neutral | pass | none |

Regressions caught: **5/5**. False alarms: **0/3**. The whole demo (9 runs, 8 gates) took 5.2 s
on a 2 vCPU VPS; `make test` (72 tests) took 1.8 s. Neutral seed2 shows why the significance
test matters: its `contains` score is 0.062 lower than the baseline, above the 0.05 threshold,
but the paired test gives p = 0.625, so the gate passes it as noise.

## How it works

```mermaid
flowchart LR
    D[dataset<br/>jsonl + content hash] --> T[target<br/>python / recorded / http / toy_bot]
    T <--> C[(cache<br/>json files)]
    T --> S[scorers<br/>exact, contains, regex,<br/>json_schema, citation,<br/>abstain, latency, cost]
    T --> J[judge<br/>heuristic / llm rubric]
    S --> R[results.json<br/>means + bootstrap CIs]
    J --> R
    R --> P[compare<br/>paired by id,<br/>permutation test]
    B[baseline results.json] --> P
    P --> G[gate rules] --> O[PR comment + exit code]
```

- **dataset** loads rows (`id`, `input`, `expected`, `category`, `tags`, `metadata`) and hashes
  them, so every result names the exact data it used. `split: smoke` keeps rows tagged `smoke`.
- **target** is the system under test. `expected: null` marks a question the target should
  decline.
- **cache** stores target outputs and judge verdicts under a hash of the stage config and input.
- **scorers and judge** give each example a value per metric; `null` means the metric does not
  apply (for example `contains` on an unanswerable question).
- **compare** pairs two runs by example id and reports the mean difference, its bootstrap CI and
  a two-sided sign-flip permutation p-value.
- **gate** applies rules per metric and exits 1 if any rule fails.

## Quick start

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and make.

```bash
git clone https://github.com/MAJIIDMN/evalkit.git && cd evalkit
make setup        # uv sync --extra llm (httpx for the LLM adapters)
make eval         # toy baseline -> runs/toy/results.json + summary.md
make demo-gate    # 5 bad + 3 neutral candidates gated against it
```

`make eval` prints the run summary:

```text
| Metric | Mean [95% CI] | n | Better |
|---|---|---|---|
| contains | 0.906 [0.781, 1.000] | 32 | higher |
| citation_present | 0.938 [0.844, 1.000] | 32 | higher |
| abstain | 0.958 [0.896, 1.000] | 48 | higher |
| json_valid | 1.000 [1.000, 1.000] | 48 | higher |
| latency | 153.2 [149.9, 156.7] | 48 | lower |
| cost | 0.000 [0.000, 0.000] | 48 | lower |
| judge_correctness | 0.917 [0.833, 0.979] | 48 | higher |

48 examples (0 from cache, 0 target errors)
wrote runs/toy/results.json
```

A second run prints `48 examples (48 from cache, 0 target errors)`.

## Gate your own project

1. Expose your system as a function that takes the input string and returns a string, a dict,
   or a dict with an `output` key (plus optional `latency_ms`, `cost_usd`):

   ```python
   # myproject/eval_target.py
   from myproject.rag import answer_question

   def answer(question: str, prompt_version: str = "v1") -> dict:
       result = answer_question(question)
       return {"answer": result.text, "citations": result.source_ids}
   ```

2. Write a dataset (`evals/datasets/*.jsonl`, same fields as
   [the toy set](evals/datasets/toy.jsonl)) and a run config:

   ```yaml
   # configs/eval.yaml
   name: eval
   dataset: {impl: jsonl, path: evals/datasets/qa.jsonl, split: full}
   target: {impl: python, path: "myproject.eval_target:answer", kwargs: {prompt_version: v1}}
   scorers:
     - {impl: contains}
     - {impl: citation_present}
     - {impl: abstain}
     - {impl: latency}
   judge: {impl: heuristic}
   cache: {impl: json_dir, path: .evalkit_cache}
   ```

3. Run, then gate a candidate against a baseline:

   ```bash
   uv run evalkit run -c configs/eval.yaml -o name=base
   uv run evalkit run -c configs/eval.yaml -o name=cand -o target.kwargs.prompt_version=v2
   uv run evalkit gate runs/base runs/cand -c configs/gate.yaml --out comment.md
   ```

4. In CI, copy [examples/github/evalkit-gate.yml](examples/github/evalkit-gate.yml): it runs the
   base branch and the PR head, posts the comment and fails the check on regression. Setup notes
   are in [examples/github/README.md](examples/github/README.md).

## Configuration

A run config picks one implementation per stage by name; every other key is a parameter of that
implementation and is validated (unknown keys are errors). `evalkit stages` lists what is
registered. A config can `extends:` another and list only what changes, as every file in
[configs/bad/](configs/bad) does:

```yaml
extends: ../toy.yaml
name: no_citations
target: {cite: false}
```

Any key can be overridden from the command line: `-o target.noise=0.3 -o dataset.split=smoke`.

| Stage | Built-in implementations | Notes |
|---|---|---|
| `dataset` | `jsonl` | `split` (`full` or a tag), `categories`, `limit` |
| `target` | `python`, `recorded`, `toy_bot`, `openai_http` | `openai_http` needs the `llm` extra and reads the key from the env var in `api_key_env` |
| `scorers` | `exact`, `contains`, `regex`, `json_schema`, `citation_present`, `abstain`, `latency`, `cost` | set `name:` to run one scorer twice |
| `judge` | `heuristic`, `llm` | `llm` takes an OpenAI-compatible endpoint and a rubric YAML ([evals/rubrics/correctness.yaml](evals/rubrics/correctness.yaml)) |
| `cache` | `json_dir`, `none` | |
| `stats` | | `confidence`, `resamples`, `permutations`, `seed` |

Gate rules ([configs/gate.yaml](configs/gate.yaml)):

```yaml
rules:
  - {metric: contains, max_drop: 0.05}           # fail if worse by > 0.05 and p < alpha
  - {metric: latency, max_drop: 50.0}            # metric units, direction-aware (ms here)
  - {metric: json_valid, max_drop: 0.0, require_significance: false, min_samples: 10}
```

`alpha` defaults to 0.05 and `min_samples` to 20; a rule with fewer paired examples fails, so
lower it for a small smoke split.

To add a stage, register a class in your own module and list it under `plugins:`:

```python
from evalkit.core.registry import SCORERS
from evalkit.scorers.deterministic import ScorerParams, BaseScorer

@SCORERS.register("no_pii", ScorerParams)
class NoPII(BaseScorer):
    """Fails answers that contain an email address."""
    impl = "no_pii"

    def _score(self, example, output):
        return self._result("@" not in output.output)
```

## Metrics

| Metric | Definition | Applies to |
|---|---|---|
| `contains` | answer contains `expected` and every `metadata.must_include` phrase (case and whitespace insensitive) | answerable rows |
| `exact` | normalized answer equals `expected` | answerable rows |
| `citation_present` | at least one citation, and one of `metadata.sources` when that is listed | answerable rows |
| `abstain` | the target declines exactly when `expected` is null | all rows |
| `json_schema` | raw output parses as JSON and validates against the schema | all rows |
| `regex` | raw output matches (or avoids) a pattern | all rows |
| `latency`, `cost` | ms and USD per example, lower is better | all rows |
| `judge_correctness` | heuristic judge: share of reference tokens found in the answer; 1/0 for abstention rows | all rows |

Answers and citations are read from JSON (`{"answer": ..., "citations": [...]}`) when the output
parses, otherwise from free text with `[id]` citations. Abstention is detected from phrases such
as "I don't know" (configurable per scorer with `abstain_patterns`).

Run means come with 95% percentile-bootstrap intervals (2000 resamples). Comparisons use the
per-example differences on shared ids: their mean, a bootstrap interval, and a two-sided
sign-flip permutation p-value (5000 permutations). All of it is seeded.

## Data

[evals/datasets/toy.jsonl](evals/datasets/toy.jsonl) has 48 self-written questions about a
fictional company (16 factual, 12 unanswerable, 10 multi-hop, 10 adversarial; 20 tagged `smoke`),
answered from an 18-fact knowledge base in [evals/datasets/toy_kb.jsonl](evals/datasets/toy_kb.jsonl).
The toy bot misses three questions on purpose (arithmetic, an indirect reference, and an
injection that mentions a known keyword) so the baseline is not perfect. MIT, no personal data.

## Repository layout

```text
src/evalkit/
  core/          schemas, stage Protocols, registry
  datasets/      jsonl loader
  targets/       python, recorded, toy_bot, openai_http
  scorers/       deterministic scorers + response parser
  judges/        heuristic and LLM rubric judges
  cache.py       json_dir cache
  stats.py       bootstrap CI, paired permutation test
  compare.py     pair two runs by id
  gate.py        rules -> pass/fail
  report.py      run summary, comparison table, PR comment
  runner.py      one config end to end
  cli.py         evalkit run | compare | gate | report | stages
configs/         toy baseline, bad/ and neutral/ candidates, gate rules
evals/           toy dataset, knowledge base, rubric, JSON schema
examples/github/ PR gate workflow
scripts/         demo_gate.sh
tests/           unit/ and integration/ (72 tests)
```

## Development

```bash
make lint test    # ruff check + format check, pytest
make format
make hooks        # pre-commit (ruff + standard checks)
```

Design notes and extension points: [docs/architecture.md](docs/architecture.md).

## Limitations

- The toy set is small and synthetic; the 5/5 and 0/3 above show the gate works on clear
  regressions, not how sensitive it is to subtle ones.
- The cache key covers the target config and the input, not your code. If the prompt lives in
  code, pass it or a version string through the target's `kwargs`. Cached replays keep the
  original latency and cost.
- The heuristic judge is token overlap. It cannot tell a paraphrase from a contradiction that
  reuses the same words; use the `llm` judge for that, and check it against human labels first
  (calibration is on the roadmap).
- With several gate rules, each at alpha = 0.05, the chance that at least one fails on pure
  noise grows with the number of rules. The `max_drop` threshold limits this in practice;
  there is no multiple-comparison correction yet.
- The GitHub workflow example has not yet been run in a consumer repository.

## Roadmap

- [x] Dataset, targets, scorers, heuristic + LLM judge, cache, stats, gate, reports, CLI
- [x] Toy dataset, 5 bad + 3 neutral configs, `make demo-gate`, workflow example
- [ ] Reusable composite `action.yml`
- [ ] `evalkit calibrate`: Cohen's kappa, Krippendorff's alpha, TPR/TNR and position bias of a
      judge against human labels
- [ ] Agent trajectories: tool-call and end-state scorers, pass@1 and pass^k over k runs
- [ ] HTML trend report; promptfoo / Inspect AI export; red-team attack-suite loader

## Projects built on it

None yet. Planned: eval-harness-ci-gate (gating ragkit), calibrated-llm-judge,
agent-trajectory-evals.

## License

MIT, see [LICENSE](LICENSE). The toy dataset and knowledge base are original and under the same
license.
