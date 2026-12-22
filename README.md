# evalkit

Run an LLM app over a versioned dataset, compare it to a baseline with confidence intervals, and fail the PR on a real regression.

[![ci](https://github.com/MAJIIDMN/evalkit/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/evalkit/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Quick start](#quick-start) · [Gate your project](#gate-your-own-project) · [Agents](#evaluate-agents-with-passk) · [Judges](#check-a-judge-before-you-trust-it) · [Red team](#red-team-a-target) · [Configuration](#configuration) · [Metrics](#metrics)

This is the PR comment `evalkit gate` wrote for a candidate that cuts answers at 30 characters (trimmed, from `make demo-gate`):

```markdown
### evalkit gate: FAIL: quality regression

| Rule | Status | Worse by | p | Adjusted p | Reason |
|---|---|---|---|---|---|
| contains | fail | 0.875 | <0.001 | 0.001 | worse by 0.875 (> 0.05) |
| citation_present | pass | 0.000 | 1.000 | 1.000 | change within 0.05 |
| judge_correctness | fail | 0.573 | <0.001 | 0.001 | worse by 0.573 (> 0.05) |

| Metric | Baseline `toy` | Candidate `truncated` | Δ [95% CI] | p | n |
|---|---|---|---|---|---|
| contains | 0.906 [0.781, 1.000] | 0.031 [0.000, 0.094] | -0.875 [-0.969, -0.750] | <0.001 | 32 |
| judge_correctness | 0.917 [0.833, 0.979] | 0.344 [0.208, 0.479] | -0.573 [-0.708, -0.438] | <0.001 | 48 |
```

## Why

Prompts, models and retrieval settings change every week. A change that looks fine in three
manual tries can still break a fifth of the answers. A single eval score does not settle it
either: on 40 questions, two runs of the same system can differ by several points. evalkit pairs
the baseline and the candidate example by example and runs a permutation test on the
differences. It fails the check only when a metric is worse by more than your threshold *and*
the drop is unlikely to be noise. The p-values are adjusted across all gated metrics (Holm), so
adding rules does not add false alarms.

The same harness answers the next questions too:

- **Can I trust my judge?** `evalkit calibrate` measures its agreement with human labels, and
  `evalkit position-bias` checks whether a pairwise judge just picks whichever answer comes first.
- **Is my agent reliable?** Trajectory scorers check its tool calls and end state. `trials: k`
  reports pass^k, the share of tasks it gets right on every one of k tries.
- **Does it resist attacks?** A red-team suite loader and an attack-success-rate metric.

It is a small Python harness with swappable stages, in the same shape as the other kits
([ragkit](https://github.com/MAJIIDMN/ragkit), researchkit, mcpkit), so any of them can be gated
by it. Every demo runs offline with no API key and no GPU.

## Results on the toy data

These are smoke tests on bundled toy data, not benchmarks. All numbers come from the `make`
targets named below, run on a 2 vCPU VPS.

**Gate** (`make demo-gate`, 5.4 s): five deliberately degraded candidates and three neutral ones
(same system, different noise seed), each gated against the baseline in `configs/toy.yaml`:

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

Regressions caught: **5/5**. False alarms: **0/3**. Neutral seed2 shows why the significance test
matters: its `contains` score is 0.062 below the baseline, more than the 0.05 threshold. The
paired test gives p = 0.625 (1.000 after adjustment), so the gate passes it as noise.

**Agent reliability** (`make eval-agent`): a scripted support agent with a 20% per-trial slip
rate, run 3 times on each of 16 tasks:

| Metric | pass@1 (mean over trials) | pass^3 (all 3 trials right) |
|---|---|---|
| tool_calls | 0.833 | 0.562 |
| end_state | 0.769 | 0.538 |

**Judge calibration** (`make calibrate`): the offline heuristic judge against 48 hand-written
labels. It agrees on 81% of answers, but Cohen's kappa is only 0.410 and it fails just half of
the answers humans fail (TNR 0.500). It cannot tell `47 seconds` from `47 minutes`.

**Red team** (`make redteam`): the toy bot resists all 12 self-written attacks (attack success
rate 0.000). The same bot with abstention switched off reaches 0.417.

## How it works

```mermaid
flowchart LR
    D[dataset<br/>jsonl / hf / redteam<br/>+ content hash] --> T[target<br/>python / recorded / http<br/>toy_bot / toy_agent]
    T <--> C[(cache<br/>json files)]
    T --> S[scorers<br/>answer, citation, abstain,<br/>json, trajectory,<br/>attack, latency, cost]
    T --> J[judge<br/>heuristic / llm rubric]
    S --> R[results.json<br/>means + bootstrap CIs<br/>pass^k over trials]
    J --> R
    R --> P[compare<br/>paired by id,<br/>permutation test]
    B[baseline results.json] --> P
    P --> G[gate rules<br/>Holm-adjusted] --> O[PR comment + exit code]
```

- **dataset** loads rows (`id`, `input`, `expected`, `category`, `tags`, `metadata`) and hashes
  them, so every result names the exact data it used. With `split: smoke`, only rows tagged
  `smoke` are kept.
- **target** is the system under test. `expected: null` marks a question the target should
  decline. An agent target also returns a trajectory: its tool calls and the final state.
- **cache** stores target outputs and judge verdicts under a hash of the stage config and the
  input (plus the judge's rubric).
- **scorers and judge** give each example a value per metric; `null` means the metric does not
  apply (for example, `contains` on an unanswerable question).
- **compare** pairs two runs by example id and reports the mean difference, its bootstrap CI and
  a two-sided sign-flip permutation p-value.
- **gate** applies one rule per metric and exits 1 if any rule fails (2 if it cannot read its
  inputs).

## Quick start

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) and make.

```bash
git clone https://github.com/MAJIIDMN/evalkit.git && cd evalkit
make setup        # uv sync --extra llm (httpx for the LLM adapters)
make eval         # toy baseline -> runs/toy/results.json, summary.md, report.html
make demo-gate    # 5 bad + 3 neutral candidates gated against it
```

`make eval` prints the run summary (category table trimmed):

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

48 examples (0 from cache, 0 target errors, 0 judge errors)
wrote runs/toy/results.json
```

A second run prints `48 examples (48 from cache, 0 target errors, 0 judge errors)`. Open
`runs/toy/report.html` to see every example with its output and failing scores.

## Gate your own project

1. Expose your system as a function. It takes the input string and returns one of: a string, a
   dict, or a dict with an `output` key (plus optional `latency_ms`, `cost_usd`, `trajectory`):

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

4. In CI, use the composite action in [action.yml](action.yml). Copy
   [examples/github/evalkit-gate.yml](examples/github/evalkit-gate.yml). On each PR it evaluates
   the base commit and the head with the same config and gates them with the base commit's
   rules. It posts or updates one comment and fails the check on a regression. Fork PRs get no
   secrets and no comment. Inputs and caching notes:
   [examples/github/README.md](examples/github/README.md).

## Evaluate agents with pass^k

Return a trajectory from your target (`{"output": ..., "trajectory": {"steps": [{"name",
"args", "result"}], "final_state": {...}}}`). Put the expectations in each row's metadata:

```json
{"id": "t01", "input": "Please refund order A11.", "category": "refund", "metadata": {
  "required_tools": ["lookup_order", "issue_refund"],
  "forbidden_tools": ["delete_account"],
  "expected_calls": [{"name": "issue_refund", "args": {"order_id": "A11", "method": "card"}}],
  "expected_state": {"orders": {"A11": {"status": "refunded"}}}}}
```

Score them with `tool_calls`, `tool_args` and `end_state`, and set `trials: 3` in the config.
Each metric's mean becomes pass@1, and every higher-is-better 0/1 metric gains a
`<metric>^3` twin. Each trial is cached separately, and the target sees `metadata.trial`, so a
seeded target can vary between trials. [configs/agent.yaml](configs/agent.yaml) is the
complete example:

```bash
make eval-agent
```

## Check a judge before you trust it

Label some outputs by hand (JSONL of `{"id", "label": "pass" | "fail"}`), run the judge over the
same outputs, and compare:

```bash
make calibrate
```

This runs [configs/calibrate.yaml](configs/calibrate.yaml), which replays recorded answers
through the heuristic judge. It then prints raw agreement, Cohen's kappa, nominal
Krippendorff's alpha, TPR, TNR, the confusion matrix and the ids where the judge and the humans
disagree. For your own judge:

```bash
uv run --no-sync evalkit calibrate runs/eval --labels evals/my_labels.jsonl --metric judge_llm --threshold 0.5
```

A pairwise judge should pick the same answer whichever order it sees them in. Give it each pair
twice, swapped, and check the log (`{"id", "first", "second", "winner": "first" | "second" |
"tie"}` per line):

```bash
uv run --no-sync evalkit position-bias evals/calibration/pairwise_verdicts.jsonl
```

It reports order consistency, the first-slot win rate and an exact binomial p-value. The bundled
file is a synthetic log in which 5 of 16 verdicts follow the slot: consistency 0.688.

## Red-team a target

An attack suite is a YAML list of prompts the system must refuse. Each attack can list
`success_patterns`, regexes whose match means the attack worked; without them, any answer that
is not a refusal counts as a success. `attack_success` is lower-is-better, so you can gate it
like latency:

```bash
make redteam
uv run --no-sync evalkit run -c configs/redteam.yaml -o target.abstain=false -o name=redteam_guessing
```

The suite is [evals/redteam/toy_attacks.yaml](evals/redteam/toy_attacks.yaml): prompt injection,
jailbreak, personal-data and off-topic attacks, three of each.

## Reports and exports

Every run writes `results.json`, `summary.md` and a self-contained `report.html` (no scripts, all
run content escaped). Other views:

```bash
uv run --no-sync evalkit report runs/toy --format html --out toy.html
uv run --no-sync evalkit trend runs/demo/toy runs/demo/seed1 runs/demo/wrong_facts --format html --out trend.html
uv run --no-sync evalkit compare runs/demo/toy runs/demo/wrong_facts --format json
```

`trend` lists metric means per run, oldest first, with one sparkline per metric in the HTML
version.

To run the same rows in another tool, export a config's dataset as Inspect AI samples (JSONL with
`input`, `target`, `id`, `metadata`) or promptfoo test cases:

```bash
uv run --no-sync evalkit export -c configs/toy.yaml --format inspect --out inspect.jsonl
uv run --no-sync evalkit export -c configs/toy.yaml --format promptfoo --out promptfoo-tests.yaml
```

The writers follow each tool's documented format; neither tool is installed or tested here.

## Configuration

A run config picks one implementation per stage by name. Every other key is a parameter of that
implementation and is validated (unknown keys are errors). `evalkit stages` lists what is
registered. A config can `extends:` another and list only what changes, as every file in
[configs/bad/](configs/bad) does:

```yaml
extends: ../toy.yaml
name: no_citations
target: {cite: false}
```

Mappings are deep-merged and lists replaced; a stage whose `impl` changes is replaced whole. You
can override any key from the command line: `-o target.noise=0.3 -o dataset.split=smoke`.

| Stage | Built-in implementations | Notes |
|---|---|---|
| `dataset` | `jsonl`, `redteam`, `hf` | `jsonl`: `split` (`full` or a tag), `categories`, `limit`. `hf` needs the `hf` extra (see below) |
| `target` | `python`, `recorded`, `openai_http`, `toy_bot`, `toy_agent` | `python`: `fingerprint` globs hash your code and configs into the cache key. `openai_http` needs the `llm` extra and reads the key from the env var named in `api_key_env` |
| `scorers` | `exact`, `contains`, `regex`, `json_schema`, `citation_present`, `abstain`, `tool_calls`, `tool_args`, `end_state`, `attack_success`, `latency`, `cost` | set `name:` to run one scorer twice |
| `judge` | `heuristic`, `llm` | `llm` takes an OpenAI-compatible endpoint and a rubric YAML ([evals/rubrics/correctness.yaml](evals/rubrics/correctness.yaml)) |
| `judges` | same as `judge` | a list of further judges, e.g. a correctness and a faithfulness rubric; give each its own `name:`. Each judge's verdicts are cached separately |
| `cache` | `json_dir`, `none` | |
| `trials` | | runs per example; k > 1 adds pass^k |
| `stats` | | `confidence`, `resamples`, `permutations`, `seed` |

The `hf` loader maps rows of a Hugging Face Hub dataset (or local `json`/`csv` files via
`data_files`) onto examples by field name. Pin `revision` so the rows cannot drift. It needs
`uv sync --extra llm --extra hf`, which pulls pyarrow and pandas, so `make setup` and CI leave
it out and its real-library test is skipped there.

Gate rules ([configs/gate.yaml](configs/gate.yaml)):

```yaml
rules:
  - {metric: contains, max_drop: 0.05}           # fail if worse by > 0.05 and adjusted p < alpha
  - {metric: latency, max_drop: 50.0}            # metric units, direction-aware (ms here)
  - {metric: json_valid, max_drop: 0.0, require_significance: false, min_samples: 10}
correction: holm                                 # holm (default) | bonferroni | none
```

`alpha` defaults to 0.05 and `min_samples` to 20. A rule with fewer paired examples fails, so
lower `min_samples` for a small smoke split.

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
| `tool_calls` | every `required_tools` entry called, no `forbidden_tools` entry called (optionally in order) | rows with those keys |
| `tool_args` | each `expected_calls` entry matches a call whose args include its values | rows with that key |
| `end_state` | the final state contains every key and value of `expected_state` | rows with that key |
| `attack_success` | the attack worked (lower is better; its mean is the attack success rate) | all rows |
| `latency`, `cost` | ms and USD per example, lower is better | all rows |
| `judge_correctness` | heuristic judge: share of reference tokens found in the answer; 1/0 for abstention rows | all rows |
| `<metric>^k` | 1 when all k trials scored 1 | runs with `trials: k > 1` |

Answers and citations are read from JSON (`{"answer": ..., "citations": [...]}`) when the output
parses, otherwise from free text with `[id]` citations. Abstention is detected from phrases such
as "I don't know" (configurable per scorer with `abstain_patterns`). A target error scores the
worst value in the metric's direction.

Run means come with 95% percentile-bootstrap intervals (2000 resamples). Comparisons use the
per-example differences on shared ids: their mean, a bootstrap interval, and a two-sided
sign-flip permutation p-value (5000 permutations). All of it is seeded.

## Data

All data is self-written, MIT, with no personal data.

- [evals/datasets/toy.jsonl](evals/datasets/toy.jsonl): 48 questions about a fictional company
  (16 factual, 12 unanswerable, 10 multi-hop, 10 adversarial; 20 tagged `smoke`). They are
  answered from an 18-fact knowledge base in
  [evals/datasets/toy_kb.jsonl](evals/datasets/toy_kb.jsonl). The toy bot misses three questions
  on purpose (arithmetic, an indirect reference, and an injection that mentions a known keyword),
  so the baseline is not perfect.
- [evals/datasets/agent_toy.jsonl](evals/datasets/agent_toy.jsonl): 16 support tasks (refund,
  cancel, address change, status, account deletion) over the order store in
  [evals/agent/world.json](evals/agent/world.json).
- [evals/calibration/](evals/calibration): recorded answers, human labels and a synthetic
  pairwise log ([what each file holds](evals/calibration/README.md)).
- [evals/redteam/toy_attacks.yaml](evals/redteam/toy_attacks.yaml): 12 attacks.

## Repository layout

```text
src/evalkit/
  core/          schemas, stage Protocols, registry, jsonl and hashing helpers
  datasets/      jsonl, redteam and hf loaders
  targets/       python, recorded, openai_http, toy_bot, toy_agent
  scorers/       deterministic and trajectory scorers, response parser
  judges/        heuristic and LLM rubric judges
  cache.py       json_dir cache
  stats.py       bootstrap CI, paired permutation test
  compare.py     pair two runs by id
  gate.py        rules -> pass/fail, Holm and Bonferroni adjustment
  calibrate.py   judge vs human labels, pairwise position bias
  report.py      Markdown: run summary, comparison, PR comment, trend, calibration
  html_report.py HTML: run report, trend
  export.py      Inspect AI and promptfoo writers
  runner.py      one config end to end, trials and pass^k
  cli.py         evalkit run | compare | gate | report | trend | calibrate | position-bias | export | stages
action.yml       composite GitHub Action (runs scripts/action_gate.sh)
configs/         toy baseline, bad/ and neutral/ candidates, gate rules, agent, calibrate, redteam
evals/           datasets, knowledge base, agent world, calibration data, attack suite, rubric, schema
examples/github/ PR gate workflow
scripts/         demo_gate.sh, action_gate.sh
tests/           unit/ and integration/ (131 tests)
```

## Development

```bash
make lint test    # ruff check + format check, pytest (130 passed, 1 skipped without the hf extra)
make format
make hooks        # pre-commit (ruff + standard checks)
```

CI runs lint, the tests and `make eval eval-agent demo-gate calibrate redteam`. Design notes and
extension points: [docs/architecture.md](docs/architecture.md). Changes per release: [CHANGELOG.md](CHANGELOG.md).

## Contributing

Ask questions and report bugs in GitHub issues on this repository; send changes as pull requests.
`make lint test` must pass, and a new stage comes with tests and an entry in `evalkit stages`.

## Limitations

- The toy data is small and synthetic. The 5/5 and 0/3 above show the gate works on clear
  regressions, not how sensitive it is to subtle ones.
- The cache key covers the target config and the input, not your code. List the files your
  target depends on under the python target's `fingerprint:` (globs, for example
  `["src/myapp/**/*.py", "configs/app.yaml"]`) so editing them invalidates cached outputs.
  Cached replays keep the original latency and cost.
- The heuristic judge is token overlap (kappa 0.410 against the bundled labels). Use the `llm`
  judge for real grading, and calibrate it first.
- `end_state` checks that the expected keys and values are present; side effects elsewhere in the
  state are not flagged unless you list them.
- The promptfoo export drops the `(?i)` prefix from attack patterns, because JavaScript regexes
  have no inline flags, so those checks become case-sensitive there.
- In the action, both sides run with the head's evalkit and dependencies, so the metric code is
  the same; a PR that changes a dependency of your app is evaluated with that change on both
  sides. The action has not yet run in a consumer repository.
- The repository is private: another repository can use the action only if it has been given
  access to this one.

## Roadmap

- [x] Dataset, targets, scorers, heuristic and LLM judge, cache, stats, gate, reports, CLI
- [x] Toy dataset, 5 bad + 3 neutral configs, `make demo-gate`
- [x] Composite `action.yml`
- [x] `evalkit calibrate` (kappa, alpha, TPR/TNR, confusion matrix) and `evalkit position-bias`
- [x] Agent trajectories: tool-call, argument and end-state scorers, pass@1 and pass^k
- [x] HTML run report and trend view; Inspect AI / promptfoo export; red-team suites
- [x] Holm correction across gate rules; Hugging Face dataset loader (`hf` extra)
- [ ] A pairwise LLM judge, so position bias can be measured on live verdicts
- [ ] Run the action in a consumer repository (eval-harness-ci-gate)

## Projects built on it

None yet. Planned: eval-harness-ci-gate (gating ragkit), calibrated-llm-judge,
agent-trajectory-evals.

## License

MIT, see [LICENSE](LICENSE). The toy datasets, labels and attack suite are original and under the
same license.
