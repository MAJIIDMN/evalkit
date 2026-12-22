# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-22

### Added

- `judges:` in a run config lists several judges (for example correctness and faithfulness
  rubrics), each reported as its own metric and cached separately. `judge:` still works and
  runs first.
- `fingerprint:` on the `python` target: globs of files (code, prompts, configs) whose
  contents join the target cache key, so a code change cannot replay stale cached outputs.
  Configs without it keep their cache keys.

## [0.1.0] - 2026-12-21

First release.

### Added

- Run pipeline with swappable stages picked by name in YAML: datasets, targets, scorers, judge
  and cache, each validated, listed by `evalkit stages`, and extensible through `plugins:`.
  Configs can `extends:` another file and take `-o key=value` overrides.
- Datasets: `jsonl` with content-hash versions, tag splits and category filters; `redteam`
  attack suites; `hf` for Hugging Face Hub or local files (behind the `hf` extra).
- Targets: `python` callables, `recorded` outputs, an OpenAI-compatible `openai_http` endpoint
  (behind the `llm` extra), and the offline `toy_bot` and `toy_agent` demo systems.
- Scorers: `exact`, `contains`, `regex`, `json_schema`, `citation_present`, `abstain`,
  `latency`, `cost`, the agent scorers `tool_calls`, `tool_args` and `end_state`, and
  `attack_success` for the attack success rate. A target error scores the worst value for the
  metric's direction.
- Judges: an offline `heuristic` rubric judge and an `llm` judge over any OpenAI-compatible
  endpoint with a rubric YAML. Verdicts are cached and re-graded when the rubric changes.
- JSON-file cache for target outputs and judge verdicts, so re-runs and CI repeat no calls.
- `trials: k` runs each example k times and reports pass@1 and pass^k per 0/1 metric.
- Statistics: seeded percentile-bootstrap intervals and a paired sign-flip permutation test.
- `evalkit compare` and `evalkit gate`: paired comparison by example id; per-metric rules on
  threshold and significance, with Holm (default), Bonferroni or no p-value adjustment. Exit 1
  on a regression, 2 on unreadable inputs.
- Reports: `results.json`, a Markdown summary, a self-contained `report.html` per run, a PR
  comment, and `evalkit trend` across runs (Markdown or HTML with sparklines).
- `evalkit calibrate` (Cohen's kappa, Krippendorff's alpha, TPR/TNR, confusion matrix against
  human labels) and `evalkit position-bias` for pairwise judges.
- `evalkit export` to Inspect AI samples and promptfoo test cases.
- Composite GitHub Action (`action.yml`) that evaluates the PR base and head, gates them with the
  base commit's rules, and keeps one PR comment up to date; a workflow example in
  `examples/github/`.
- Offline demos with toy data: `make eval`, `make demo-gate` (5/5 degraded candidates caught,
  0/3 false alarms), `make eval-agent`, `make calibrate` and `make redteam`.

[Unreleased]: https://github.com/MAJIIDMN/evalkit/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/MAJIIDMN/evalkit/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/MAJIIDMN/evalkit/releases/tag/v0.1.0
