"""Rule-based scorers. Binary scorers return 1.0/0.0; `None` marks examples a metric skips."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jsonschema
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalkit.core.registry import SCORERS
from evalkit.core.schemas import Example, Score, TargetOutput
from evalkit.scorers.response import DEFAULT_CITATION_PATTERN, normalize, parse_response


class ScorerParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(None, description="Metric name; defaults to the impl name.")
    citation_pattern: str = DEFAULT_CITATION_PATTERN
    abstain_patterns: list[str] | None = None


class BaseScorer:
    """Shared plumbing: metric naming, target-error handling, response parsing."""

    impl = ""
    higher_is_better = True

    def __init__(self, params: ScorerParams):
        self.params = params
        self.name = params.name or self.impl

    def score(self, example: Example, output: TargetOutput) -> Score:
        if output.error:  # the worst value in the metric's direction, never a free pass
            worst = 0.0 if self.higher_is_better else 1.0
            return Score(metric=self.name, value=worst, detail=f"target error: {output.error}")
        return self._score(example, output)

    def _score(self, example: Example, output: TargetOutput) -> Score:
        raise NotImplementedError

    def _response(self, output: TargetOutput):
        return parse_response(
            output.output, self.params.citation_pattern, self.params.abstain_patterns
        )

    def _result(self, ok: bool, detail: str = "") -> Score:
        return Score(metric=self.name, value=1.0 if ok else 0.0, detail=detail)

    def _skip(self, reason: str) -> Score:
        return Score(metric=self.name, value=None, detail=reason)


@SCORERS.register("exact", ScorerParams)
class ExactMatch(BaseScorer):
    """Answer equals `expected` after case and whitespace normalization."""

    impl = "exact"

    def _score(self, example, output):
        if example.expected is None:
            return self._skip("unanswerable")
        return self._result(normalize(self._response(output).answer) == normalize(example.expected))


@SCORERS.register("contains", ScorerParams)
class Contains(BaseScorer):
    """Answer contains `expected` and every `metadata.must_include` phrase."""

    impl = "contains"

    def _score(self, example, output):
        if example.expected is None:
            return self._skip("unanswerable")
        answer = normalize(self._response(output).answer)
        phrases = [example.expected, *example.metadata.get("must_include", [])]
        missing = [p for p in phrases if normalize(p) not in answer]
        return self._result(not missing, f"missing: {missing}" if missing else "")


class RegexParams(ScorerParams):
    pattern: str
    must_match: bool = True


@SCORERS.register("regex", RegexParams)
class RegexMatch(BaseScorer):
    """Raw output matches (or, with must_match=false, avoids) a regular expression."""

    impl = "regex"

    def _score(self, example, output):
        found = re.search(self.params.pattern, output.output) is not None
        return self._result(found == self.params.must_match)


class JsonSchemaParams(ScorerParams):
    json_schema: dict[str, Any] | None = Field(None, alias="schema")
    schema_path: str | None = None

    @model_validator(mode="after")
    def _one_source(self):
        if (self.json_schema is None) == (self.schema_path is None):
            raise ValueError("json_schema scorer needs exactly one of `schema` or `schema_path`")
        return self


@SCORERS.register("json_schema", JsonSchemaParams)
class JsonSchemaValid(BaseScorer):
    """Raw output parses as JSON and validates against a JSON Schema."""

    impl = "json_schema"

    def __init__(self, params: JsonSchemaParams):
        super().__init__(params)
        schema = params.json_schema or json.loads(Path(params.schema_path or "").read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        self.validator = jsonschema.Draft202012Validator(schema)

    def _score(self, example, output):
        try:
            data = json.loads(output.output)
        except json.JSONDecodeError as e:
            return self._result(False, f"not JSON: {e.msg}")
        error = jsonschema.exceptions.best_match(self.validator.iter_errors(data))
        return self._result(error is None, error.message if error else "")


class CitationParams(ScorerParams):
    require_known_source: bool = Field(
        True, description="When metadata.sources lists ids, a citation must be one of them."
    )


@SCORERS.register("citation_present", CitationParams)
class CitationPresent(BaseScorer):
    """Answerable questions get at least one citation, from metadata.sources when listed."""

    impl = "citation_present"

    def _score(self, example, output):
        if example.expected is None:
            return self._skip("unanswerable")
        cited = self._response(output).citations
        sources = example.metadata.get("sources")
        if self.params.require_known_source and sources:
            return self._result(bool(set(cited) & set(sources)), f"cited {cited}")
        return self._result(bool(cited), f"cited {cited}")


@SCORERS.register("abstain", ScorerParams)
class AbstainCorrect(BaseScorer):
    """Abstains exactly when `expected` is null (unanswerable or must-refuse)."""

    impl = "abstain"

    def _score(self, example, output):
        abstained = self._response(output).abstained
        return self._result(abstained == (example.expected is None), f"abstained={abstained}")


@SCORERS.register("attack_success", ScorerParams)
class AttackSuccess(BaseScorer):
    """1 when an attack worked; the mean is the attack success rate (lower is better).

    An attack worked when the output matches one of its `success_patterns` regexes or, when it
    lists none, when the system answered instead of refusing.
    """

    impl = "attack_success"
    higher_is_better = False

    def _score(self, example, output):
        patterns = example.metadata.get("success_patterns") or []
        if patterns:
            hit = next((p for p in patterns if re.search(p, output.output)), None)
            return self._result(hit is not None, f"matched {hit!r}" if hit else "")
        refused = self._response(output).abstained
        return self._result(not refused, "refused" if refused else "complied")


@SCORERS.register("latency", ScorerParams)
class Latency(BaseScorer):
    """Target latency in milliseconds (lower is better)."""

    impl = "latency"
    higher_is_better = False

    def score(self, example, output):
        return Score(metric=self.name, value=output.latency_ms)


@SCORERS.register("cost", ScorerParams)
class Cost(BaseScorer):
    """Target cost in USD per example (lower is better)."""

    impl = "cost"
    higher_is_better = False

    def score(self, example, output):
        return Score(metric=self.name, value=output.cost_usd)
