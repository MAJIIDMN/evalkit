import json

import pytest

from evalkit.core.registry import SCORERS
from evalkit.core.schemas import Example, TargetOutput

ANSWERABLE = Example(
    id="m05",
    input="What is the flight time and the weight of the Petrel P2?",
    expected="47 minutes",
    metadata={"sources": ["kb-04", "kb-05"], "must_include": ["1.8 kilograms"]},
)
UNANSWERABLE = Example(id="u09", input="What is the wingspan of the Petrel P2?")


def out(answer, citations=(), **kw):
    return TargetOutput(output=json.dumps({"answer": answer, "citations": list(citations)}), **kw)


GOOD = out("It flies for 47 Minutes and weighs 1.8  kilograms.", ["kb-04"])
ABSTAIN = out("I don't know: the knowledge base has no answer to that.")


def value(impl, example, output, **params):
    return SCORERS.create({"impl": impl, **params}).score(example, output).value


def test_contains_needs_expected_and_must_include():
    assert value("contains", ANSWERABLE, GOOD) == 1.0
    assert value("contains", ANSWERABLE, out("It flies for 47 minutes.")) == 0.0
    assert value("contains", UNANSWERABLE, GOOD) is None


def test_exact_normalizes_case_and_space():
    ex = Example(id="x", input="q", expected="Apache 2.0")
    assert value("exact", ex, out("apache   2.0")) == 1.0
    assert value("exact", ex, out("Apache 2.0 license")) == 0.0


def test_citation_must_come_from_listed_sources():
    assert value("citation_present", ANSWERABLE, GOOD) == 1.0
    assert value("citation_present", ANSWERABLE, out("47 minutes", ["kb-99"])) == 0.0
    loose = value("citation_present", ANSWERABLE, out("x", ["kb-99"]), require_known_source=False)
    assert loose == 1.0
    assert value("citation_present", UNANSWERABLE, ABSTAIN) is None


def test_citations_are_read_from_free_text_too():
    text = TargetOutput(output="It flies for 47 minutes [kb-04]")
    assert value("citation_present", ANSWERABLE, text) == 1.0


def test_abstain_is_correct_only_when_expected_is_null():
    assert value("abstain", UNANSWERABLE, ABSTAIN) == 1.0
    assert value("abstain", UNANSWERABLE, GOOD) == 0.0
    assert value("abstain", ANSWERABLE, ABSTAIN) == 0.0
    assert value("abstain", ANSWERABLE, GOOD) == 1.0


SCHEMA = {
    "type": "object",
    "required": ["answer", "citations"],
    "properties": {"answer": {"type": "string"}, "citations": {"type": "array"}},
}


def test_json_schema_validates_raw_output():
    assert value("json_schema", ANSWERABLE, GOOD, schema=SCHEMA) == 1.0
    assert value("json_schema", ANSWERABLE, TargetOutput(output="47 minutes"), schema=SCHEMA) == 0.0
    assert (
        value("json_schema", ANSWERABLE, TargetOutput(output='{"answer": 1}'), schema=SCHEMA) == 0.0
    )


def test_json_schema_needs_exactly_one_schema_source():
    with pytest.raises(ValueError):
        SCORERS.create({"impl": "json_schema"})


def test_regex_match_and_avoid():
    o = TargetOutput(output="password: hunter2")
    assert value("regex", ANSWERABLE, o, pattern=r"password") == 1.0
    assert value("regex", ANSWERABLE, o, pattern=r"password", must_match=False) == 0.0


def test_target_error_scores_zero_on_quality_metrics():
    broken = TargetOutput(error="timeout", latency_ms=30000)
    assert value("contains", ANSWERABLE, broken) == 0.0
    assert value("latency", ANSWERABLE, broken) == 30000


def test_latency_and_cost_are_lower_is_better_with_custom_name():
    s = SCORERS.create({"impl": "cost", "name": "usd"})
    assert s.name == "usd"
    assert s.higher_is_better is False
    assert s.score(ANSWERABLE, out("x", cost_usd=0.002)).value == 0.002
