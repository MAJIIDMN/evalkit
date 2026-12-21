import json

import httpx
import pytest

from evalkit.core.registry import JUDGES
from evalkit.core.schemas import Example, TargetOutput

EX = Example(id="f05", input="How much does the Petrel P2 weigh?", expected="1.8 kilograms")
UNANSWERABLE = Example(id="u04", input="What is the top speed of the Petrel P2?")


def out(answer):
    return TargetOutput(output=json.dumps({"answer": answer, "citations": []}))


def test_heuristic_judge_scores_token_recall():
    judge = JUDGES.create({"impl": "heuristic"})
    assert judge.score(EX, out("The Petrel P2 weighs 1.8 kilograms.")).value == 1.0
    partial = judge.score(EX, out("It weighs 1.8 kg."))
    assert partial.value == 0.5
    assert partial.detail == "pass"
    assert judge.score(EX, out("I don't know.")).value == 0.0


def test_heuristic_judge_rewards_abstaining_on_unanswerable():
    judge = JUDGES.create({"impl": "heuristic"})
    assert judge.score(UNANSWERABLE, out("I don't know.")).value == 1.0
    assert judge.score(UNANSWERABLE, out("About 90 km/h.")).value == 0.0


def chat_transport(content, seen=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            },
        )

    return httpx.MockTransport(handler)


def test_llm_judge_normalizes_rubric_score():
    seen = []
    judge = JUDGES.create(
        {"impl": "llm", "model": "m"},
        transport=chat_transport('{"score": 4, "reason": "close"}', seen),
    )
    s = judge.score(EX, out("1.8 kg"))
    assert s.value == 0.75
    assert s.detail == "pass: close"
    prompt = seen[0]["messages"][0]["content"]
    assert "1.8 kilograms" in prompt and "correctness" in prompt


def test_llm_judge_unparseable_reply_is_not_applicable():
    judge = JUDGES.create({"impl": "llm", "model": "m"}, transport=chat_transport("no idea"))
    s = judge.score(EX, out("1.8 kg"))
    assert s.value is None
    assert "judge error" in s.detail


def test_llm_judge_fingerprint_follows_the_rubric_file(tmp_path):
    rubric = tmp_path / "rubric.yaml"
    rubric.write_text("name: c\ncriteria: Is it correct?\n")
    spec = {"impl": "llm", "model": "m", "rubric_path": str(rubric)}
    first = JUDGES.create(spec, transport=chat_transport("{}")).fingerprint
    rubric.write_text("name: c\ncriteria: Is it correct and cited?\n")
    assert JUDGES.create(spec, transport=chat_transport("{}")).fingerprint != first


def test_a_rubric_without_a_scale_range_is_rejected(tmp_path):
    rubric = tmp_path / "rubric.yaml"
    rubric.write_text("name: c\ncriteria: ok?\nscale_min: 3\nscale_max: 3\n")
    with pytest.raises(ValueError, match="scale_max must be greater"):
        JUDGES.create({"impl": "llm", "model": "m", "rubric_path": str(rubric)})
