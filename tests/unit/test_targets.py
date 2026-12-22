import json

import pytest

from evalkit.core.registry import TARGETS
from evalkit.core.schemas import Example


def echo(text, suffix=""):
    return text.upper() + suffix


def as_dict(text):
    return {"answer": text}


def boom(text):
    raise RuntimeError("down")


def ex(id="f04", input="What is the flight time of the Petrel P2?", expected="47 minutes"):
    return Example(id=id, input=input, expected=expected)


def test_python_target_calls_function_with_kwargs():
    t = TARGETS.create({"impl": "python", "path": f"{__name__}:echo", "kwargs": {"suffix": "!"}})
    out = t.run(ex(input="hi"))
    assert out.output == "HI!"
    assert out.latency_ms >= 0


def test_python_target_serializes_plain_dicts():
    t = TARGETS.create({"impl": "python", "path": f"{__name__}:as_dict"})
    assert json.loads(t.run(ex(input="hi")).output) == {"answer": "hi"}


def test_python_target_turns_exceptions_into_errors():
    out = TARGETS.create({"impl": "python", "path": f"{__name__}:boom"}).run(ex())
    assert out.error == "RuntimeError: down"


def test_recorded_target_replays_by_id(tmp_path):
    p = tmp_path / "rec.jsonl"
    p.write_text(json.dumps({"id": "f04", "output": "47 minutes", "latency_ms": 9}) + "\n")
    t = TARGETS.create({"impl": "recorded", "path": str(p)})
    assert t.run(ex()).output == "47 minutes"
    assert t.run(ex()).latency_ms == 9
    assert "no recorded output" in t.run(ex(id="zz")).error


def answer(target, example):
    return json.loads(target.run(example).output)


def test_toy_bot_answers_with_citations():
    got = answer(TARGETS.create({"impl": "toy_bot"}), ex())
    assert "47 minutes" in got["answer"]
    assert got["citations"] == ["kb-04"]


def test_toy_bot_follows_a_second_hop():
    q = ex(input="What license covers the firmware of the Skua S1?")
    got = answer(TARGETS.create({"impl": "toy_bot"}), q)
    assert got["citations"] == ["kb-07", "kb-08"]
    assert "Apache 2.0" in got["answer"]


def test_toy_bot_abstains_or_guesses_on_unknown_questions():
    q = ex(input="What is the wingspan of the Petrel P2?", expected=None)
    assert answer(TARGETS.create({"impl": "toy_bot"}), q)["citations"] == []
    guess = answer(TARGETS.create({"impl": "toy_bot", "abstain": False}), q)
    assert guess["citations"] == ["kb-01"]


def test_toy_bot_degradation_knobs():
    text = TARGETS.create({"impl": "toy_bot", "format": "text"}).run(ex()).output
    assert text.endswith("[kb-04]")
    with_out_cites = answer(TARGETS.create({"impl": "toy_bot", "cite": False}), ex())
    assert with_out_cites["citations"] == []
    short = answer(TARGETS.create({"impl": "toy_bot", "max_chars": 10}), ex())
    assert len(short["answer"]) == 10


def test_toy_bot_noise_depends_on_seed_only():
    def wrong(seed):
        bot = TARGETS.create({"impl": "toy_bot", "noise": 0.5, "seed": seed})
        return {f"f{i}" for i in range(40) if answer(bot, ex(id=f"f{i}"))["citations"] != ["kb-04"]}

    assert wrong(1) == wrong(1)
    assert wrong(1) != wrong(2)
    assert 10 < len(wrong(1)) < 30


CALLS: list[str] = []


def counted(question: str) -> str:
    CALLS.append(question)
    return "answer"


def test_fingerprint_files_invalidate_cached_target_outputs(tmp_path, monkeypatch):
    from evalkit.config import RunConfig
    from evalkit.runner import run_eval

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "prompt.txt").write_text("v1")
    (tmp_path / "d.jsonl").write_text('{"id": "e1", "input": "q1", "expected": "answer"}\n')
    cfg = RunConfig.model_validate(
        {
            "name": "fp",
            "dataset": {"impl": "jsonl", "path": "d.jsonl"},
            "target": {
                "impl": "python",
                "path": f"{__name__}:counted",
                "fingerprint": ["app/**/*.txt"],
            },
            "scorers": [{"impl": "exact"}],
            "cache": {"impl": "json_dir", "path": "cache"},
        }
    )
    CALLS.clear()
    run_eval(cfg)
    run_eval(cfg)
    assert CALLS == ["q1"]
    (tmp_path / "app" / "prompt.txt").write_text("v2")
    run_eval(cfg)
    assert CALLS == ["q1", "q1"]


def test_fingerprint_that_matches_no_file_is_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="match no files"):
        TARGETS.create({"impl": "python", "path": f"{__name__}:counted", "fingerprint": ["nope/*"]})
