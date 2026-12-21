import pytest
from pydantic import ValidationError

from evalkit.config import load_config, load_gate, parse_overrides

BASE = """
name: base
dataset: {impl: jsonl, path: data.jsonl}
target: {impl: toy_bot, cite: true, noise: 0.1}
scorers:
  - {impl: contains}
"""


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_extends_deep_merges_mappings_and_replaces_lists(tmp_path):
    write(tmp_path, "base.yaml", BASE)
    child = write(
        tmp_path,
        "child.yaml",
        "extends: base.yaml\nname: child\ntarget: {cite: false}\nscorers: [{impl: exact}]\n",
    )
    cfg = load_config(child)
    assert cfg.name == "child"
    assert cfg.target.params == {"cite": False, "noise": 0.1}
    assert [s.impl for s in cfg.scorers] == ["exact"]


def test_extends_replaces_a_stage_whose_impl_changes(tmp_path):
    write(tmp_path, "base.yaml", BASE)
    child = write(
        tmp_path, "child.yaml", "extends: base.yaml\ntarget: {impl: recorded, path: out.jsonl}\n"
    )
    assert load_config(child).target.params == {"path": "out.jsonl"}


def test_overrides_are_parsed_as_yaml(tmp_path):
    cfg = load_config(write(tmp_path, "b.yaml", BASE), parse_overrides(["target.noise=0.5"]))
    assert cfg.target.params["noise"] == 0.5


def test_unknown_top_level_key_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "b.yaml", BASE + "colour: red\n"))


def test_extends_cycle_is_reported(tmp_path):
    write(tmp_path, "a.yaml", "extends: b.yaml\n")
    write(tmp_path, "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        load_config(tmp_path / "a.yaml")


def test_config_hash_ignores_name_but_not_target(tmp_path):
    a = load_config(write(tmp_path, "a.yaml", BASE))
    b = load_config(write(tmp_path, "b.yaml", BASE.replace("name: base", "name: other")))
    c = load_config(write(tmp_path, "c.yaml", BASE.replace("noise: 0.1", "noise: 0.2")))
    assert a.config_hash() == b.config_hash()
    assert a.config_hash() != c.config_hash()


def test_override_without_equals_fails():
    with pytest.raises(ValueError, match="key.path=value"):
        parse_overrides(["target.noise"])


def test_gate_config_needs_rules(tmp_path):
    with pytest.raises(ValidationError):
        load_gate(write(tmp_path, "g.yaml", "rules: []\n"))
    gate = load_gate(write(tmp_path, "g2.yaml", "rules: [{metric: contains, max_drop: 0.05}]\n"))
    assert gate.rules[0].min_samples == 20
