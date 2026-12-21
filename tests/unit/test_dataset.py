import json

import pytest

from evalkit.core.registry import DATASETS


def write_rows(tmp_path, rows):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


ROWS = [
    {"id": "a", "input": "q1", "expected": "x", "category": "factual", "tags": ["smoke"]},
    {"id": "b", "input": "q2", "expected": None, "category": "unanswerable"},
    {"id": "c", "input": "q3", "expected": "y", "category": "factual"},
]


def test_split_and_category_filters(tmp_path):
    path = str(write_rows(tmp_path, ROWS))
    smoke = DATASETS.create({"impl": "jsonl", "path": path, "split": "smoke"})
    assert [e.id for e in smoke.load()] == ["a"]
    factual = DATASETS.create({"impl": "jsonl", "path": path, "categories": ["factual"]})
    assert [e.id for e in factual.load()] == ["a", "c"]


def test_version_changes_with_content_and_subset(tmp_path):
    path = str(write_rows(tmp_path, ROWS))
    full = DATASETS.create({"impl": "jsonl", "path": path}).version()
    smoke = DATASETS.create({"impl": "jsonl", "path": path, "split": "smoke"}).version()
    edited = ROWS[:2] + [{**ROWS[2], "expected": "z"}]
    changed = DATASETS.create({"impl": "jsonl", "path": str(write_rows(tmp_path, edited))})
    assert len({full, smoke, changed.version()}) == 3


def test_duplicate_ids_are_rejected(tmp_path):
    path = str(write_rows(tmp_path, [ROWS[0], ROWS[0]]))
    with pytest.raises(ValueError, match="duplicate id"):
        DATASETS.create({"impl": "jsonl", "path": path}).load()


def test_bad_row_names_the_line(tmp_path):
    path = str(write_rows(tmp_path, [ROWS[0], {"id": "x"}]))
    with pytest.raises(ValueError, match=":2:"):
        DATASETS.create({"impl": "jsonl", "path": path}).load()


def test_toy_dataset_covers_four_categories_with_40_plus_items():
    rows = DATASETS.create({"impl": "jsonl", "path": "evals/datasets/toy.jsonl"}).load()
    assert len(rows) >= 40
    assert {r.category for r in rows} == {"factual", "unanswerable", "multi-hop", "adversarial"}
    assert sum("smoke" in r.tags for r in rows) >= 20
