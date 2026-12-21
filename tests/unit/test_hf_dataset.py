"""The Hugging Face loader against a stand-in `datasets` module; the real library is optional."""

import json
import sys
import types

import pytest

from evalkit.core.registry import DATASETS

ROWS = [
    {"question": "Capital of Norway?", "answer": "Oslo", "topic": "geo", "qid": "a1"},
    {"question": "Who wrote Peer Gynt?", "answer": "Ibsen", "topic": "lit", "qid": "a2"},
    {"question": "Unknowable?", "answer": None, "topic": "geo", "qid": "a3"},
]


@pytest.fixture
def fake_datasets(monkeypatch):
    calls = []

    def load_dataset(path, name=None, split=None, revision=None, data_files=None):
        calls.append({"path": path, "name": name, "split": split, "revision": revision})
        return list(ROWS)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    return calls


def create(**params):
    base = {"impl": "hf", "path": "org/qa", "input_field": "question", "expected_field": "answer"}
    return DATASETS.create({**base, **params})


def test_rows_are_mapped_through_the_field_names(fake_datasets):
    rows = create(id_field="qid", category_field="topic", split="validation").load()
    assert [(r.id, r.input, r.expected, r.category) for r in rows] == [
        ("a1", "Capital of Norway?", "Oslo", "geo"),
        ("a2", "Who wrote Peer Gynt?", "Ibsen", "lit"),
        ("a3", "Unknowable?", None, "geo"),
    ]
    assert rows[0].metadata == {"topic": "geo", "qid": "a1"}
    assert fake_datasets[0]["split"] == "validation"


def test_runs_record_the_hf_split(fake_datasets, tmp_path):
    from evalkit.config import RunConfig
    from evalkit.runner import run_eval

    cfg = RunConfig.model_validate(
        {
            "name": "hf",
            "dataset": {"impl": "hf", "path": "org/qa", "input_field": "question"},
            "target": {"impl": "recorded", "path": str(tmp_path / "none.jsonl")},
            "scorers": [{"impl": "latency"}],
        }
    )
    (tmp_path / "none.jsonl").write_text("")
    assert run_eval(cfg).dataset_split == "test"


def test_ids_default_to_the_row_index_and_limit_applies(fake_datasets):
    rows = create(limit=2).load()
    assert [r.id for r in rows] == ["0", "1"]


def test_version_changes_with_the_revision(fake_datasets):
    assert create(revision="abc").version() != create(revision="def").version()


def test_missing_library_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(ImportError, match="uv sync --extra hf"):
        create().load()


def test_real_library_reads_local_files_when_installed(tmp_path):
    pytest.importorskip("datasets")
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    ds = create(path="json", data_files=str(path), split="train", id_field="qid")
    assert [r.id for r in ds.load()] == ["a1", "a2", "a3"]
