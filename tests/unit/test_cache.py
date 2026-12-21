from evalkit.cache import cache_key
from evalkit.core.registry import CACHES


def test_json_dir_cache_round_trips(tmp_path):
    cache = CACHES.create({"impl": "json_dir", "path": str(tmp_path / "c")})
    key = cache_key({"impl": "toy_bot"}, "question")
    assert cache.get(key) is None
    cache.set(key, {"output": "47 minutes"})
    again = CACHES.create({"impl": "json_dir", "path": str(tmp_path / "c")})
    assert again.get(key) == {"output": "47 minutes"}


def test_corrupt_entry_is_a_miss(tmp_path):
    cache = CACHES.create({"impl": "json_dir", "path": str(tmp_path)})
    key = cache_key("x")
    cache.set(key, {"a": 1})
    next(tmp_path.rglob("*.json")).write_text("{broken")
    assert cache.get(key) is None


def test_key_depends_on_every_part_and_not_on_dict_order():
    assert cache_key({"a": 1, "b": 2}, "q") == cache_key({"b": 2, "a": 1}, "q")
    assert cache_key({"a": 1}, "q") != cache_key({"a": 2}, "q")
    assert cache_key({"a": 1}, "q") != cache_key({"a": 1}, "q2")


def test_none_cache_never_hits():
    cache = CACHES.create({"impl": "none"})
    cache.set("k", {"a": 1})
    assert cache.get("k") is None
