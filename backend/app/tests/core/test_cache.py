"""Tests for the shared Redis JSON cache (app/core/cache.py)."""

import pytest
import redis

from app.core import cache


class _DownRedis:
    """A Redis client whose every call fails, as when Redis is unreachable."""

    def get(self, key: str) -> None:
        raise redis.ConnectionError("down")

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        raise redis.ConnectionError("down")

    def delete(self, *keys: str) -> None:
        raise redis.ConnectionError("down")


class TestGetOrSetJson:
    def test_miss_loads_and_caches(self, isolated_cache) -> None:
        value = cache.get_or_set_json("k", 60, lambda: {"a": 1})

        assert value == {"a": 1}
        assert isolated_cache.store == {"k": '{"a": 1}'}

    def test_hit_skips_the_loader(self, isolated_cache) -> None:
        isolated_cache.store["k"] = '{"a": 2}'

        def loader_must_not_run() -> dict:
            raise AssertionError("loaded on a cache hit")

        assert cache.get_or_set_json("k", 60, loader_must_not_run) == {"a": 2}

    def test_unreadable_entry_is_reloaded_and_overwritten(self, isolated_cache) -> None:
        isolated_cache.store["k"] = "not json"

        assert cache.get_or_set_json("k", 60, lambda: [1]) == [1]
        assert isolated_cache.store["k"] == "[1]"

    def test_redis_down_falls_back_to_the_loader(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cache, "_redis", _DownRedis())

        assert cache.get_or_set_json("k", 60, lambda: "fresh") == "fresh"

    def test_failed_read_skips_the_write(self, monkeypatch: pytest.MonkeyPatch) -> None:
        writes: list[str] = []

        class _ReadFails(_DownRedis):
            def set(self, key: str, value: str, ex: int | None = None) -> None:
                writes.append(key)

        monkeypatch.setattr(cache, "_redis", _ReadFails())

        assert cache.get_or_set_json("k", 60, lambda: "fresh") == "fresh"
        assert writes == []

    def test_loader_error_propagates_and_caches_nothing(self, isolated_cache) -> None:
        def failing() -> None:
            raise LookupError("not found")

        with pytest.raises(LookupError):
            cache.get_or_set_json("k", 60, failing)
        assert isolated_cache.store == {}


class TestDelete:
    def test_drops_the_keys(self, isolated_cache) -> None:
        isolated_cache.store.update({"a": "1", "b": "2", "c": "3"})

        cache.delete("a", "b")

        assert isolated_cache.store == {"c": "3"}

    def test_redis_down_is_swallowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cache, "_redis", _DownRedis())

        cache.delete("a")

    def test_no_keys_is_a_no_op(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cache, "_redis", _DownRedis())

        cache.delete()
