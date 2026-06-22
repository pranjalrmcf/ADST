"""Unit tests: ShortTermMemory."""
from __future__ import annotations
import time
import pytest
from src.memory.short_term import ShortTermMemory


class TestShortTermMemoryBasics:
    def test_set_and_get(self):
        stm = ShortTermMemory()
        stm.set("key", "value")
        assert stm.get("key") == "value"

    def test_get_missing_returns_default(self):
        stm = ShortTermMemory()
        assert stm.get("missing") is None
        assert stm.get("missing", "fallback") == "fallback"

    def test_has_returns_true_when_present(self):
        stm = ShortTermMemory()
        stm.set("k", 1)
        assert stm.has("k")
        assert not stm.has("nope")

    def test_delete_removes_key(self):
        stm = ShortTermMemory()
        stm.set("k", 42)
        assert stm.delete("k") is True
        assert stm.get("k") is None

    def test_delete_missing_returns_false(self):
        stm = ShortTermMemory()
        assert stm.delete("ghost") is False

    def test_size_tracks_entries(self):
        stm = ShortTermMemory()
        assert stm.size() == 0
        stm.set("a", 1)
        stm.set("b", 2)
        assert stm.size() == 2
        stm.delete("a")
        assert stm.size() == 1

    def test_clear_removes_all(self):
        stm = ShortTermMemory()
        stm.set("a", 1); stm.set("b", 2); stm.set("c", 3)
        n = stm.clear()
        assert n == 3
        assert stm.size() == 0

    def test_keys_returns_all_keys(self):
        stm = ShortTermMemory()
        stm.set("x", 1); stm.set("y", 2)
        assert set(stm.keys()) == {"x", "y"}

    def test_snapshot_contains_all_keys(self):
        stm = ShortTermMemory()
        stm.set("a", [1, 2, 3])
        stm.set("b", "hello")
        snap = stm.snapshot()
        assert "a" in snap
        assert "b" in snap
        assert snap["a"] == [1, 2, 3]


class TestCapacityEviction:
    def test_evicts_oldest_at_capacity(self):
        stm = ShortTermMemory(capacity=3)
        stm.set("a", 1); stm.set("b", 2); stm.set("c", 3)
        stm.set("d", 4)   # should evict "a" (oldest)
        assert stm.get("a") is None
        assert stm.get("d") == 4

    def test_overwrite_does_not_evict(self):
        stm = ShortTermMemory(capacity=2)
        stm.set("a", 1); stm.set("b", 2)
        stm.set("a", 99)   # overwrite, not new key
        assert stm.size() == 2
        assert stm.get("a") == 99


class TestTTL:
    def test_expired_key_returns_default(self):
        stm = ShortTermMemory()
        stm.set("k", "val", ttl_seconds=1)
        assert stm.get("k") == "val"
        # Manually expire by patching metadata
        stm._metadata["k"]["created_at"] = "2000-01-01T00:00:00+00:00"
        assert stm.get("k") is None   # should be expired

    def test_non_expired_key_accessible(self):
        stm = ShortTermMemory()
        stm.set("k", "val", ttl_seconds=3600)
        assert stm.get("k") == "val"


class TestStats:
    def test_hit_miss_counts(self):
        stm = ShortTermMemory()
        stm.set("a", 1)
        stm.get("a")      # hit
        stm.get("a")      # hit
        stm.get("missing") # miss
        s = stm.stats()
        assert s["hit_count"]  == 2
        assert s["miss_count"] == 1
        assert s["hit_rate"]   == pytest.approx(2/3, abs=0.01)

    def test_stats_initial_state(self):
        stm = ShortTermMemory(capacity=10)
        s   = stm.stats()
        assert s["size"]     == 0
        assert s["capacity"] == 10
        assert s["hit_count"] == 0
