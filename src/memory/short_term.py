"""
src/memory/short_term.py
-------------------------
ShortTermMemory — in-context working memory for a single agent run.

Stores key-value pairs within a single workflow execution.
Cleared at the end of each analysis. Never persisted to disk.

Use cases:
  - Agent buffering intermediate results before writing to DB
  - Passing enriched context between sub-steps within an agent
  - Accumulating tool call results before aggregating

Unlike episodic/semantic memory this is pure Python dict — no ChromaDB,
no MCP, no I/O.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


class ShortTermMemory:
    """
    Thread-unsafe in-process key-value store for one agent's working memory.

    Typical usage:
        stm = ShortTermMemory(capacity=50)
        stm.set("eda_result", {...})
        result = stm.get("eda_result")
        stm.clear()
    """

    def __init__(self, capacity: int = 100) -> None:
        self._store:    dict[str, Any]  = {}
        self._metadata: dict[str, dict] = {}
        self._capacity  = capacity
        self._hit_count = 0
        self._miss_count = 0

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Store a value. Evicts oldest entry if over capacity."""
        if len(self._store) >= self._capacity and key not in self._store:
            oldest = next(iter(self._store))
            del self._store[oldest]
            del self._metadata[oldest]

        self._store[key] = value
        self._metadata[key] = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "ttl_seconds": ttl_seconds,
            "access_count": 0,
        }

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a value. Returns default if not found or expired."""
        if key not in self._store:
            self._miss_count += 1
            return default

        meta = self._metadata[key]
        if meta.get("ttl_seconds") is not None:
            created = datetime.fromisoformat(meta["created_at"])
            elapsed = (datetime.now(timezone.utc) - created).total_seconds()
            if elapsed > meta["ttl_seconds"]:
                del self._store[key]
                del self._metadata[key]
                self._miss_count += 1
                return default

        meta["access_count"] += 1
        self._hit_count += 1
        return self._store[key]

    def delete(self, key: str) -> bool:
        """Remove a key. Returns True if it existed."""
        if key in self._store:
            del self._store[key]
            del self._metadata[key]
            return True
        return False

    def has(self, key: str) -> bool:
        """Check if key exists (and is not expired)."""
        return self.get(key, _SENTINEL) is not _SENTINEL

    def keys(self) -> list[str]:
        """Return all live keys."""
        return list(self._store.keys())

    def clear(self) -> int:
        """Clear all entries. Returns number of entries cleared."""
        n = len(self._store)
        self._store.clear()
        self._metadata.clear()
        return n

    def size(self) -> int:
        return len(self._store)

    def stats(self) -> dict[str, Any]:
        return {
            "size":        len(self._store),
            "capacity":    self._capacity,
            "hit_count":   self._hit_count,
            "miss_count":  self._miss_count,
            "hit_rate":    round(
                self._hit_count / max(self._hit_count + self._miss_count, 1), 3
            ),
        }

    def snapshot(self) -> dict[str, Any]:
        """Return a shallow copy of the entire store (for debugging)."""
        return dict(self._store)


_SENTINEL = object()
