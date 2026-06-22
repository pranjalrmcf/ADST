"""
src/mcp/sqlite_server.py
------------------------
SQLite MCP Server — result storage tools.

All queries go through this server — agents never import SQLAlchemy directly.

Tools exposed:
  upsert(table, record)              -> {id}
  query(sql, params?)                -> list[dict]
  fetch_analysis(analysis_id)        -> full analysis dict
  fetch_agent_runs(analysis_id)      -> list of agent run dicts
  update_status(table, id, status)   -> {success}
  insert_agent_message(...)          -> {id}

Fix (2026-06-19): replaced `async with await self._get_conn()` with
`async with aiosqlite.connect(path) as conn` throughout.  The old pattern
called `await` on the connection object (starting its internal thread) and
then passed it to `async with` which called `__aenter__` -> `await self`
again, trying to start the thread a second time:
  RuntimeError: threads can only be started once
"""

from __future__ import annotations

import json
from typing import Any

import aiosqlite

from src.mcp.base_server import BaseMCPServer
from src.core.exceptions import MCPError
from src.core.logging import get_logger

log = get_logger(__name__)


class SQLiteMCPServer(BaseMCPServer):
    server_name = "sqlite"

    def __init__(self, settings: Any) -> None:
        self.db_path = settings.paths.db_path

    @property
    def tools(self) -> list[str]:
        return [
            "upsert", "query", "fetch_analysis",
            "fetch_agent_runs", "update_status",
            "insert_agent_message",
        ]

    async def call(self, tool: str, **kwargs: Any) -> Any:
        await self._validate_tool(tool)
        dispatch = {
            "upsert":               self._upsert,
            "query":                self._query,
            "fetch_analysis":       self._fetch_analysis,
            "fetch_agent_runs":     self._fetch_agent_runs,
            "update_status":        self._update_status,
            "insert_agent_message": self._insert_agent_message,
        }
        try:
            return await dispatch[tool](**kwargs)
        except MCPError:
            raise
        except Exception as exc:
            raise MCPError("sqlite", tool, str(exc)) from exc

    # ── Tool implementations ──────────────────────────────────────────────────

    async def _upsert(self, table: str, record: dict[str, Any]) -> dict[str, Any]:
        """INSERT OR REPLACE into the specified table."""
        serialised = {}
        for k, v in record.items():
            if isinstance(v, (dict, list)):
                serialised[k] = json.dumps(v)
            elif v is None or isinstance(v, (str, int, float, bool)):
                serialised[k] = v
            else:
                serialised[k] = str(v)

        cols         = list(serialised.keys())
        placeholders = ", ".join(["?"] * len(cols))
        col_str      = ", ".join(cols)
        sql          = (
            f"INSERT OR REPLACE INTO {table} ({col_str}) "
            f"VALUES ({placeholders})"
        )

        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA foreign_keys=ON")
            cursor = await conn.execute(sql, list(serialised.values()))
            await conn.commit()
            row_id = cursor.lastrowid

        log.debug("sqlite_mcp.upsert", table=table, id=record.get("id"))
        return {"id": record.get("id", row_id), "rowid": row_id}

    async def _query(
        self,
        sql: str,
        params: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute("PRAGMA journal_mode=WAL")
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(sql, params or [])
            rows   = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def _fetch_analysis(self, analysis_id: str) -> dict[str, Any]:
        rows = await self._query(
            "SELECT * FROM analyses WHERE id = ?",
            [analysis_id],
        )
        if not rows:
            raise MCPError("sqlite", "fetch_analysis",
                           f"Analysis '{analysis_id}' not found")
        row = rows[0]
        for col in ("memory_context", "learning_report"):
            if row.get(col) and isinstance(row[col], str):
                try:
                    row[col] = json.loads(row[col])
                except json.JSONDecodeError:
                    pass
        return row

    async def _fetch_agent_runs(self, analysis_id: str) -> list[dict[str, Any]]:
        rows = await self._query(
            "SELECT * FROM agent_runs WHERE analysis_id = ? ORDER BY started_at ASC",
            [analysis_id],
        )
        for row in rows:
            if row.get("self_eval_scores") and isinstance(row["self_eval_scores"], str):
                try:
                    row["self_eval_scores"] = json.loads(row["self_eval_scores"])
                except json.JSONDecodeError:
                    pass
        return rows

    async def _update_status(
        self, table: str, id: str, status: str
    ) -> dict[str, Any]:
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute(
                f"UPDATE {table} SET status = ? WHERE id = ?",
                [status, id],
            )
            await conn.commit()
        return {"success": True}

    async def _insert_agent_message(
        self,
        sender: str,
        recipient: str,
        message_type: str,
        payload: dict[str, Any],
        trace_id: str,
        agent_run_id: str | None = None,
    ) -> dict[str, Any]:
        import uuid
        from datetime import datetime, timezone
        record = {
            "id":           str(uuid.uuid4()),
            "agent_run_id": agent_run_id,
            "sender":       sender,
            "recipient":    recipient,
            "message_type": message_type,
            "payload":      json.dumps(payload),
            "trace_id":     trace_id,
            "sent_at":      datetime.now(timezone.utc).isoformat(),
        }
        return await self._upsert("agent_messages", record)