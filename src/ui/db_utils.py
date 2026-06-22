"""
src/ui/db_utils.py
-------------------
Synchronous DB query helpers for Streamlit pages.

Streamlit runs synchronously; these functions wrap async DB calls
using asyncio.run() so pages can query the DB without async/await.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import aiosqlite


def _run(coro):
    """Run a coroutine from synchronous Streamlit context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                return ex.submit(asyncio.run, coro).result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


def get_db_path() -> str:
    from src.core.config import get_settings
    return get_settings().paths.db_path


def ensure_db() -> None:
    """Create tables if DB file doesn't exist yet."""
    db_path = get_db_path()
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    async def _init():
        from src.database.migrations import init_db
        await init_db(db_path)

    _run(_init())


def query(sql: str, params: list | None = None) -> list[dict[str, Any]]:
    """Execute a SELECT and return list of row dicts."""
    async def _q():
        async with aiosqlite.connect(get_db_path()) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(sql, params or [])
            rows   = await cursor.fetchall()
            return [dict(r) for r in rows]

    try:
        return _run(_q())
    except Exception:
        return []


def _parse_json_cols(row: dict, cols: list[str]) -> dict:
    """Deserialise JSON columns in a row dict."""
    for col in cols:
        if col in row and isinstance(row[col], str):
            try:
                row[col] = json.loads(row[col])
            except (json.JSONDecodeError, TypeError):
                pass
    return row


def get_analyses(limit: int = 20) -> list[dict]:
    rows = query(
        "SELECT * FROM analyses ORDER BY started_at DESC LIMIT ?", [limit]
    )
    return [_parse_json_cols(r, ["memory_context", "learning_report"]) for r in rows]


def get_analysis(analysis_id: str) -> dict | None:
    rows = query("SELECT * FROM analyses WHERE id = ?", [analysis_id])
    if not rows:
        return None
    return _parse_json_cols(rows[0], ["memory_context", "learning_report"])


def get_agent_runs(analysis_id: str) -> list[dict]:
    return query(
        "SELECT * FROM agent_runs WHERE analysis_id = ? ORDER BY started_at",
        [analysis_id],
    )


def get_agent_messages(trace_id: str, limit: int = 200) -> list[dict]:
    rows = query(
        "SELECT * FROM agent_messages WHERE trace_id = ? ORDER BY sent_at LIMIT ?",
        [trace_id, limit],
    )
    return [_parse_json_cols(r, ["payload"]) for r in rows]


def get_experiments(analysis_id: str) -> list[dict]:
    return query(
        "SELECT e.*, m.cv_score, m.artifact_path FROM experiments e "
        "LEFT JOIN models m ON m.experiment_id = e.id "
        "WHERE e.analysis_id = ? ORDER BY e.started_at",
        [analysis_id],
    )


def get_evaluations(analysis_id: str) -> list[dict]:
    return query(
        "SELECT ev.*, m.name as model_name FROM evaluations ev "
        "JOIN models m ON m.id = ev.model_id "
        "JOIN experiments ex ON ex.id = m.experiment_id "
        "WHERE ex.analysis_id = ? ORDER BY ev.evaluated_at",
        [analysis_id],
    )


def get_leakage_report(analysis_id: str) -> dict | None:
    rows = query(
        "SELECT * FROM leakage_reports WHERE analysis_id = ? "
        "ORDER BY created_at DESC LIMIT 1",
        [analysis_id],
    )
    if not rows:
        return None
    return _parse_json_cols(rows[0], ["flagged_features", "explanations"])


def get_recommendations(analysis_id: str) -> list[dict]:
    return query(
        "SELECT * FROM recommendations WHERE analysis_id = ? "
        "ORDER BY priority DESC, created_at DESC",
        [analysis_id],
    )


def get_plots(analysis_id: str) -> list[dict]:
    return query(
        "SELECT * FROM plots WHERE analysis_id = ? ORDER BY created_at",
        [analysis_id],
    )


def get_longitudinal(limit: int = 50) -> list[dict]:
    return query(
        "SELECT * FROM longitudinal_metrics ORDER BY created_at DESC LIMIT ?",
        [limit],
    )


def get_agent_scorecards(analysis_id: str) -> list[dict]:
    return query(
        "SELECT * FROM agent_scorecards WHERE analysis_id = ? ORDER BY created_at",
        [analysis_id],
    )


def get_datasets(limit: int = 20) -> list[dict]:
    return query(
        "SELECT * FROM datasets ORDER BY created_at DESC LIMIT ?", [limit]
    )
