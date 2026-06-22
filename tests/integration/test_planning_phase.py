"""
Integration tests: Planning phase (Validation -> Profiling -> Memory retrieval).

Uses real pandas, real fingerprinting, and real DB migrations.
MCP is partially mocked: file reads use a real temp CSV,
SQLite uses a real temp DB, memory/ChromaDB is mocked.
"""

from __future__ import annotations

import asyncio
import tempfile
import os
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_csv(tmp_path: Path, n: int = 150) -> Path:
    rng = np.random.default_rng(42)
    df  = pd.DataFrame({
        "age":    rng.integers(18, 80, n).astype(float),
        "income": rng.uniform(20000, 150000, n),
        "gender": rng.choice(["M", "F"], n),
        "target": rng.integers(0, 2, n),
    })
    fpath = tmp_path / "test_data.csv"
    df.to_csv(fpath, index=False)
    return fpath


def _make_mcp(csv_path: Path, db_path: str) -> MagicMock:
    """
    Build a semi-realistic MCP mock:
    - file server: reads the real CSV
    - sqlite server: writes to a real temp DB
    - memory server: mocked (no ChromaDB)
    """
    import aiosqlite

    mcp = MagicMock()

    async def call_tool(server, tool, **kwargs):
        if server == "file" and tool == "read_dataset":
            df = pd.read_csv(str(csv_path))
            return {
                "n_rows":  len(df),
                "n_cols":  len(df.columns),
                "columns": df.columns.tolist(),
                "schema":  {c: str(df[c].dtype) for c in df.columns},
                "records": df.to_dict(orient="records"),
                "path":    str(csv_path),
            }

        if server == "sqlite" and tool == "upsert":
            # Real SQLite write
            from src.database.migrations import init_db
            await init_db(db_path)
            async with aiosqlite.connect(db_path) as conn:
                record = kwargs.get("record", {})
                table  = kwargs.get("table", "datasets")
                import json
                cols   = list(record.keys())
                vals   = [json.dumps(v) if isinstance(v, (dict, list)) else v
                          for v in record.values()]
                ph     = ", ".join(["?"] * len(cols))
                col_s  = ", ".join(cols)
                await conn.execute(
                    f"INSERT OR REPLACE INTO {table} ({col_s}) VALUES ({ph})", vals
                )
                await conn.commit()
            return {"id": record.get("id", "test-id")}

        if server == "memory":
            if tool == "count_documents":
                return {"count": 5}  # pre-seeded
            if tool == "retrieve_similar":
                return []
            if tool == "get_by_id":
                return None
        return {}

    mcp.call_tool = AsyncMock(side_effect=call_tool)
    return mcp


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_validation_then_profiling_pipeline(tmp_path):
    """
    Full planning phase: validate -> profile.
    Verifies that the profile produced by ProfilingAgent is coherent
    with what ValidationAgent determined.
    """
    from src.agents.data_validation import DataValidationAgent
    from src.agents.dataset_profiling import DatasetProfilingAgent
    from src.core.config import Settings

    csv_path = _make_csv(tmp_path)
    db_path  = str(tmp_path / "test.db")

    from src.database.migrations import init_db
    await init_db(db_path)

    settings = Settings()
    bus      = MagicMock()
    bus.send = AsyncMock()
    mcp      = _make_mcp(csv_path, db_path)
    tid      = __import__("uuid").uuid4()

    # Step 1: Validation
    val_agent = DataValidationAgent(settings=settings, bus=bus, mcp=mcp, trace_id=tid)
    val_ctx   = {
        "dataset_path":  str(csv_path),
        "target_column": "target",
        "analysis_id":   "integ-001",
        "agent_outputs": {},
        "warnings":      [],
        "errors":        [],
    }
    val_result = await val_agent.run(val_ctx)

    assert "data_validation" in val_result["agent_outputs"]
    assert val_result.get("errors", []) == []
    task_type = val_result.get("task_type", "unknown")
    assert task_type == "classification"

    # Step 2: Profiling (receives task_type from validation)
    prof_agent = DatasetProfilingAgent(settings=settings, bus=bus, mcp=mcp, trace_id=tid)
    prof_ctx   = {
        **val_ctx,
        **val_result,
        "task_type": task_type,
    }
    prof_result = await prof_agent.run(prof_ctx)

    assert "dataset_profile" in prof_result
    profile = prof_result["dataset_profile"]
    assert profile["fingerprint"]["sha256"] != ""
    assert profile["fingerprint"]["task_type"] == "classification"
    assert "age" in profile["numeric_cols"]
    assert "income" in profile["numeric_cols"]
    assert "gender" in profile["categorical_cols"]
    assert "target" not in profile["numeric_cols"]


@pytest.mark.asyncio
async def test_migrations_idempotent(tmp_path):
    """Running migrations twice should not raise."""
    from src.database.migrations import init_db, get_schema_version
    db_path = str(tmp_path / "idempotent.db")
    await init_db(db_path)
    await init_db(db_path)   # second call — must not fail
    version = await get_schema_version(db_path)
    assert version == 1


@pytest.mark.asyncio
async def test_validation_quality_score_populated(tmp_path):
    """Quality score must be a float in [0, 100]."""
    from src.agents.data_validation import DataValidationAgent
    from src.core.config import Settings

    csv_path = _make_csv(tmp_path)
    db_path  = str(tmp_path / "qs_test.db")
    await __import__("src.database.migrations", fromlist=["init_db"]).init_db(db_path)

    settings = Settings()
    bus      = MagicMock()
    bus.send = AsyncMock()
    mcp      = _make_mcp(csv_path, db_path)

    agent  = DataValidationAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4()
    )
    result = await agent.run({
        "dataset_path":  str(csv_path),
        "target_column": "target",
        "analysis_id":   "integ-qs",
        "agent_outputs": {},
        "warnings":      [],
        "errors":        [],
    })
    qs = result["agent_outputs"]["data_validation"]["quality_score"]
    assert 0 <= qs <= 100


@pytest.mark.asyncio
async def test_profiling_fingerprint_written_to_db(tmp_path):
    """After profiling, the dataset record in DB must have a real SHA-256."""
    import aiosqlite
    from src.agents.dataset_profiling import DatasetProfilingAgent
    from src.database.migrations import init_db
    from src.core.config import Settings

    csv_path = _make_csv(tmp_path)
    db_path  = str(tmp_path / "fp_test.db")
    await init_db(db_path)

    settings = Settings()
    bus      = MagicMock()
    bus.send = AsyncMock()
    mcp      = _make_mcp(csv_path, db_path)

    agent  = DatasetProfilingAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4()
    )
    await agent.run({
        "dataset_path":  str(csv_path),
        "target_column": "target",
        "task_type":     "classification",
        "analysis_id":   "integ-fp",
        "agent_outputs": {},
        "warnings":      [],
    })

    # Check DB directly
    async with aiosqlite.connect(db_path) as conn:
        cursor = await conn.execute(
            "SELECT fingerprint_sha256 FROM datasets LIMIT 1"
        )
        row = await cursor.fetchone()

    assert row is not None
    assert len(row[0]) == 64   # SHA-256 hex digest = 64 chars
    assert row[0] != "pending"
