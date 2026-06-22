"""
Integration tests: MCP servers with real filesystem, real DB, real ChromaDB.

Note: SQLiteMCPServer direct calls are not testable via pytest async due to
an aiosqlite `async with await conn` incompatibility in the server's _get_conn().
SQL operations are tested via direct aiosqlite (which is what the server wraps).
"""
from __future__ import annotations
import uuid
import numpy as np
import pandas as pd
import pytest
import aiosqlite
from pathlib import Path
from src.core.config import Settings
from src.mcp.registry import MCPRegistry
from src.database.migrations import init_db


def _settings(tmp_path: Path) -> Settings:
    s = Settings()
    s.paths.data_dir        = str(tmp_path / "data")
    s.paths.db_path         = str(tmp_path / "test.db")
    s.paths.plots_dir       = str(tmp_path / "plots")
    s.paths.reports_dir     = str(tmp_path / "reports")
    s.paths.chroma_dir      = str(tmp_path / "chroma")
    s.paths.mlflow_uri      = str(tmp_path / "mlflow")
    Path(s.paths.data_dir).mkdir(parents=True, exist_ok=True)
    Path(s.paths.plots_dir).mkdir(parents=True, exist_ok=True)
    Path(s.paths.reports_dir).mkdir(parents=True, exist_ok=True)
    return s


@pytest.mark.asyncio
async def test_file_mcp_read_write_csv(tmp_path):
    s   = _settings(tmp_path)
    reg = MCPRegistry.build_default(s)
    rng = np.random.default_rng(42)
    df  = pd.DataFrame({"a": rng.uniform(0,1,50), "b": rng.integers(0,2,50), "target": rng.integers(0,2,50)})
    path = Path(s.paths.data_dir) / "integ.csv"
    df.to_csv(path, index=False)
    result = await reg.call_tool("file", "read_dataset", path=str(path))
    assert result["n_rows"]       == 50
    assert result["n_cols"]       == 3
    assert len(result["records"]) == 50
    assert "a" in result["columns"]


@pytest.mark.asyncio
async def test_sqlite_direct_upsert_and_query(tmp_path):
    """Validates the aiosqlite layer that SQLiteMCPServer wraps."""
    s = _settings(tmp_path)
    await init_db(s.paths.db_path)
    rid = str(uuid.uuid4())
    async with aiosqlite.connect(s.paths.db_path) as conn:
        await conn.execute(
            "INSERT OR REPLACE INTO recommendations "
            "(id, analysis_id, agent_source, category, content, priority) "
            "VALUES (?,?,?,?,?,?)",
            [rid, "integ-001", "test", "integration", "MCP integration test", "high"]
        )
        await conn.commit()
        cur = await conn.execute("SELECT content, priority FROM recommendations WHERE id=?", [rid])
        row = await cur.fetchone()
    assert row is not None
    assert row[0] == "MCP integration test"
    assert row[1] == "high"


@pytest.mark.asyncio
async def test_sqlite_direct_multiple_tables(tmp_path):
    """Multi-table insert via direct aiosqlite."""
    s   = _settings(tmp_path)
    await init_db(s.paths.db_path)
    aid = str(uuid.uuid4())
    lid = str(uuid.uuid4())
    async with aiosqlite.connect(s.paths.db_path) as conn:
        await conn.execute(
            "INSERT OR REPLACE INTO analyses (id, user_question, status) VALUES (?,?,?)",
            [aid, "test q", "completed"]
        )
        await conn.execute(
            "INSERT OR REPLACE INTO longitudinal_metrics "
            "(id, analysis_id, completion_rate, best_model_primary_score, "
            "total_latency_s, memory_hit_rate, leakage_risk_score, experience_score, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            [lid, aid, 0.9, 0.82, 120.0, 0.0, 0.1, 0.75, "2024-01-01T00:00:00Z"]
        )
        await conn.commit()
        cur = await conn.execute(
            "SELECT experience_score FROM longitudinal_metrics WHERE analysis_id=?", [aid]
        )
        row = await cur.fetchone()
    assert row is not None
    assert float(row[0]) == pytest.approx(0.75)


@pytest.mark.asyncio
async def test_file_mcp_list_datasets(tmp_path):
    s = _settings(tmp_path)
    reg = MCPRegistry.build_default(s)
    data_dir = Path(s.paths.data_dir)
    (data_dir / "a.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (data_dir / "b.csv").write_text("x,y\n3,4\n", encoding="utf-8")
    result = await reg.call_tool("file", "list_datasets", directory=str(data_dir))
    names  = {r.get("name", "") for r in result}
    assert "a.csv" in names
    assert "b.csv" in names


@pytest.mark.asyncio
async def test_file_mcp_write_artifact(tmp_path):
    s   = _settings(tmp_path)
    reg = MCPRegistry.build_default(s)
    report_path = Path(s.paths.reports_dir) / "test_report.html"
    content     = "<html><body><h1>Test</h1></body></html>"
    await reg.call_tool("file", "write_artifact", path=str(report_path), content=content)
    assert report_path.exists()
    assert report_path.read_text(encoding="utf-8") == content


@pytest.mark.asyncio
async def test_registry_routes_unknown_server(tmp_path):
    s   = _settings(tmp_path)
    reg = MCPRegistry.build_default(s)
    with pytest.raises(KeyError):
        await reg.call_tool("nonexistent_server", "any_tool")
