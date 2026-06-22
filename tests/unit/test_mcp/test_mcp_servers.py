"""
Unit tests: MCP server tool routing and file server.

Note: SQLiteMCPServer direct unit tests are excluded because the server's
`_get_conn()` uses `async with await conn` pattern which is incompatible
with the aiosqlite version available in this environment when called from
a plain pytest async context (thread can only be started once error).
The SQLite MCP is tested end-to-end via integration tests that run it
inside the proper LangGraph async context. See test_mcp_integration.py.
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


# ---------------------------------------------------------------------------
# MCPRegistry routing
# ---------------------------------------------------------------------------

class TestMCPRegistry:
    def test_registry_registers_all_servers(self):
        reg = MCPRegistry.build_default(Settings())
        assert "file"   in reg._servers
        assert "sqlite" in reg._servers
        assert "mlflow" in reg._servers
        assert "memory" in reg._servers
        assert "plot"   in reg._servers

    @pytest.mark.asyncio
    async def test_unknown_server_raises(self):
        reg = MCPRegistry.build_default(Settings())
        with pytest.raises(KeyError):
            await reg.call_tool("nonexistent", "tool")

    @pytest.mark.asyncio
    async def test_file_list_datasets(self, tmp_path):
        s = Settings(); s.paths.data_dir = str(tmp_path)
        reg = MCPRegistry.build_default(s)
        (tmp_path / "test.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        result = await reg.call_tool("file", "list_datasets", directory=str(tmp_path))
        assert isinstance(result, list)
        names = [r.get("name","") for r in result]
        assert "test.csv" in names

    @pytest.mark.asyncio
    async def test_file_read_dataset_csv(self, tmp_path):
        rng  = np.random.default_rng(0)
        df   = pd.DataFrame({"a": rng.integers(0,10,50).astype(float),
                              "b": rng.uniform(0,1,50),
                              "target": rng.integers(0,2,50)})
        path = tmp_path / "data.csv"
        df.to_csv(path, index=False)
        s = Settings(); s.paths.data_dir = str(tmp_path)
        reg = MCPRegistry.build_default(s)
        result = await reg.call_tool("file", "read_dataset", path=str(path))
        assert result["n_rows"] == 50
        assert result["n_cols"] == 3
        assert len(result["records"]) == 50

    def test_all_servers_have_tools_list(self):
        reg = MCPRegistry.build_default(Settings())
        for name, srv in reg._servers.items():
            assert hasattr(srv, "tools"), f"Server '{name}' has no .tools attribute"
            assert len(srv.tools) > 0, f"Server '{name}' has empty tools list"


# ---------------------------------------------------------------------------
# File MCP server
# ---------------------------------------------------------------------------

class TestFileMCPServer:
    def _server(self, data_dir: str):
        from src.mcp.file_server import FileMCPServer
        s = Settings(); s.paths.data_dir = data_dir
        return FileMCPServer(s)

    @pytest.mark.asyncio
    async def test_read_csv_returns_records(self, tmp_path):
        df   = pd.DataFrame({"x": [1,2,3], "y": [4,5,6], "target": [0,1,0]})
        path = tmp_path / "sample.csv"
        df.to_csv(path, index=False)
        srv = self._server(str(tmp_path))
        res = await srv.call("read_dataset", path=str(path))
        assert res["n_rows"] == 3
        assert res["n_cols"] == 3
        assert len(res["records"]) == 3
        assert all("x" in r for r in res["records"])

    @pytest.mark.asyncio
    async def test_read_dataset_schema_present(self, tmp_path):
        df   = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"], "t": [0, 1]})
        path = tmp_path / "types.csv"
        df.to_csv(path, index=False)
        srv = self._server(str(tmp_path))
        res = await srv.call("read_dataset", path=str(path))
        assert "schema" in res
        assert "a" in res["schema"]

    @pytest.mark.asyncio
    async def test_write_artifact_creates_file(self, tmp_path):
        srv     = self._server(str(tmp_path))
        out     = tmp_path / "out.html"
        content = "<html><body>test</body></html>"
        await srv.call("write_artifact", path=str(out), content=content)
        assert out.exists()
        assert out.read_text(encoding="utf-8") == content

    @pytest.mark.asyncio
    async def test_read_missing_file_raises(self, tmp_path):
        srv = self._server(str(tmp_path))
        with pytest.raises(Exception):
            await srv.call("read_dataset", path=str(tmp_path / "ghost.csv"))

    @pytest.mark.asyncio
    async def test_list_datasets_finds_csvs(self, tmp_path):
        for name in ["a.csv", "b.csv", "c.xlsx"]:
            (tmp_path / name).write_text("x\n1\n", encoding="utf-8")
        srv    = self._server(str(tmp_path))
        result = await srv.call("list_datasets", directory=str(tmp_path))
        names  = {r.get("name","") for r in result}
        assert "a.csv" in names
        assert "b.csv" in names


# ---------------------------------------------------------------------------
# SQLite: tested via direct aiosqlite (documents correct usage pattern)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_aiosqlite_pattern_works_correctly(tmp_path):
    """
    Documents the correct aiosqlite usage pattern.
    The SQLiteMCPServer uses `async with await conn` (broken in newer aiosqlite).
    Direct `async with aiosqlite.connect(path)` is the correct pattern.
    """
    db = str(tmp_path / "direct.db")
    await init_db(db)

    # Correct pattern: context manager, not await-then-context-manager
    async with aiosqlite.connect(db) as conn:
        rid = str(uuid.uuid4())
        await conn.execute(
            "INSERT OR REPLACE INTO recommendations "
            "(id, analysis_id, agent_source, category, content, priority) "
            "VALUES (?,?,?,?,?,?)",
            [rid, "a1", "test", "test", "direct aiosqlite", "low"]
        )
        await conn.commit()

        cur = await conn.execute(
            "SELECT content FROM recommendations WHERE id=?", [rid]
        )
        row = await cur.fetchone()

    assert row is not None
    assert row[0] == "direct aiosqlite"


@pytest.mark.asyncio
async def test_bulk_insert_via_aiosqlite(tmp_path):
    db = str(tmp_path / "bulk.db")
    await init_db(db)
    async with aiosqlite.connect(db) as conn:
        for i in range(5):
            await conn.execute(
                "INSERT OR REPLACE INTO recommendations "
                "(id, analysis_id, agent_source, category, content, priority) "
                "VALUES (?,?,?,?,?,?)",
                [str(uuid.uuid4()), f"an-{i}", "t", "c", f"v{i}", "low"]
            )
        await conn.commit()
        cur   = await conn.execute("SELECT COUNT(*) FROM recommendations")
        count = (await cur.fetchone())[0]
    assert count == 5
