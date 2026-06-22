"""Unit tests: File MCP server."""
import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import MagicMock

from src.mcp.file_server import FileMCPServer


def _make_settings(tmp_dir):
    cfg = MagicMock()
    cfg.paths.data_dir     = str(tmp_dir)
    cfg.paths.artifacts_dir = str(tmp_dir)
    return cfg


@pytest.fixture
def tmp_csv(tmp_path):
    fpath = tmp_path / "test_data.csv"
    fpath.write_text("col_a,col_b,target\n1,2.0,0\n3,4.0,1\n5,6.0,0\n")
    return fpath


@pytest.mark.asyncio
async def test_read_csv(tmp_path, tmp_csv):
    server = FileMCPServer(_make_settings(tmp_path))
    result = await server.call("read_dataset", path=str(tmp_csv))
    assert result["n_rows"] == 3
    assert result["n_cols"] == 3
    assert "col_a" in result["columns"]
    assert len(result["records"]) == 3


@pytest.mark.asyncio
async def test_read_csv_nrows(tmp_path, tmp_csv):
    server = FileMCPServer(_make_settings(tmp_path))
    result = await server.call("read_dataset", path=str(tmp_csv), nrows=2)
    assert result["n_rows"] == 2


@pytest.mark.asyncio
async def test_read_nonexistent_raises(tmp_path):
    from src.core.exceptions import MCPError
    server = FileMCPServer(_make_settings(tmp_path))
    with pytest.raises(MCPError):
        await server.call("read_dataset", path="/nonexistent/file.csv")


@pytest.mark.asyncio
async def test_write_and_read_artifact(tmp_path):
    server  = FileMCPServer(_make_settings(tmp_path))
    out_path = str(tmp_path / "subdir" / "report.txt")
    result  = await server.call("write_artifact", path=out_path, content="hello world")
    assert result["success"] is True

    read_result = await server.call("read_artifact", path=out_path)
    assert read_result["content"] == "hello world"


@pytest.mark.asyncio
async def test_list_datasets(tmp_path, tmp_csv):
    server  = FileMCPServer(_make_settings(tmp_path))
    listing = await server.call("list_datasets", directory=str(tmp_path))
    names   = [item["name"] for item in listing]
    assert "test_data.csv" in names


@pytest.mark.asyncio
async def test_unsupported_extension_raises(tmp_path):
    from src.core.exceptions import MCPError
    bad_file = tmp_path / "data.parquet"
    bad_file.write_text("fake parquet")
    server = FileMCPServer(_make_settings(tmp_path))
    with pytest.raises(MCPError):
        await server.call("read_dataset", path=str(bad_file))


def test_tools_list():
    server = FileMCPServer(MagicMock())
    assert "read_dataset" in server.tools
    assert "write_artifact" in server.tools
