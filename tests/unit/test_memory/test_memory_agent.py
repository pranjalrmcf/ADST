"""Unit tests: MemoryAgent."""
from __future__ import annotations
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.memory_agent import MemoryAgent
from src.core.config import Settings


def _make_agent() -> MemoryAgent:
    settings = Settings()
    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock()
    mcp.call_tool = AsyncMock(side_effect=lambda s, t, **kw: (
        {"n_rows": 100, "n_cols": 5, "columns": ["a","b","target"],
         "schema": {"a":"float64","b":"float64","target":"int64"},
         "records": [{"a":0.5,"b":0.3,"target":0}]*100, "path":"/tmp/d.csv"}
        if s == "file" else []
    ))
    return MemoryAgent(settings=settings, bus=bus, mcp=mcp,
                       trace_id=__import__("uuid").uuid4())


def _ctx():
    return {
        "dataset_path":  "/tmp/d.csv",
        "target_column": "target",
        "task_type":     "classification",
        "user_question": "predict outcome",
        "analysis_id":   "mem-001",
        "agent_outputs": {},
    }


@pytest.mark.asyncio
async def test_memory_agent_returns_context():
    agent  = _make_agent()
    result = await agent.run(_ctx())
    assert "memory_context"    in result
    assert "strategy_template" in result
    assert isinstance(result["memory_context"], list)


@pytest.mark.asyncio
async def test_memory_agent_handles_file_failure():
    """When file MCP fails, agent should fall back gracefully."""
    settings = Settings()
    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock()

    call_count = {"n": 0}
    async def partially_fail(server, tool, **kw):
        call_count["n"] += 1
        if server == "file":
            raise Exception("file not found")
        # Memory retrieve returns empty list gracefully
        return []

    mcp.call_tool = AsyncMock(side_effect=partially_fail)
    agent = MemoryAgent(settings=settings, bus=bus, mcp=mcp,
                        trace_id=__import__("uuid").uuid4())
    result = await agent.run(_ctx())
    # Must not crash; memory_context is empty but present
    assert "memory_context" in result
    assert isinstance(result["memory_context"], list)


@pytest.mark.asyncio
async def test_memory_agent_output_keys():
    agent  = _make_agent()
    result = await agent.run(_ctx())
    ma_out = result["agent_outputs"]["memory_agent"]
    assert "n_retrieved"       in ma_out
    assert "fp_hit"            in ma_out
    assert "strategy_template" in ma_out
