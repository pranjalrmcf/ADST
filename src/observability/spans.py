"""
src/observability/spans.py
---------------------------
Span helper utilities for agent and tool call tracing.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from src.observability.otel_setup import get_tracer


@asynccontextmanager
async def agent_span(agent_name: str, analysis_id: str = ""):
    """Context manager that wraps an agent execution in an OTel span."""
    tracer = get_tracer("adst.agents")
    try:
        with tracer.start_as_current_span(
            f"agent.{agent_name}",
            attributes={"agent.name": agent_name, "analysis.id": analysis_id},
        ):
            yield
    except AttributeError:
        yield  # no-op tracer


@asynccontextmanager
async def tool_span(server: str, tool: str, agent_name: str = ""):
    """Context manager for MCP tool call spans."""
    tracer = get_tracer("adst.mcp")
    try:
        with tracer.start_as_current_span(
            f"mcp.{server}.{tool}",
            attributes={"mcp.server": server, "mcp.tool": tool, "agent.name": agent_name},
        ):
            yield
    except AttributeError:
        yield
