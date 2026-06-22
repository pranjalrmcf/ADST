"""
MCPRegistry — discovers all servers and routes call_tool() to the right one.
Agents call registry.call_tool(server, tool, **kwargs) — nothing else.
"""

from __future__ import annotations

from typing import Any

from src.mcp.base_server import BaseMCPServer
from src.core.logging import get_logger

log = get_logger(__name__)


class MCPRegistry:
    def __init__(self) -> None:
        self._servers: dict[str, BaseMCPServer] = {}

    def register(self, server: BaseMCPServer) -> None:
        self._servers[server.server_name] = server
        log.info("mcp.registered", server=server.server_name, tools=server.tools)

    async def call_tool(self, server: str, tool: str, **kwargs: Any) -> Any:
        if server not in self._servers:
            raise KeyError(f"No MCP server registered for '{server}'")
        srv = self._servers[server]
        log.debug("mcp.call", server=server, tool=tool)
        return await srv.call(tool, **kwargs)

    @classmethod
    def build_default(cls, settings: Any) -> "MCPRegistry":
        """Construct and register all default servers."""
        from src.mcp.file_server   import FileMCPServer
        from src.mcp.sqlite_server import SQLiteMCPServer
        from src.mcp.mlflow_server import MLflowMCPServer
        from src.mcp.memory_server import MemoryMCPServer
        from src.mcp.plot_server   import PlotMCPServer

        registry = cls()
        registry.register(FileMCPServer(settings))
        registry.register(SQLiteMCPServer(settings))
        registry.register(MLflowMCPServer(settings))
        registry.register(MemoryMCPServer(settings))
        registry.register(PlotMCPServer(settings))
        return registry
