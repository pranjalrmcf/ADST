"""BaseMCPServer — all MCP servers inherit from this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseMCPServer(ABC):
    server_name: str = "base"

    @property
    @abstractmethod
    def tools(self) -> list[str]:
        """Return list of tool names exposed by this server."""

    @abstractmethod
    async def call(self, tool: str, **kwargs: Any) -> Any:
        """Dispatch a tool call by name."""

    async def _validate_tool(self, tool: str) -> None:
        if tool not in self.tools:
            raise ValueError(f"Unknown tool '{tool}' for server '{self.server_name}'")
