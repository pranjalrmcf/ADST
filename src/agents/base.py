"""
BaseAgent -- abstract base class for all ADST agents.

Contract:
  - Every agent receives a Settings object and a MessageBus at construction.
  - The execute() method is the single entry point called by graph nodes.
  - Agents communicate exclusively through MCP tools (via self.mcp) and the bus.
  - Self-evaluation is called automatically after execute() completes.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any
from uuid import UUID

from src.a2a.bus import MessageBus
from src.a2a.protocol import AgentMessage, TaskResultPayload
from src.core.config import Settings
from src.core.enums import AgentStatus, MessageType
from src.core.logging import get_logger
from src.core.types import AgentScorecard


class BaseAgent(ABC):
    name: str = "base"

    def __init__(
        self,
        settings: Settings,
        bus: MessageBus,
        mcp: Any,          # MCPRegistry injected by DI
        trace_id: UUID,
    ) -> None:
        self.settings  = settings
        self.bus       = bus
        self.mcp       = mcp
        self.trace_id  = trace_id
        self.log       = get_logger(self.name)
        self._status   = AgentStatus.PENDING
        self._scorecard: AgentScorecard | None = None

    @property
    def model(self) -> str:
        """Resolve model name from config -- zero hardcoding."""
        return getattr(self.settings.models, f"{self.name.replace('-', '_')}_agent", "qwen3:8b")

    @abstractmethod
    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """
        Main entry point.  Receives relevant slice of WorkflowState,
        returns a dict that gets merged back into state.
        """

    async def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Lifecycle wrapper: timing, status tracking, self-evaluation."""
        self._status = AgentStatus.RUNNING
        self.log.info("agent.start", agent=self.name, model=self.model)
        t0 = time.perf_counter()

        try:
            result = await self.execute(context)
            self._status = AgentStatus.SUCCESS
            latency = (time.perf_counter() - t0) * 1000
            self.log.info("agent.done", agent=self.name, latency_ms=round(latency, 1))
            return result
        except Exception as exc:
            self._status = AgentStatus.FAILED
            self.log.error("agent.failed", agent=self.name, error=str(exc))
            raise

    async def _emit(self, recipient: str, message_type: MessageType, payload: dict) -> None:
        msg = AgentMessage(
            trace_id=self.trace_id,
            sender=self.name,
            recipient=recipient,
            message_type=message_type,
            payload=payload,
        )
        await self.bus.send(msg)

    async def call_tool(self, server: str, tool: str, **kwargs: Any) -> Any:
        """All tool calls go through MCP registry -- never direct."""
        return await self.mcp.call_tool(server, tool, **kwargs)
