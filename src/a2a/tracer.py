"""
Message tracer -- writes every AgentMessage to SQLite for replay and debugging.
"""

from __future__ import annotations

from src.a2a.protocol import AgentMessage
from src.core.logging import get_logger

log = get_logger(__name__)


class MessageTracer:
    """Persists messages to the agent_messages table via the DB repository."""

    def __init__(self, repo: Any) -> None:  # repo: AgentMessageRepository
        self._repo = repo

    async def record(self, message: AgentMessage) -> None:
        try:
            await self._repo.insert(
                agent_run_id=None,           # resolved by manager after run creation
                sender=message.sender,
                recipient=message.recipient,
                message_type=message.message_type.value,
                payload=message.payload,
                trace_id=str(message.trace_id),
            )
        except Exception as exc:
            log.warning("tracer.record_failed", error=str(exc))
