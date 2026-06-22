"""
In-process async message bus.
Agents push to and pop from per-recipient queues.
All messages are persisted to SQLite via the tracer.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Callable, Coroutine, Any

from src.a2a.protocol import AgentMessage
from src.core.logging import get_logger

log = get_logger(__name__)


class MessageBus:
    """Async in-process message bus backed by asyncio.Queue per recipient."""

    def __init__(self) -> None:
        self._queues: dict[str, asyncio.Queue[AgentMessage]] = defaultdict(asyncio.Queue)
        self._subscribers: dict[str, list[Callable]] = defaultdict(list)
        self._history: list[AgentMessage] = []

    async def send(self, message: AgentMessage) -> None:
        log.debug("bus.send", sender=message.sender, recipient=message.recipient,
                  type=message.message_type)
        self._history.append(message)
        await self._queues[message.recipient].put(message)
        for callback in self._subscribers.get(message.recipient, []):
            await callback(message)

    async def receive(self, recipient: str, timeout: float | None = None) -> AgentMessage:
        if timeout is not None:
            return await asyncio.wait_for(self._queues[recipient].get(), timeout=timeout)
        return await self._queues[recipient].get()

    def subscribe(self, recipient: str, callback: Callable) -> None:
        self._subscribers[recipient].append(callback)

    def get_history(self, trace_id: str | None = None) -> list[AgentMessage]:
        if trace_id is None:
            return list(self._history)
        return [m for m in self._history if str(m.trace_id) == trace_id]


# Module-level singleton -- replaced by DI in tests
_bus: MessageBus | None = None


def get_bus() -> MessageBus:
    global _bus
    if _bus is None:
        _bus = MessageBus()
    return _bus
