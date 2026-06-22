"""Unit tests: A2A message protocol."""

import pytest
from uuid import uuid4
from src.a2a.protocol import AgentMessage, TaskPayload
from src.core.enums import MessageType


def test_agent_message_defaults():
    msg = AgentMessage(
        trace_id=uuid4(),
        sender="manager",
        recipient="eda_agent",
        message_type=MessageType.TASK_ASSIGN,
        payload={"task": "run_eda"},
    )
    assert msg.sender == "manager"
    assert msg.id is not None
    assert msg.timestamp is not None


def test_task_payload_defaults():
    p = TaskPayload(task_name="eda", context={"dataset_path": "/tmp/data.csv"})
    assert p.constraints == {}
    assert p.memory_hint == []
