"""
A2A message protocol -- typed Pydantic envelopes.
Every inter-agent message passes through this schema.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from src.core.enums import MessageType


class AgentMessage(BaseModel):
    id:           UUID        = Field(default_factory=uuid4)
    trace_id:     UUID
    sender:       str
    recipient:    str
    message_type: MessageType
    payload:      dict[str, Any]
    timestamp:    datetime    = Field(default_factory=datetime.utcnow)
    parent_id:    UUID | None = None


class TaskPayload(BaseModel):
    task_name:   str
    context:     dict[str, Any]
    constraints: dict[str, Any] = {}
    memory_hint: list[dict[str, Any]] = []


class TaskResultPayload(BaseModel):
    task_name:  str
    success:    bool
    artifacts:  dict[str, Any]
    reasoning:  str
    warnings:   list[str] = []
    latency_ms: float = 0.0


class ApprovalRequestPayload(BaseModel):
    gate_name:   str
    summary:     str
    details:     dict[str, Any]
    options:     list[str] = ["approve", "reject", "modify"]


class ApprovalResponsePayload(BaseModel):
    gate_name:   str
    decision:    str    # ApprovalDecision value
    notes:       str = ""
