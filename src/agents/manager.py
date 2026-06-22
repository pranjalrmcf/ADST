"""
ManagerAgent -- orchestrator.

Responsibilities:
  1. Create Analysis record in DB
  2. Query memory for similar past runs (via MemoryAgent)
  3. Inject memory_context into WorkflowState
  4. Dispatch tasks to specialist agents via A2A messages
  5. Handle approval gates (CLI or Streamlit)
  6. Assemble final state after all agents complete
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from src.agents.base import BaseAgent
from src.core.enums import MessageType


class ManagerAgent(BaseAgent):
    name = "manager"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        analysis_id = str(uuid4())
        trace_id    = str(self.trace_id)

        self.log.info("manager.init", analysis_id=analysis_id)

        # 1. Persist Analysis record
        await self.call_tool("sqlite", "upsert", table="analyses", record={
            "id":           analysis_id,
            "dataset_id":   context.get("dataset_id", ""),
            "user_question": context["user_question"],
            "status":       "running",
        })

        # 2. Memory retrieval (fingerprint + semantic)
        memory_context = await self.call_tool("memory", "retrieve_similar",
            collection=self.settings.memory.episodic_collection,
            query=context["user_question"],
            k=self.settings.memory.top_k_retrieval,
        )

        self.log.info("manager.memory_retrieved", n=len(memory_context or []))

        return {
            "analysis_id":   analysis_id,
            "trace_id":      trace_id,
            "memory_context": memory_context or [],
        }

    async def request_human_approval(self, gate_name: str, summary: str, details: dict) -> str:
        """
        Presents approval gate to human.
        CLI: stdin prompt.  UI: sets state flag, Streamlit polls.
        Returns: 'approved' | 'rejected' | 'modified'
        """
        if not self.settings.workflow.human_approval_mode:
            return "approved"

        print(f"\n{'='*60}")
        print(f"  APPROVAL GATE: {gate_name}")
        print(f"  {summary}")
        print(f"{'='*60}")
        decision = input("  Decision [approve/reject/modify]: ").strip().lower()
        return decision if decision in ("approve", "reject", "modify") else "approved"
