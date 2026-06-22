"""
src/agents/memory_agent.py
---------------------------
MemoryAgent — pre-Planning Phase helper.

Called by the Manager (or as a first node) to enrich the initial
WorkflowState with retrieved memory context before the main pipeline runs.

Responsibilities:
  1. Compute a lightweight dataset fingerprint from shape + dtypes
  2. Query episodic memory for semantically similar past runs
  3. Query semantic memory for domain-specific best practices
  4. Surface results as memory_context + strategy_template into state
  5. Emit a summary A2A message to manager

This agent does NOT modify the dataset or run any ML.
It is entirely read-only and deterministic (no LLM calls).

State keys consumed:  dataset_path, target_column, task_type,
                      user_question, analysis_id

State keys produced:  memory_context (list[dict]),
                      strategy_template (dict | None),
                      agent_outputs["memory_agent"]
"""

from __future__ import annotations

import uuid
from typing import Any

import pandas as pd

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger
from src.core.types import DatasetFingerprint
from src.memory.retriever import MemoryRetriever
from src.ml.fingerprint import compute_fingerprint

log = get_logger("memory_agent")


class MemoryAgent(BaseAgent):
    name = "memory_agent"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        dataset_path  = context.get("dataset_path", "")
        target_col    = context.get("target_column", "")
        task_type     = context.get("task_type", "classification")
        user_question = context.get("user_question", "")
        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))
        agent_outputs = context.get("agent_outputs", {})

        self.log.info("memory_agent.start", task=task_type)

        # ── 1. Light fingerprint from raw file ────────────────────────────────
        fingerprint: DatasetFingerprint | None = None
        try:
            raw = await self.call_tool("file", "read_dataset", path=dataset_path)
            df  = pd.DataFrame(raw.get("records", []))
            if not df.empty and target_col in df.columns:
                fingerprint = compute_fingerprint(df, target_col, task_type)
        except Exception as exc:
            self.log.warning("memory_agent.fingerprint_failed", error=str(exc)[:80])
            fingerprint = _null_fingerprint(task_type)

        if fingerprint is None:
            fingerprint = _null_fingerprint(task_type)

        # ── 2. Retrieve from memory ───────────────────────────────────────────
        retriever = MemoryRetriever(self.mcp, self.settings)
        memories  = await retriever.retrieve(
            fingerprint=fingerprint,
            user_question=user_question,
            task_type=task_type,
        )

        memory_context = [
            {
                "document":        m.document,
                "metadata":        m.metadata,
                "combined_score":  m.combined_score,
                "fp_match":        m.fp_match,
                "experience_score": m.experience_score,
            }
            for m in memories
        ]

        # ── 3. Extract strategy template if available ─────────────────────────
        strategy_template: dict | None = None
        for mem in memories:
            if mem.metadata.get("category") == "strategy_template":
                strategy_template = mem.metadata
                break

        fp_hit = any(m.fp_match for m in memories)

        # ── 4. Emit A2A summary ───────────────────────────────────────────────
        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "memory_agent",
                "success":   True,
                "artifacts": {
                    "n_retrieved":       len(memory_context),
                    "fp_hit":            fp_hit,
                    "strategy_template": strategy_template is not None,
                },
                "reasoning": (
                    f"Retrieved {len(memory_context)} memory item(s). "
                    f"Fingerprint match: {fp_hit}. "
                    f"Strategy template: {'found' if strategy_template else 'none'}."
                ),
                "warnings": [],
            },
        )

        self.log.info("memory_agent.done",
                      n=len(memory_context), fp_hit=fp_hit,
                      template=strategy_template is not None)

        return {
            "memory_context":    memory_context,
            "strategy_template": strategy_template,
            "agent_outputs": {
                **agent_outputs,
                "memory_agent": {
                    "n_retrieved":       len(memory_context),
                    "fp_hit":            fp_hit,
                    "strategy_template": strategy_template,
                    "fingerprint_sha":   fingerprint.sha256[:12] if fingerprint.sha256 else "",
                },
            },
        }


def _null_fingerprint(task_type: str) -> DatasetFingerprint:
    return DatasetFingerprint(
        sha256="", n_rows=0, n_cols=0, task_type=task_type,
        target_dtype="", class_imbalance=0.0,
        numeric_ratio=0.0, categorical_ratio=0.0,
        missing_ratio=0.0, feature_summary="",
    )
