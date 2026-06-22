"""
src/memory/episodic.py
----------------------
Episodic memory store — persists completed analysis runs to ChromaDB.

Written by LearningAgent after every successful workflow.
Read by ManagerAgent at the start of each new workflow.

Episode document format (embedded):
  "<feature_summary> Task: <task_type>. Question: <user_question>.
   Best model: <best_model>. Primary metric: <value>.
   Reviewer recommendation: <recommendation_summary>."

Episode metadata (flat, ChromaDB-compatible):
  sha256, n_rows, n_cols, task_type, target_dtype,
  class_imbalance, numeric_ratio, categorical_ratio, missing_ratio,
  best_model, primary_metric_value, experience_score,
  leakage_risk_score, analysis_id, created_at
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.core.logging import get_logger
from src.core.types import DatasetFingerprint
from src.ml.fingerprint import fingerprint_to_metadata

log = get_logger(__name__)


class EpisodicMemory:
    """
    Wraps the Memory MCP server for episodic (per-run) storage.

    All public methods are async and call through MCP — no direct ChromaDB.
    """

    def __init__(self, mcp: Any, settings: Any) -> None:
        self.mcp        = mcp
        self.collection = settings.memory.episodic_collection

    async def store_episode(
        self,
        fingerprint:        DatasetFingerprint,
        analysis_id:        str,
        user_question:      str,
        best_model:         str,
        primary_metric:     str,
        primary_metric_value: float,
        experience_score:   float,
        leakage_risk_score: float,
        reviewer_summary:   str,
        fe_choices:         list[str],
        best_hyperparams:   dict[str, Any],
        deployment_recs:    str,
    ) -> str:
        """
        Store a completed analysis episode.
        Returns the episode ID (= fingerprint.sha256 for exact matching).
        """
        # ── Build embeddable document ─────────────────────────────────────────
        fe_str = ", ".join(fe_choices) if fe_choices else "standard"
        document = (
            f"{fingerprint.feature_summary} "
            f"Task: {fingerprint.task_type}. "
            f"Business objective: {user_question}. "
            f"Best model: {best_model}. "
            f"Primary metric ({primary_metric}): {primary_metric_value:.4f}. "
            f"Feature engineering: {fe_str}. "
            f"Reviewer: {reviewer_summary}. "
            f"Deployment: {deployment_recs}."
        )

        # ── Build metadata (ChromaDB-safe flat dict) ──────────────────────────
        metadata = {
            **fingerprint_to_metadata(fingerprint),
            "analysis_id":          analysis_id,
            "user_question":        user_question[:500],   # truncate for safety
            "best_model":           best_model,
            "primary_metric":       primary_metric,
            "primary_metric_value": primary_metric_value,
            "experience_score":     experience_score,
            "leakage_risk_score":   leakage_risk_score,
            "reviewer_summary":     reviewer_summary[:500],
            "deployment_recs":      deployment_recs[:500],
            "created_at":           datetime.now(timezone.utc).isoformat(),
        }

        # Use SHA-256 as the document ID for exact fingerprint matching
        episode_id = await self.mcp.call_tool(
            "memory", "store_memory",
            collection=self.collection,
            document=document,
            metadata=metadata,
            id=fingerprint.sha256,
        )

        log.info(
            "episodic.stored",
            analysis_id=analysis_id,
            sha256=fingerprint.sha256[:12],
            experience_score=experience_score,
        )
        return fingerprint.sha256

    async def get_episode(self, sha256: str) -> dict[str, Any] | None:
        """Retrieve a specific episode by its fingerprint SHA-256."""
        return await self.mcp.call_tool(
            "memory", "get_by_id",
            collection=self.collection,
            id=sha256,
        )

    async def count(self) -> int:
        result = await self.mcp.call_tool(
            "memory", "count_documents",
            collection=self.collection,
        )
        return result.get("count", 0)
