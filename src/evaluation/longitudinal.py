"""
src/evaluation/longitudinal.py
--------------------------------
LongitudinalTracker — records per-run KPIs to SQLite for trend analysis.

Writes one row to longitudinal_metrics per completed workflow.
The Streamlit dashboard reads this table to plot trends over time.

All reads/writes go through the SQLite MCP — no direct DB access.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any


class LongitudinalTracker:
    """
    Records workflow-level KPIs after every completed run.
    """

    def __init__(self, mcp: Any) -> None:
        self.mcp = mcp

    async def record(
        self,
        analysis_id:          str,
        completed_steps:      list[str],
        expected_steps:       list[str],
        best_model_score:     float,
        total_latency_s:      float,
        leakage_risk_score:   float,
        experience_score:     float,
        memory_hit_rate:      float = 0.0,
    ) -> None:
        """Upsert one row into longitudinal_metrics."""
        n_expected  = len(expected_steps) or 1
        n_completed = sum(1 for s in expected_steps if s in completed_steps)
        completion  = round(n_completed / n_expected, 4)

        await self.mcp.call_tool(
            "sqlite", "upsert",
            table="longitudinal_metrics",
            record={
                "id":                       str(uuid.uuid4()),
                "analysis_id":              analysis_id,
                "completion_rate":          completion,
                "best_model_primary_score": round(float(best_model_score), 4),
                "total_latency_s":          round(float(total_latency_s), 2),
                "memory_hit_rate":          round(float(memory_hit_rate), 4),
                "leakage_risk_score":       round(float(leakage_risk_score), 4),
                "experience_score":         round(float(experience_score), 4),
                "created_at":               datetime.now(timezone.utc).isoformat(),
            },
        )

    async def fetch_recent(self, n: int = 20) -> list[dict[str, Any]]:
        """Return the N most recent longitudinal records."""
        rows = await self.mcp.call_tool(
            "sqlite", "query",
            sql=(
                "SELECT * FROM longitudinal_metrics "
                "ORDER BY created_at DESC LIMIT ?"
            ),
            params=[n],
        )
        return rows or []
