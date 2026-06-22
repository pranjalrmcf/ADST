"""
src/evaluation/replay.py
--------------------------
ExperienceReplayEngine — identifies top-performing workflows and
extracts reusable strategy templates into semantic memory.

Templates are named patterns (e.g. "credit_risk_template") that the
ManagerAgent can partially apply when it detects a similar dataset.

Logic:
  1. Fetch recent longitudinal_metrics rows via SQLite MCP
  2. Filter to top-quartile experience_score runs
  3. For each top run: fetch the episode from episodic ChromaDB
  4. Build a StrategyTemplate document and store in semantic memory
  5. Return list of template names created

Templates are tagged category="strategy_template" in semantic memory
so the ManagerAgent's retrieval query can filter for them.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.core.logging import get_logger
from src.memory.semantic import SemanticMemory

log = get_logger("replay")


class ExperienceReplayEngine:
    def __init__(self, mcp: Any, settings: Any) -> None:
        self.mcp      = mcp
        self.settings = settings

    async def run(
        self,
        min_experience_score: float | None = None,
        top_n: int = 5,
    ) -> list[str]:
        """
        Scan recent runs, build strategy templates from top performers.

        Returns list of template names written to semantic memory.
        """
        threshold = min_experience_score or (self.settings.memory.min_experience_score + 0.2)

        # Fetch recent longitudinal rows
        rows = await self.mcp.call_tool(
            "sqlite", "query",
            sql=(
                "SELECT * FROM longitudinal_metrics "
                "WHERE experience_score >= ? "
                "ORDER BY experience_score DESC LIMIT ?"
            ),
            params=[threshold, top_n],
        )
        if not rows:
            log.info("replay.no_top_runs")
            return []

        sem_mem      = SemanticMemory(self.mcp, self.settings)
        await sem_mem.ensure_seeded()
        template_names: list[str] = []

        for row in rows:
            analysis_id = row.get("analysis_id", "")
            exp_score   = float(row.get("experience_score", 0.0))
            leak_score  = float(row.get("leakage_risk_score", 0.0))
            model_score = float(row.get("best_model_primary_score", 0.0))

            # Try to get episodic detail
            ep_detail = await self._fetch_episode_detail(analysis_id)
            if not ep_detail:
                continue

            meta      = ep_detail.get("metadata", {})
            task_type = meta.get("task_type", "unknown")
            best_model= meta.get("best_model", "unknown")
            n_rows    = meta.get("n_rows", 0)
            n_cols    = meta.get("n_cols", 0)

            template_name = _derive_template_name(task_type, best_model, meta)

            document = (
                f"Strategy template: {template_name}. "
                f"Task: {task_type}. "
                f"Best model: {best_model} (primary score={model_score:.3f}). "
                f"Dataset shape: {n_rows} rows x {n_cols} cols. "
                f"Leakage risk: {leak_score:.2f}. "
                f"Experience score: {exp_score:.3f}. "
                f"Original objective: {meta.get('user_question', '')[:200]}. "
                f"Reviewer summary: {meta.get('reviewer_summary', '')[:200]}."
            )

            template_meta = {
                "category":       "strategy_template",
                "template_name":  template_name,
                "task_type":      task_type,
                "best_model":     best_model,
                "experience_score": exp_score,
                "n_rows":         int(n_rows),
                "n_cols":         int(n_cols),
                "created_at":     datetime.now(timezone.utc).isoformat(),
            }

            tid = await sem_mem.store_strategy_template(
                template_name=template_name,
                document=document,
                metadata=template_meta,
            )
            template_names.append(template_name)
            log.info("replay.template_stored",
                     name=template_name, score=exp_score, tid=tid)

        return template_names

    async def _fetch_episode_detail(self, analysis_id: str) -> dict | None:
        """Try to retrieve episode from episodic memory by analysis_id."""
        try:
            results = await self.mcp.call_tool(
                "memory", "retrieve_similar",
                collection=self.settings.memory.episodic_collection,
                query=f"analysis_id {analysis_id}",
                k=1,
                filters={"analysis_id": analysis_id},
            )
            if results:
                return results[0]
        except Exception:
            pass
        return None


def _derive_template_name(
    task_type: str,
    best_model: str,
    meta: dict,
) -> str:
    """Derive a human-readable template name from episode metadata."""
    question = meta.get("user_question", "").lower()

    # Domain heuristics
    if any(w in question for w in ["credit", "loan", "default", "mortgage"]):
        domain = "credit_risk"
    elif any(w in question for w in ["churn", "retention", "cancel", "subscription"]):
        domain = "churn"
    elif any(w in question for w in ["fraud", "anomaly", "suspicious"]):
        domain = "fraud_detection"
    elif any(w in question for w in ["price", "cost", "revenue", "sales", "demand"]):
        domain = "demand_forecast"
    elif any(w in question for w in ["quality", "defect", "manufacturing", "sensor"]):
        domain = "manufacturing_quality"
    else:
        domain = task_type

    model_short = {
        "xgboost":             "xgb",
        "random_forest":       "rf",
        "logistic_regression": "lr",
        "xgboost_regressor":   "xgbr",
        "random_forest_regressor": "rfr",
        "linear_regression":   "ridge",
    }.get(best_model, best_model[:6])

    return f"{domain}_{model_short}_template"
