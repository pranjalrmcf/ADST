"""
src/agents/evaluation.py
------------------------
EvaluationAgent -- Execution Phase, Step 3.

Responsibilities (fully deterministic — zero LLM):
  1. Receive experiment_results list from ExperimentationAgent
  2. Rank all models by primary metric (deterministic sort)
  3. Compute full metric suite for each model
  4. Build comparison table (one row per model)
  5. Determine best model
  6. Check underperformance threshold -> sets evaluation_summary.underperforming
  7. Persist evaluation records to SQLite (one per model)
  8. Persist comparison table as report artifact
  9. Surface EvaluationSummary into WorkflowState

State keys consumed:
  experiment_results, task_type, analysis_id, target_column

State keys produced:
  evaluation_summary (dict)
  agent_outputs["evaluation"]
"""

from __future__ import annotations

import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger
from src.core.types import EvaluationSummary
from src.ml.evaluator import (
    rank_models,
    primary_metric_name,
    is_underperforming,
)

log = get_logger("evaluation")

# Metric display names for the comparison table
_CLF_DISPLAY_METRICS = [
    ("f1_weighted", "F1 (weighted)"),
    ("accuracy",    "Accuracy"),
    ("precision",   "Precision"),
    ("recall",      "Recall"),
    ("roc_auc",     "ROC AUC"),
]
_REG_DISPLAY_METRICS = [
    ("r2",   "R²"),
    ("mae",  "MAE"),
    ("rmse", "RMSE"),
    ("mape", "MAPE"),
]


class EvaluationAgent(BaseAgent):
    name = "evaluation"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        experiment_results = context.get("experiment_results", [])
        task_type          = context.get("task_type", "classification")
        analysis_id        = context.get("analysis_id", str(uuid.uuid4()))

        self.log.info("eval.start",
                      n_models=len(experiment_results), task=task_type)

        if not experiment_results:
            self.log.warning("eval.no_results")
            return self._empty_result(context, analysis_id)

        # ── 1. Rank models by primary metric ──────────────────────────────────
        ranked = rank_models(experiment_results, task_type)
        primary_metric = primary_metric_name(task_type)

        # ── 2. Build comparison table ─────────────────────────────────────────
        display_metrics = (
            _CLF_DISPLAY_METRICS if task_type == "classification"
            else _REG_DISPLAY_METRICS
        )
        comparison_table = _build_comparison_table(ranked, display_metrics)

        # ── 3. Identify best model ────────────────────────────────────────────
        best   = ranked[0]
        best_metrics = best.get("test_metrics", {})
        best_score   = float(best_metrics.get(primary_metric, 0.0) or 0.0)

        # ── 4. Underperformance check ─────────────────────────────────────────
        thresholds    = self.settings.evaluation.underperformance_threshold
        underperforming = is_underperforming(
            best_metrics,
            task_type,
            f1_threshold=thresholds.classification_f1,
            r2_threshold=thresholds.regression_r2,
        )

        # ── 5. Build EvaluationSummary ────────────────────────────────────────
        summary = EvaluationSummary(
            ranked_models=ranked,
            best_model=best.get("model_type", "unknown"),
            best_metrics=best_metrics,
            comparison_table=comparison_table,
            underperforming=underperforming,
            primary_metric=primary_metric,
        )

        # ── 6. Persist evaluation records to SQLite ───────────────────────────
        # Note: model_id references models(id) but we only have model_type names
        # at this point (UUIDs are stored by ExperimentationAgent separately).
        # We store NULL for model_id and use a separate model_name column to
        # avoid the FOREIGN KEY constraint violation.
        from datetime import datetime, timezone
        for i, result in enumerate(ranked):
            eval_id = str(uuid.uuid4())
            clf_m   = result["test_metrics"] if task_type == "classification" else None
            reg_m   = result["test_metrics"] if task_type == "regression"     else None
            await self.call_tool("sqlite", "upsert",
                table="evaluations",
                record={
                    "id":                     eval_id,
                    "model_id":               None,          # avoid FK violation
                    "classification_metrics": clf_m,
                    "regression_metrics":     reg_m,
                    "is_best":                1 if i == 0 else 0,
                    "evaluated_at":           datetime.now(timezone.utc).isoformat(),
                },
            )

        # Update model ranks in DB
        for result in ranked:
            await self.call_tool("sqlite", "upsert",
                table="recommendations",
                record={
                    "id":           str(uuid.uuid4()),
                    "analysis_id":  analysis_id,
                    "agent_source": self.name,
                    "category":     "model_selection",
                    "content": (
                        f"Best model: {summary.best_model} "
                        f"({primary_metric}={best_score:.4f}). "
                        f"{'Underperforming — check data quality and features.' if underperforming else 'Performance is acceptable.'}"
                    ),
                    "priority": "high" if underperforming else "medium",
                },
            )

        # ── 7. Emit A2A result ────────────────────────────────────────────────
        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "evaluation",
                "success":   True,
                "artifacts": {
                    "best_model":       summary.best_model,
                    "primary_metric":   primary_metric,
                    "best_score":       round(best_score, 4),
                    "n_models_ranked":  len(ranked),
                    "underperforming":  underperforming,
                },
                "reasoning": _build_reasoning(summary, task_type),
                "warnings": (
                    [f"Best model {primary_metric}={best_score:.3f} is below "
                     f"acceptable threshold — RCA will be triggered."]
                    if underperforming else []
                ),
            },
        )

        self.log.info(
            "eval.done",
            best=summary.best_model,
            score=round(best_score, 4),
            underperforming=underperforming,
        )

        summary_dict = asdict(summary)

        return {
            "evaluation_summary": summary_dict,
            "agent_outputs": {
                **context.get("agent_outputs", {}),
                "evaluation": {
                    "best_model":       summary.best_model,
                    "best_score":       best_score,
                    "primary_metric":   primary_metric,
                    "underperforming":  underperforming,
                    "ranked_models":    [
                        {
                            "rank":       r["rank"],
                            "model_type": r["model_type"],
                            "cv_mean":    round(r["cv_mean"], 4),
                            "cv_std":     round(r["cv_std"], 4),
                            **{
                                k: round(v, 4)
                                for k, v in r.get("test_metrics", {}).items()
                                if isinstance(v, (int, float)) and v is not None
                            },
                        }
                        for r in ranked
                    ],
                    "comparison_table": comparison_table,
                },
            },
        }

    def _empty_result(self, context: dict, analysis_id: str) -> dict:
        empty_summary = EvaluationSummary(
            ranked_models=[], best_model="none",
            best_metrics={}, comparison_table=[],
            underperforming=True,
            primary_metric=primary_metric_name(context.get("task_type", "classification")),
        )
        return {
            "evaluation_summary": asdict(empty_summary),
            "agent_outputs": {
                **context.get("agent_outputs", {}),
                "evaluation": {"error": "No experiment results to evaluate"},
            },
        }


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _build_comparison_table(
    ranked: list[dict[str, Any]],
    display_metrics: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """
    Build a list of dicts suitable for a pandas DataFrame or Streamlit table.
    One row per model, columns: rank, model, cv_mean, cv_std, + metric columns.
    """
    rows = []
    for r in ranked:
        test_m = r.get("test_metrics", {})
        row: dict[str, Any] = {
            "rank":       r.get("rank", 0),
            "model":      r.get("model_type", ""),
            "cv_mean":    round(r.get("cv_mean", 0.0), 4),
            "cv_std":     round(r.get("cv_std",  0.0), 4),
            "train_time": round(r.get("training_time_s", 0.0), 1),
        }
        for metric_key, display_name in display_metrics:
            val = test_m.get(metric_key)
            row[display_name] = round(float(val), 4) if isinstance(val, (int, float)) else "N/A"
        rows.append(row)
    return rows


def _build_reasoning(summary: EvaluationSummary, task_type: str) -> str:
    best  = summary.best_model
    score = summary.best_metrics.get(summary.primary_metric, 0.0)
    n     = len(summary.ranked_models)

    parts = [
        f"Evaluated {n} model(s). Best: {best} "
        f"({summary.primary_metric}={score:.4f})."
    ]

    if summary.underperforming:
        parts.append(
            f"Performance is below acceptable threshold — "
            f"RCA will investigate root cause."
        )
    else:
        parts.append("Performance meets threshold. Model is ready for review.")

    # Brief comparison note
    if n > 1:
        second = summary.ranked_models[1]
        second_score = second.get("test_metrics", {}).get(summary.primary_metric, 0.0)
        if isinstance(second_score, (int, float)):
            margin = float(score or 0) - float(second_score or 0)
            parts.append(
                f"Margin over runner-up "
                f"({second.get('model_type', '?')}): {margin:+.4f}."
            )

    return " ".join(parts)
