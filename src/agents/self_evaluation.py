"""
src/agents/self_evaluation.py
------------------------------
SelfEvaluationAgent -- Learning Phase, Step 2.

Computes per-agent scorecards from the agent_outputs accumulated
in WorkflowState. Purely deterministic — no LLM.

Scoring rubric per agent:
  task_success        : 1.0 if output present and non-error, else 0.0
  output_quality      : derived from agent-specific quality signal
  tool_usage_accuracy : 1.0 if MCP calls produced expected keys
  retrieval_quality   : 1.0 if memory hints were used, 0.5 if not applicable
  reasoning_depth     : 1.0 if reasoning/recommendations present, else 0.5

Persists scorecards to agent_scorecards SQLite table.
Surfaces agent_scorecards list into WorkflowState.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger
from src.core.types import AgentScorecard

log = get_logger("self_evaluation")


class SelfEvaluationAgent(BaseAgent):
    name = "self_evaluation"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))
        agent_outputs = context.get("agent_outputs", {})

        self.log.info("self_eval.start", n_agents=len(agent_outputs))

        scorecards: list[AgentScorecard] = []

        for agent_name, output in agent_outputs.items():
            if not isinstance(output, dict):
                continue
            scorecard = _score_agent(agent_name, output, analysis_id)
            scorecards.append(scorecard)

        # Persist scorecards to SQLite
        for sc in scorecards:
            await self.call_tool("sqlite", "upsert",
                table="agent_scorecards",
                record={
                    "id":                  str(uuid.uuid4()),
                    "analysis_id":         sc.analysis_id,
                    "agent_name":          sc.agent_name,
                    "task_success":        int(sc.task_success),
                    "output_quality":      sc.output_quality,
                    "tool_usage_accuracy": sc.tool_usage_accuracy,
                    "retrieval_quality":   sc.retrieval_quality,
                    "reasoning_depth":     sc.reasoning_depth,
                    "latency_ms":          sc.latency_ms,
                    "failure_modes":       sc.failure_modes,
                    "created_at":          datetime.now(timezone.utc).isoformat(),
                },
            )

        # Compute aggregate stats
        n_successful = sum(1 for sc in scorecards if sc.task_success)
        avg_quality  = (
            sum(sc.output_quality for sc in scorecards) / len(scorecards)
            if scorecards else 0.0
        )

        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "self_evaluation",
                "success":   True,
                "artifacts": {
                    "n_agents_scored": len(scorecards),
                    "n_successful":    n_successful,
                    "avg_quality":     round(avg_quality, 3),
                },
                "reasoning": (
                    f"Scored {len(scorecards)} agents. "
                    f"{n_successful}/{len(scorecards)} succeeded. "
                    f"Avg quality: {avg_quality:.3f}."
                ),
                "warnings": [
                    f"Agent {sc.agent_name} failed"
                    for sc in scorecards if not sc.task_success
                ],
            },
        )

        self.log.info("self_eval.done",
                      n_scored=len(scorecards), avg_quality=round(avg_quality, 3))

        scorecards_dicts = [asdict(sc) for sc in scorecards]

        return {
            "agent_scorecards": scorecards_dicts,
            "agent_outputs": {
                **agent_outputs,
                "self_evaluation": {
                    "n_agents_scored": len(scorecards),
                    "n_successful":    n_successful,
                    "avg_quality":     round(avg_quality, 3),
                    "scorecards":      scorecards_dicts,
                },
            },
        }


# ---------------------------------------------------------------------------
# Pure scoring functions
# ---------------------------------------------------------------------------

def _score_agent(
    agent_name: str,
    output:     dict[str, Any],
    analysis_id: str,
) -> AgentScorecard:
    """Score one agent based on its output dict."""

    has_error    = "error" in output or output.get("pipeline_success") is False
    task_success = not has_error

    # Output quality: agent-specific signals
    quality = _compute_quality(agent_name, output)

    # Tool usage: did the output contain expected keys?
    tool_acc = _compute_tool_accuracy(agent_name, output)

    # Retrieval quality: were memory hints used / relevant?
    ret_q = _compute_retrieval_quality(agent_name, output)

    # Reasoning depth: free-text reasoning present?
    reasoning = _compute_reasoning_depth(agent_name, output)

    failure_modes: list[str] = []
    if has_error:
        failure_modes.append("task_failed")
    if quality < 0.4:
        failure_modes.append("low_output_quality")

    return AgentScorecard(
        agent_name=          agent_name,
        analysis_id=         analysis_id,
        task_success=        task_success,
        output_quality=      quality,
        tool_usage_accuracy= tool_acc,
        retrieval_quality=   ret_q,
        reasoning_depth=     reasoning,
        latency_ms=          0.0,   # not tracked at this level
        failure_modes=       failure_modes,
    )


def _compute_quality(agent_name: str, output: dict) -> float:
    """Agent-specific quality signal, 0.0–1.0."""
    if agent_name == "data_validation":
        score = output.get("quality_score", 70.0)
        return round(min(float(score) / 100.0, 1.0), 3)

    if agent_name == "dataset_profiling":
        fp = output.get("fingerprint", {})
        return 1.0 if fp.get("sha256") else 0.3

    if agent_name == "eda":
        n_plots = len(output.get("plot_ids", []))
        return min(n_plots / 4, 1.0)

    if agent_name == "feature_engineering":
        if not output.get("pipeline_success", True):
            return 0.1
        n_out = output.get("n_features_out", 0)
        n_in  = output.get("n_features_in", 1)
        return round(min(n_out / max(n_in, 1), 1.0), 3)

    if agent_name == "leakage_detection":
        risk  = float(output.get("risk_score", 0.5))
        # Lower risk = better quality (cleaner pipeline)
        return round(1.0 - min(risk, 1.0), 3)

    if agent_name == "experimentation":
        n_models = output.get("n_models_trained", 0)
        return min(n_models / 3, 1.0)

    if agent_name == "evaluation":
        score = float(output.get("best_score", 0.0) or 0.0)
        return round(min(score, 1.0), 3)

    if agent_name == "reviewer":
        rev_score = float(output.get("reviewer_score", 0.5) or 0.5)
        return round(rev_score, 3)

    if agent_name == "ml_architect":
        has_deploy  = bool(output.get("deployment_diagram"))
        has_serving = bool(output.get("serving_diagram"))
        return 1.0 if (has_deploy and has_serving) else 0.5

    if agent_name == "rca":
        n_causes = len(output.get("root_causes", []))
        n_fixes  = len(output.get("action_plan", []))
        return min((n_causes + n_fixes) / 6, 1.0)

    if agent_name == "learning":
        return round(float(output.get("experience_score", 0.5) or 0.5), 3)

    return 0.7   # default for unknown agents


def _compute_tool_accuracy(agent_name: str, output: dict) -> float:
    """Check if expected output keys are present."""
    expected: dict[str, list[str]] = {
        "data_validation":    ["quality_score", "quality_grade", "issues"],
        "dataset_profiling":  ["fingerprint", "numeric_cols", "categorical_cols"],
        "eda":                ["summary_stats", "correlation_matrix", "outlier_report"],
        "feature_engineering": ["safe_features", "n_features_out", "pipeline_success"],
        "leakage_detection":  ["risk_score", "risk_level", "final_flagged"],
        "experimentation":    ["n_models_trained", "primary_metric"],
        "evaluation":         ["best_model", "best_score", "ranked_models"],
        "reviewer":           ["overall_verdict", "dimensions", "recommendations"],
        "ml_architect":       ["deployment_diagram", "serving_diagram", "drift_detection"],
        "rca":                ["root_causes", "action_plan", "severity"],
        "learning":           ["experience_score", "episode_stored"],
    }
    keys = expected.get(agent_name, [])
    if not keys:
        return 0.8
    found = sum(1 for k in keys if k in output)
    return round(found / len(keys), 3)


def _compute_retrieval_quality(agent_name: str, output: dict) -> float:
    """Retrieval quality: 0.5 for non-memory agents, 1.0 if hints were used."""
    memory_agents = {"feature_engineering", "learning"}
    if agent_name not in memory_agents:
        return 0.8   # not applicable

    hints = output.get("memory_hints", [])
    if not hints:
        return 0.5
    applied = sum(1 for h in hints if h.get("applied", False))
    return min(0.5 + applied * 0.25, 1.0)


def _compute_reasoning_depth(agent_name: str, output: dict) -> float:
    """1.0 if agent produced recommendations or reasoning text."""
    has_recs    = bool(output.get("recommendations") or output.get("action_plan"))
    has_reason  = bool(output.get("verdict_reasoning") or output.get("rca_narrative")
                       or output.get("recommendation"))
    has_explain = bool(output.get("explanations") or output.get("findings"))

    score = sum([has_recs, has_reason, has_explain]) / 3
    return round(max(score, 0.4), 3)
