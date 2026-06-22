"""
src/evaluation/agent_evaluator.py
-----------------------------------
AgentEvaluator — standalone quality rubric for a single agent's output.

Used by SelfEvaluationAgent as a pure-function helper.
Scores are deterministic: no LLM, no randomness.

Public API
----------
  evaluate_agent(agent_name, output, analysis_id) -> AgentScorecard
  batch_evaluate(agent_outputs, analysis_id)       -> list[AgentScorecard]
  aggregate_scorecards(scorecards)                  -> AggregateScore
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.types import AgentScorecard
from src.agents.self_evaluation import _score_agent


@dataclass
class AggregateScore:
    n_agents:          int
    n_successful:      int
    avg_quality:       float
    avg_tool_accuracy: float
    avg_reasoning:     float
    failure_rate:      float
    failing_agents:    list[str] = field(default_factory=list)
    top_agent:         str       = ""
    bottom_agent:      str       = ""


def evaluate_agent(
    agent_name:  str,
    output:      dict[str, Any],
    analysis_id: str,
) -> AgentScorecard:
    """
    Evaluate a single agent's output using the canonical rubric.

    Delegates to the pure _score_agent function in self_evaluation.py
    so scoring logic is defined exactly once.
    """
    return _score_agent(agent_name, output, analysis_id)


def batch_evaluate(
    agent_outputs: dict[str, Any],
    analysis_id:   str,
) -> list[AgentScorecard]:
    """
    Score all agents in agent_outputs dict.
    Skips non-dict values (safety guard).
    """
    scorecards: list[AgentScorecard] = []
    for name, output in agent_outputs.items():
        if isinstance(output, dict):
            scorecards.append(evaluate_agent(name, output, analysis_id))
    return scorecards


def aggregate_scorecards(
    scorecards: list[AgentScorecard],
) -> AggregateScore:
    """
    Compute aggregate statistics across all agent scorecards.
    """
    if not scorecards:
        return AggregateScore(
            n_agents=0, n_successful=0, avg_quality=0.0,
            avg_tool_accuracy=0.0, avg_reasoning=0.0, failure_rate=0.0,
        )

    n          = len(scorecards)
    successful = [sc for sc in scorecards if sc.task_success]
    failing    = [sc.agent_name for sc in scorecards if not sc.task_success]

    avg_q  = sum(sc.output_quality    for sc in scorecards) / n
    avg_ta = sum(sc.tool_usage_accuracy for sc in scorecards) / n
    avg_r  = sum(sc.reasoning_depth   for sc in scorecards) / n

    sorted_by_q = sorted(scorecards, key=lambda s: s.output_quality, reverse=True)
    top    = sorted_by_q[0].agent_name  if sorted_by_q else ""
    bottom = sorted_by_q[-1].agent_name if sorted_by_q else ""

    return AggregateScore(
        n_agents=n,
        n_successful=len(successful),
        avg_quality=round(avg_q, 4),
        avg_tool_accuracy=round(avg_ta, 4),
        avg_reasoning=round(avg_r, 4),
        failure_rate=round((n - len(successful)) / n, 4),
        failing_agents=failing,
        top_agent=top,
        bottom_agent=bottom,
    )
