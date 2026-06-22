"""
src/graph/conditions.py
-----------------------
Conditional edge predicates for LangGraph.
All predicates are deterministic — zero LLM calls.
"""

from __future__ import annotations

from src.graph.state import WorkflowState


def gate_post_leakage(state: WorkflowState) -> str:
    """
    Checked after approval_gate_post_leakage node.
    Returns 'continue' unless the gate was explicitly rejected or is pending.
    """
    gates = state.get("approval_gates", {})
    decision = gates.get("post_leakage", "approved")
    if decision == "rejected":
        return "stop"
    if decision == "pending":
        return "stop"   # Streamlit will resume the graph
    return "continue"


def gate_post_evaluation(state: WorkflowState) -> str:
    """Checked after approval_gate_post_evaluation node."""
    gates    = state.get("approval_gates", {})
    decision = gates.get("post_evaluation", "approved")
    if decision in ("rejected", "pending"):
        return "stop"
    return "continue"


def gate_post_review(state: WorkflowState) -> str:
    """Checked after approval_gate_post_review node."""
    gates    = state.get("approval_gates", {})
    decision = gates.get("post_review", "approved")
    if decision in ("rejected", "pending"):
        return "stop"
    return "continue"


def gate_approved_or_passthrough(state: WorkflowState) -> str:
    """
    Generic gate predicate — inspects all three gate slots and returns
    'stop' if any is rejected or pending, otherwise 'continue'.

    Used by the workflow builder when a specific gate name is not needed.
    """
    gates = state.get("approval_gates", {})
    for gate in ["post_review", "post_evaluation", "post_leakage"]:
        if gate in gates:
            decision = gates[gate]
            return "continue" if decision in ("approved", "modified") else "stop"
    return "continue"


def rca_needed(state: WorkflowState) -> str:
    """Trigger RCA only when evaluation shows underperformance."""
    eval_summary = state.get("evaluation_summary", {})
    return "rca" if eval_summary.get("underperforming", False) else "skip"


def pipeline_has_errors(state: WorkflowState) -> str:
    """Short-circuit if critical errors were recorded during planning phase."""
    errors = state.get("errors", [])
    return "abort" if errors else "continue"
