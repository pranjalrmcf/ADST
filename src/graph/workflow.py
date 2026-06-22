"""
LangGraph StateGraph -- four-phase workflow.

Phase structure:
  PLANNING    validation -> profiling -> memory_retrieval -> eda -> feature_eng
  EXECUTION   leakage -> [gate] -> experimentation -> evaluation -> [gate]
  REFLECTION  reviewer -> architect -> rca (conditional) -> [gate]
  LEARNING    learning -> self_eval -> report_gen
"""

from __future__ import annotations

from langgraph.graph import StateGraph, END

from src.graph.state import WorkflowState
from src.graph import nodes, conditions
from src.core.config import Settings


def build_workflow(settings: Settings) -> StateGraph:
    g = StateGraph(WorkflowState)

    # -- Planning phase --------------------------------------------------
    g.add_node("validate",         nodes.run_validation)
    g.add_node("profile",          nodes.run_profiling)
    g.add_node("memory_retrieval", nodes.run_memory_retrieval)
    g.add_node("eda",              nodes.run_eda)
    g.add_node("feature_eng",      nodes.run_feature_engineering)

    # -- Execution phase -------------------------------------------------
    g.add_node("leakage",          nodes.run_leakage_detection)
    g.add_node("gate_post_leakage",nodes.approval_gate_post_leakage)
    g.add_node("experimentation",  nodes.run_experimentation)
    g.add_node("evaluation",       nodes.run_evaluation)
    g.add_node("gate_post_eval",   nodes.approval_gate_post_evaluation)

    # -- Reflection phase ------------------------------------------------
    g.add_node("reviewer",         nodes.run_reviewer)
    g.add_node("architect",        nodes.run_architect)
    g.add_node("rca",              nodes.run_rca)
    g.add_node("gate_post_review", nodes.approval_gate_post_review)

    # -- Learning phase --------------------------------------------------
    g.add_node("learning",         nodes.run_learning)
    g.add_node("self_eval",        nodes.run_self_evaluation)
    g.add_node("report_gen",       nodes.run_report_generation)

    # -- Edges: Planning -------------------------------------------------
    g.set_entry_point("validate")
    g.add_edge("validate",         "profile")
    g.add_edge("profile",          "memory_retrieval")
    g.add_edge("memory_retrieval", "eda")
    g.add_edge("eda",              "feature_eng")
    g.add_edge("feature_eng",      "leakage")

    # -- Edges: Execution ------------------------------------------------
    g.add_edge("leakage",          "gate_post_leakage")
    g.add_conditional_edges(
        "gate_post_leakage",
        conditions.gate_approved_or_passthrough,
        {"continue": "experimentation", "stop": END},
    )
    g.add_edge("experimentation",  "evaluation")
    g.add_edge("evaluation",       "gate_post_eval")
    g.add_conditional_edges(
        "gate_post_eval",
        conditions.gate_approved_or_passthrough,
        {"continue": "reviewer", "stop": END},
    )

    # -- Edges: Reflection -----------------------------------------------
    g.add_edge("reviewer",         "architect")
    g.add_conditional_edges(
        "architect",
        conditions.rca_needed,
        {"rca": "rca", "skip": "gate_post_review"},
    )
    g.add_edge("rca",              "gate_post_review")
    g.add_conditional_edges(
        "gate_post_review",
        conditions.gate_approved_or_passthrough,
        {"continue": "learning", "stop": END},
    )

    # -- Edges: Learning -------------------------------------------------
    g.add_edge("learning",         "self_eval")
    g.add_edge("self_eval",        "report_gen")
    g.add_edge("report_gen",       END)

    return g.compile()
