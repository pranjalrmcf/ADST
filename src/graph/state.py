"""
LangGraph workflow state.
This TypedDict is the single shared state object flowing through all nodes.
Every agent reads from and writes to this dict -- never to each other directly.
"""

from __future__ import annotations

from typing import Any, TypedDict


class WorkflowState(TypedDict, total=False):
    # -- Identity ----------------------------------------------------------
    analysis_id:      str
    trace_id:         str
    dataset_path:     str
    target_column:    str
    user_question:    str

    # -- Phase tracking ----------------------------------------------------
    current_phase:    str                    # planning | execution | reflection | learning
    completed_steps:  list[str]

    # -- Memory context (injected at start of Planning) -------------------
    memory_context:   list[dict[str, Any]]   # top-K retrieved episodes
    strategy_template: dict[str, Any] | None # matched experience template

    # -- Agent outputs (keyed by agent name) ------------------------------
    agent_outputs:    dict[str, Any]

    # -- Structured intermediate results ----------------------------------
    dataset_profile:  dict[str, Any]         # DatasetProfile as dict
    task_type:        str                    # classification | regression
    leakage_report:   dict[str, Any]
    safe_features:    list[str]              # features cleared by leakage agent
    preprocessing_artifact: dict[str, Any]  # PreprocessingArtifact as dict
    experiment_results: list[dict[str, Any]]
    evaluation_summary: dict[str, Any]
    reviewer_output:  dict[str, Any]
    architect_output: dict[str, Any]
    rca_output:       dict[str, Any] | None

    # -- Approval gates ----------------------------------------------------
    approval_gates:   dict[str, str]         # gate_name -> decision

    # -- Errors and warnings -----------------------------------------------
    errors:           list[str]
    warnings:         list[str]

    # -- Learning phase outputs --------------------------------------------
    experience_score:  float | None
    learning_report:   dict[str, Any] | None
    agent_scorecards:  list[dict[str, Any]]
