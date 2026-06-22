"""Agent status board component — shows live/past agent run states."""
from __future__ import annotations

import streamlit as st
from src.ui.components.metric_cards import status_badge

_AGENT_ORDER = [
    "data_validation", "dataset_profiling", "eda", "feature_engineering",
    "leakage_detection", "experimentation", "evaluation",
    "reviewer", "ml_architect", "rca", "learning", "self_evaluation",
    "report_generation",
]

_AGENT_LABELS = {
    "data_validation":   "Data Validation",
    "dataset_profiling": "Dataset Profiling",
    "eda":               "EDA",
    "feature_engineering": "Feature Engineering",
    "leakage_detection": "Leakage Detection",
    "experimentation":   "Experimentation",
    "evaluation":        "Evaluation",
    "reviewer":          "Reviewer",
    "ml_architect":      "ML Architect",
    "rca":               "Root Cause Analysis",
    "learning":          "Learning",
    "self_evaluation":   "Self-Evaluation",
    "report_generation": "Report Generation",
}


def render_agent_board(
    completed_steps: list[str],
    current_step: str | None = None,
    agent_outputs: dict | None = None,
) -> None:
    """
    Render a pipeline progress board showing which agents have run.

    completed_steps : list of step names that finished successfully
    current_step    : step currently running (shown as spinner)
    agent_outputs   : full agent_outputs dict for quality metrics
    """
    agent_outputs = agent_outputs or {}
    st.markdown("**Pipeline Progress**")

    cols = st.columns(4)
    for i, agent in enumerate(_AGENT_ORDER):
        col = cols[i % 4]
        label = _AGENT_LABELS.get(agent, agent)

        if agent == current_step:
            status = "running"
        elif agent in completed_steps or any(
            agent.replace("_", " ") in s or s in agent
            for s in completed_steps
        ):
            status = "completed"
        else:
            status = "pending"

        with col:
            st.markdown(
                f"<div style='padding:8px;margin:4px 0;border-radius:6px;"
                f"background:#f8f9fa;font-size:0.8em'>"
                f"<strong>{label}</strong><br>"
                f"{status_badge(status)}"
                f"</div>",
                unsafe_allow_html=True,
            )
