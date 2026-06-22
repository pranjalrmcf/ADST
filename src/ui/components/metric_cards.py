"""Reusable metric card components."""
from __future__ import annotations
import streamlit as st


def metric_card(label: str, value: str, delta: str | None = None,
                color: str = "#4C72B0") -> None:
    """Render a styled metric card."""
    delta_html = (
        f"<p style='margin:0;font-size:0.85em;color:#6c757d'>{delta}</p>"
        if delta else ""
    )
    st.markdown(
        f"""
        <div style="background:#f8f9fa;border-radius:8px;padding:16px 20px;
                    border-left:4px solid {color};margin-bottom:8px">
            <p style="margin:0;font-size:0.8em;color:#6c757d;text-transform:uppercase;
                      letter-spacing:0.05em">{label}</p>
            <p style="margin:4px 0 0;font-size:1.8em;font-weight:700;color:#2c3e50">{value}</p>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_row(metrics: list[tuple[str, str, str | None, str]]) -> None:
    """
    Render a row of metric cards.
    metrics: list of (label, value, delta, color)
    """
    cols = st.columns(len(metrics))
    for col, (label, value, delta, color) in zip(cols, metrics):
        with col:
            metric_card(label, value, delta, color)


def status_badge(status: str) -> str:
    """Return HTML for a status badge."""
    colors = {
        "running":   ("#17a2b8", "white"),
        "completed": ("#28a745", "white"),
        "failed":    ("#dc3545", "white"),
        "pending":   ("#ffc107", "#333"),
        "approved":  ("#28a745", "white"),
        "rejected":  ("#dc3545", "white"),
        "unknown":   ("#6c757d", "white"),
    }
    bg, fg = colors.get(status.lower(), ("#6c757d", "white"))
    return (
        f"<span style='background:{bg};color:{fg};padding:3px 10px;"
        f"border-radius:12px;font-size:0.8em;font-weight:600'>{status}</span>"
    )
