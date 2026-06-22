"""
Page 01: Dashboard — longitudinal KPIs + recent runs.
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

st.title("📊 Dashboard")
st.caption("Longitudinal performance across all completed analyses.")

# ── Bootstrap DB ─────────────────────────────────────────────────────────────
try:
    from src.ui.db_utils import ensure_db, get_analyses, get_longitudinal
    ensure_db()
except Exception as exc:
    st.error(f"Database error: {exc}")
    st.stop()

# ── KPI row ───────────────────────────────────────────────────────────────────
analyses = get_analyses(limit=100)
longitudinal = get_longitudinal(limit=100)

total_runs   = len(analyses)
completed    = sum(1 for a in analyses if a.get("status") == "completed")
avg_score    = (
    sum(float(a.get("experience_score") or 0) for a in analyses if a.get("experience_score"))
    / max(completed, 1)
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Runs",       total_runs)
col2.metric("Completed",        completed)
col3.metric("Avg Experience",   f"{avg_score:.3f}")
col4.metric("In Progress",      total_runs - completed)

st.divider()

# ── Longitudinal charts ───────────────────────────────────────────────────────
if longitudinal:
    df_long = pd.DataFrame(longitudinal)
    df_long = df_long.sort_values("created_at", ascending=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Experience Score Over Time")
        if "experience_score" in df_long.columns:
            fig = px.line(
                df_long, x="created_at", y="experience_score",
                markers=True, line_shape="spline",
                labels={"created_at": "Run Date", "experience_score": "Score"},
            )
            fig.update_layout(height=300, margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Best Model Score Over Time")
        if "best_model_primary_score" in df_long.columns:
            fig2 = px.line(
                df_long, x="created_at", y="best_model_primary_score",
                markers=True, color_discrete_sequence=["#28a745"],
                labels={"created_at": "Run Date", "best_model_primary_score": "Score"},
            )
            fig2.update_layout(height=300, margin=dict(t=10, b=10))
            st.plotly_chart(fig2, use_container_width=True)

    # Leakage trend
    if "leakage_risk_score" in df_long.columns:
        st.subheader("Leakage Risk Score Over Time")
        fig3 = px.bar(
            df_long, x="created_at", y="leakage_risk_score",
            color="leakage_risk_score",
            color_continuous_scale=["#28a745", "#ffc107", "#dc3545"],
            labels={"created_at": "Run Date", "leakage_risk_score": "Risk Score"},
        )
        fig3.update_layout(height=250, margin=dict(t=10, b=10),
                           coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("No completed runs yet. Upload a dataset and run an analysis to see trends here.")

st.divider()

# ── Recent runs table ─────────────────────────────────────────────────────────
st.subheader("Recent Analyses")
if analyses:
    rows = []
    for a in analyses[:20]:
        rows.append({
            "ID":           a["id"][:8] + "...",
            "Status":       a.get("status", "?"),
            "Question":     (a.get("user_question") or "")[:60],
            "Exp. Score":   round(float(a.get("experience_score") or 0), 3),
            "Started":      (a.get("started_at") or "")[:16],
            "Completed":    (a.get("completed_at") or "—")[:16],
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.info("No analyses found.")
