"""
Page 06: Trace Viewer — A2A message trace for a completed run.
"""
import streamlit as st
import pandas as pd
import json

st.title("🔍 Trace Viewer")
st.caption("Inspect agent-to-agent messages and tool calls for any analysis run.")

from src.ui.db_utils import ensure_db, get_analyses, get_agent_runs, get_agent_messages
ensure_db()

analyses = get_analyses(limit=50)
if not analyses:
    st.info("No analyses yet.")
    st.stop()

options = {
    f"{a['id'][:8]}... — {(a.get('user_question') or '')[:50]}": a["id"]
    for a in analyses
}
analysis_id = options[st.selectbox("Select analysis", list(options.keys()))]

# ── Agent runs timeline ────────────────────────────────────────────────────────
agent_runs = get_agent_runs(analysis_id)
if not agent_runs:
    st.info("No agent run records for this analysis.")
    st.stop()

st.divider()
st.subheader("Agent Execution Timeline")

run_rows = []
for run in agent_runs:
    latency = float(run.get("latency_ms") or 0)
    run_rows.append({
        "Agent":        run.get("agent_name", "?"),
        "Model":        run.get("model_used", "?"),
        "Status":       run.get("status", "?"),
        "Latency (ms)": round(latency, 1),
        "Tool calls":   run.get("tool_calls", 0),
        "Started":      (run.get("started_at") or "")[:19],
    })
df_runs = pd.DataFrame(run_rows)
st.dataframe(df_runs, use_container_width=True, hide_index=True)

# ── Latency bar chart ─────────────────────────────────────────────────────────
if len(run_rows) > 1:
    import plotly.express as px
    fig = px.bar(
        df_runs[df_runs["Latency (ms)"] > 0],
        x="Agent", y="Latency (ms)",
        color="Status",
        color_discrete_map={"success":"#28a745","failed":"#dc3545","running":"#17a2b8"},
        title="Agent Latency",
    )
    fig.update_layout(height=280, margin=dict(t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ── A2A message trace ──────────────────────────────────────────────────────────
st.divider()
st.subheader("A2A Message Trace")

# Get trace_id from first agent run or analysis
trace_ids = list({run.get("id") for run in agent_runs if run.get("id")})
if not trace_ids:
    st.info("No trace data available.")
    st.stop()

# Use analysis_id as trace_id fallback (messages keyed by analysis trace)
messages = get_agent_messages(trace_id=analysis_id, limit=200)
if not messages:
    # Try first agent run id
    messages = get_agent_messages(trace_id=agent_runs[0].get("id", ""), limit=200)

if messages:
    msg_rows = []
    for m in messages:
        payload = m.get("payload", {})
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                payload = {}
        msg_rows.append({
            "Time":     (m.get("sent_at") or "")[:19],
            "From":     m.get("sender", "?"),
            "To":       m.get("recipient", "?"),
            "Type":     m.get("message_type", "?"),
            "Summary":  str(payload.get("task_name") or payload.get("reasoning") or "")[:80],
        })
    st.dataframe(pd.DataFrame(msg_rows), use_container_width=True, hide_index=True)

    # Detailed message inspector
    st.divider()
    st.subheader("Message Detail")
    if msg_rows:
        idx = st.selectbox(
            "Select message",
            range(len(messages)),
            format_func=lambda i: f"{msg_rows[i]['Time']} | {msg_rows[i]['From']} -> {msg_rows[i]['To']} | {msg_rows[i]['Type']}",
        )
        payload = messages[idx].get("payload", {})
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                pass
        st.json(payload)
else:
    st.info("No A2A messages recorded for this run.")

# ── Agent scorecards ───────────────────────────────────────────────────────────
from src.ui.db_utils import get_agent_scorecards
scorecards = get_agent_scorecards(analysis_id)
if scorecards:
    st.divider()
    st.subheader("Agent Self-Evaluation Scorecards")
    sc_rows = []
    for sc in scorecards:
        sc_rows.append({
            "Agent":         sc.get("agent_name", "?"),
            "Success":       bool(sc.get("task_success")),
            "Quality":       round(float(sc.get("output_quality") or 0), 3),
            "Tool Accuracy": round(float(sc.get("tool_usage_accuracy") or 0), 3),
            "Retrieval":     round(float(sc.get("retrieval_quality") or 0), 3),
            "Reasoning":     round(float(sc.get("reasoning_depth") or 0), 3),
        })
    st.dataframe(pd.DataFrame(sc_rows), use_container_width=True, hide_index=True)
