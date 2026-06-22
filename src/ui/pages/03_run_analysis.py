"""
Page 03: Run Analysis — configure and launch a workflow run.
"""
import asyncio
import uuid
import streamlit as st
import pandas as pd
from pathlib import Path

st.title("▶️ Run Analysis")
st.caption("Configure an analysis run and launch the autonomous pipeline.")

from src.core.config import get_settings
from src.ui.db_utils import ensure_db

ensure_db()
settings = get_settings()

# ── Input form ────────────────────────────────────────────────────────────────
with st.form("run_form"):
    # Dataset path
    default_path = st.session_state.get("dataset_path", "")
    dataset_path = st.text_input(
        "Dataset path",
        value=default_path,
        placeholder="data/your_file.csv",
        help="Full path or relative path from project root.",
    )

    # Auto-detect columns if path is valid
    target_col = ""
    if dataset_path and Path(dataset_path).exists():
        try:
            sample = pd.read_csv(dataset_path, nrows=5) if dataset_path.endswith(".csv") \
                     else pd.read_excel(dataset_path, nrows=5)
            cols = sample.columns.tolist()
        except Exception:
            cols = []
        if cols:
            target_col = st.selectbox("Target column", cols, index=len(cols)-1)
    else:
        target_col = st.text_input("Target column", placeholder="target")

    question = st.text_area(
        "Business question / optimisation objective",
        placeholder="Predict loan defaults while maximising recall.",
        height=80,
    )

    # Advanced options
    with st.expander("Advanced options"):
        approval_mode = st.checkbox(
            "Human approval mode",
            value=settings.workflow.human_approval_mode,
            help="Pause at leakage, evaluation, and review gates for manual approval.",
        )
        dev_mode = st.checkbox(
            "Dev mode (smaller models — faster)",
            value=False,
            help="Uses qwen3:8b for all agents instead of the configured models.",
        )

    submitted = st.form_submit_button("🚀 Launch Analysis", type="primary")

# ── Launch ────────────────────────────────────────────────────────────────────
if submitted:
    if not dataset_path:
        st.error("Dataset path is required.")
        st.stop()
    if not Path(dataset_path).exists():
        st.error(f"File not found: `{dataset_path}`")
        st.stop()
    if not target_col:
        st.error("Target column is required.")
        st.stop()
    if not question.strip():
        st.error("Business question is required.")
        st.stop()

    analysis_id = str(uuid.uuid4())
    st.session_state["last_analysis_id"] = analysis_id

    st.info(f"Launching analysis `{analysis_id[:8]}...` — this may take several minutes.")
    progress = st.progress(0, text="Initialising...")

    # Write initial DB record
    import aiosqlite
    from datetime import datetime, timezone

    async def init_analysis():
        db_path = settings.paths.db_path
        from src.database.migrations import init_db
        await init_db(db_path)
        async with aiosqlite.connect(db_path) as conn:
            await conn.execute(
                "INSERT OR REPLACE INTO analyses (id, user_question, status, started_at) "
                "VALUES (?, ?, 'running', ?)",
                [analysis_id, question, datetime.now(timezone.utc).isoformat()],
            )
            await conn.commit()

    asyncio.run(init_analysis())

    # Patch settings if dev mode
    if dev_mode:
        for key in vars(settings.models):
            setattr(settings.models, key, "qwen3:8b")
    if approval_mode:
        settings.workflow.human_approval_mode = True

    # Build and run workflow in a thread
    with st.spinner("Running autonomous pipeline..."):
        from src.graph.workflow import build_workflow

        workflow = build_workflow(settings)
        initial_state = {
            "analysis_id":   analysis_id,
            "dataset_path":  dataset_path,
            "target_column": target_col,
            "user_question": question,
            "current_phase": "planning",
            "agent_outputs": {},
            "approval_gates": {},
            "errors": [],
            "warnings": [],
            "completed_steps": [],
        }

        try:
            final_state = asyncio.run(workflow.ainvoke(initial_state))
            progress.progress(100, text="Complete!")

            # Summary
            st.success("Analysis complete!")
            exp_score = final_state.get("experience_score", 0.0)
            best_model = final_state.get("evaluation_summary", {}).get("best_model", "?")
            completed  = final_state.get("completed_steps", [])

            col1, col2, col3 = st.columns(3)
            col1.metric("Steps completed", len(completed))
            col2.metric("Best model",       best_model)
            col3.metric("Experience score", round(float(exp_score or 0), 3))

            st.info("Go to **Reports** to view all generated reports, or **Experiments** for model details.")

        except Exception as exc:
            st.error(f"Pipeline error: {exc}")
            import traceback
            with st.expander("Full traceback"):
                st.code(traceback.format_exc())

# ── Approval gates UI ─────────────────────────────────────────────────────────
if st.session_state.get("approval_pending"):
    gate_name = st.session_state["approval_pending"]
    summary   = st.session_state.get("approval_summary", "")
    details   = st.session_state.get("approval_details", {})

    st.warning(f"**Approval required: {gate_name}**")
    st.write(summary)
    if details:
        st.json(details)

    col_a, col_b, col_c = st.columns(3)
    if col_a.button("✅ Approve", type="primary"):
        st.session_state[f"gate_{gate_name}"] = "approved"
        st.session_state.pop("approval_pending", None)
        st.rerun()
    if col_b.button("❌ Reject"):
        st.session_state[f"gate_{gate_name}"] = "rejected"
        st.session_state.pop("approval_pending", None)
        st.rerun()
    notes = col_c.text_input("Modify notes")
    if col_c.button("✏️ Modify"):
        st.session_state[f"gate_{gate_name}"] = "modified"
        st.session_state[f"gate_notes_{gate_name}"] = notes
        st.session_state.pop("approval_pending", None)
        st.rerun()
