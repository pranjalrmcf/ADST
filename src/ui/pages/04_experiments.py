"""
Page 04: Experiments — MLflow-style model comparison per analysis.
"""
import streamlit as st
import pandas as pd
import plotly.express as px

st.title("🧪 Experiments")
st.caption("Browse model training results and compare performance across runs.")

from src.ui.db_utils import ensure_db, get_analyses, get_experiments, get_evaluations
ensure_db()

analyses = get_analyses(limit=50)
if not analyses:
    st.info("No analyses yet. Run an analysis first.")
    st.stop()

# ── Analysis selector ─────────────────────────────────────────────────────────
options = {
    f"{a['id'][:8]}... — {(a.get('user_question') or '')[:50]}": a["id"]
    for a in analyses
}
selected_label = st.selectbox("Select analysis run", list(options.keys()))
analysis_id    = options[selected_label]

# ── Experiment results ────────────────────────────────────────────────────────
experiments = get_experiments(analysis_id)
evaluations = get_evaluations(analysis_id)

if not experiments:
    st.info("No experiment results for this run yet.")
    st.stop()

st.divider()
st.subheader("Model Results")

rows = []
for exp in experiments:
    rows.append({
        "Model":      exp.get("model_type", "?"),
        "CV Score":   round(float(exp.get("cv_score") or 0), 4),
        "Status":     exp.get("status", "?"),
        "MLflow Run": (exp.get("mlflow_run_id") or "—")[:12],
    })
df_exp = pd.DataFrame(rows)
st.dataframe(df_exp, use_container_width=True, hide_index=True)

# ── Evaluation metrics ────────────────────────────────────────────────────────
if evaluations:
    st.divider()
    st.subheader("Evaluation Metrics")

    import json
    for ev in evaluations:
        model_name = ev.get("model_name", "unknown")
        is_best    = bool(ev.get("is_best"))
        header     = f"{'⭐ ' if is_best else ''}**{model_name}**"
        with st.expander(header, expanded=is_best):
            clf_m = ev.get("classification_metrics")
            reg_m = ev.get("regression_metrics")

            if clf_m and isinstance(clf_m, str):
                try:
                    clf_m = json.loads(clf_m)
                except Exception:
                    clf_m = None

            if reg_m and isinstance(reg_m, str):
                try:
                    reg_m = json.loads(reg_m)
                except Exception:
                    reg_m = None

            metrics = clf_m or reg_m or {}
            if metrics:
                scalar_metrics = {
                    k: v for k, v in metrics.items()
                    if isinstance(v, (int, float)) and v is not None
                    and k not in ("confusion_matrix", "n_classes", "n_samples")
                }
                if scalar_metrics:
                    cols = st.columns(min(len(scalar_metrics), 4))
                    for i, (k, v) in enumerate(scalar_metrics.items()):
                        cols[i % 4].metric(k, f"{v:.4f}")

            if isinstance(metrics.get("confusion_matrix"), list):
                st.write("**Confusion Matrix:**")
                cm = metrics["confusion_matrix"]
                cm_df = pd.DataFrame(
                    cm,
                    columns=[f"Pred {i}" for i in range(len(cm))],
                    index=[f"True {i}" for i in range(len(cm))],
                )
                st.dataframe(cm_df)

# ── CV score comparison chart ─────────────────────────────────────────────────
if len(rows) > 1:
    st.divider()
    st.subheader("CV Score Comparison")
    fig = px.bar(
        df_exp, x="Model", y="CV Score",
        color="CV Score",
        color_continuous_scale=["#dc3545", "#ffc107", "#28a745"],
        text="CV Score",
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(height=300, margin=dict(t=10, b=10),
                      coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
