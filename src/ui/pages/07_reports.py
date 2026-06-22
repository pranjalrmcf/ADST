"""
Page 07: Reports — browse and download generated HTML reports.
"""
import streamlit as st
from pathlib import Path
import base64

st.title("📄 Reports")
st.caption("View and download generated reports for any completed analysis.")

from src.core.config import get_settings
from src.ui.db_utils import ensure_db, get_analyses

ensure_db()
settings = get_settings()

analyses = get_analyses(limit=50)
completed = [a for a in analyses if a.get("status") == "completed"]

if not completed:
    st.info("No completed analyses yet. Run an analysis to generate reports.")
    st.stop()

options = {
    f"{a['id'][:8]}... — {(a.get('user_question') or '')[:50]}": a["id"]
    for a in completed
}
analysis_id = options[st.selectbox("Select completed analysis", list(options.keys()))]

# ── Find report files ──────────────────────────────────────────────────────────
reports_dir = Path(settings.paths.reports_dir) / analysis_id
if not reports_dir.exists():
    st.warning(f"No reports directory found at `{reports_dir}`.")
    st.stop()

report_files = sorted(reports_dir.glob("*.html"))
if not report_files:
    st.warning("No report files found. The pipeline may not have completed report generation.")
    st.stop()

# ── Report cards ───────────────────────────────────────────────────────────────
_REPORT_ICONS = {
    "executive_summary":      ("🎯", "Executive Summary"),
    "data_quality_report":    ("🔍", "Data Quality"),
    "eda_report":             ("📊", "EDA Report"),
    "leakage_report":         ("⚠️", "Leakage Report"),
    "model_comparison_report":("🏆", "Model Comparison"),
    "evaluation_report":      ("📈", "Evaluation"),
    "deployment_architecture":("🏗️", "Deployment Architecture"),
    "monitoring_plan":        ("📡", "Monitoring Plan"),
    "rca_report":             ("🔬", "Root Cause Analysis"),
    "learning_report":        ("🧠", "Learning Report"),
}

st.divider()
cols = st.columns(2)
for i, fpath in enumerate(report_files):
    stem = fpath.stem
    icon, label = _REPORT_ICONS.get(stem, ("📄", stem.replace("_", " ").title()))
    col = cols[i % 2]
    with col:
        with st.expander(f"{icon} {label}", expanded=(stem == "executive_summary")):
            # Download button
            content = fpath.read_text(encoding="utf-8")
            b64 = base64.b64encode(content.encode()).decode()
            dl_html = (
                f'<a href="data:text/html;base64,{b64}" download="{fpath.name}" '
                f'style="text-decoration:none;padding:6px 14px;background:#4C72B0;'
                f'color:white;border-radius:6px;font-size:0.85em">⬇️ Download {fpath.name}</a>'
            )
            st.markdown(dl_html, unsafe_allow_html=True)
            st.markdown(f"Size: `{len(content):,}` chars")

            # Inline preview
            if st.button(f"Preview", key=f"prev_{stem}"):
                st.session_state[f"preview_{stem}"] = True

            if st.session_state.get(f"preview_{stem}"):
                import streamlit.components.v1 as components
                components.html(content, height=500, scrolling=True)
                if st.button("Close preview", key=f"close_{stem}"):
                    st.session_state.pop(f"preview_{stem}", None)
                    st.rerun()

# ── Bulk download ──────────────────────────────────────────────────────────────
st.divider()
st.subheader("Bulk Download")
if st.button("📦 Download all reports as ZIP"):
    import io, zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fpath in report_files:
            zf.write(fpath, fpath.name)
    buf.seek(0)
    st.download_button(
        label="Click to download ZIP",
        data=buf,
        file_name=f"adst_reports_{analysis_id[:8]}.zip",
        mime="application/zip",
    )
