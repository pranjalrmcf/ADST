"""
src/ui/app.py
--------------
Streamlit multi-page application entrypoint.

Usage:
    streamlit run src/ui/app.py
"""

import streamlit as st

st.set_page_config(
    page_title="ADST",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🤖 ADST")
    st.caption("Autonomous Data Science Team")
    st.markdown("---")

    pages = [
        st.Page("src/ui/pages/01_dashboard.py",       title="Dashboard",       icon="📊"),
        st.Page("src/ui/pages/02_upload.py",           title="Upload Dataset",  icon="📁"),
        st.Page("src/ui/pages/03_run_analysis.py",     title="Run Analysis",    icon="▶️"),
        st.Page("src/ui/pages/04_experiments.py",      title="Experiments",     icon="🧪"),
        st.Page("src/ui/pages/05_memory_explorer.py",  title="Memory Explorer", icon="🧠"),
        st.Page("src/ui/pages/06_trace_viewer.py",     title="Trace Viewer",    icon="🔍"),
        st.Page("src/ui/pages/07_reports.py",          title="Reports",         icon="📄"),
        st.Page("src/ui/pages/08_settings.py",         title="Settings",        icon="⚙️"),
    ]

    pg = st.navigation(pages, position="sidebar")
    st.markdown("---")
    st.caption("v0.1.0 — All models local via Ollama")

pg.run()
