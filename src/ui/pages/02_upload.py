"""
Page 02: Upload Dataset — upload CSV/XLSX, preview, and register.
"""
import streamlit as st
import pandas as pd
from pathlib import Path

st.title("📁 Upload Dataset")
st.caption("Upload a CSV or XLSX file to register it for analysis.")

from src.core.config import get_settings
settings = get_settings()
data_dir = Path(settings.paths.data_dir)
data_dir.mkdir(parents=True, exist_ok=True)

# ── File upload ────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Choose a file",
    type=["csv", "xlsx", "xls"],
    help="CSV or Excel file. Max 200 MB.",
)

if uploaded is not None:
    # Save to data/ directory
    dest = data_dir / uploaded.name
    dest.write_bytes(uploaded.getbuffer())
    st.success(f"Saved to `{dest}`")

    # Preview
    try:
        if uploaded.name.endswith(".csv"):
            df = pd.read_csv(dest, nrows=500)
        else:
            df = pd.read_excel(dest, nrows=500)
    except Exception as exc:
        st.error(f"Could not read file: {exc}")
        st.stop()

    st.divider()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows (preview)", len(df))
    col2.metric("Columns",        len(df.columns))
    col3.metric("Missing cells",  int(df.isnull().sum().sum()))
    col4.metric("Numeric cols",   int(df.select_dtypes(include="number").shape[1]))

    st.subheader("Data Preview (first 100 rows)")
    st.dataframe(df.head(100), use_container_width=True)

    st.subheader("Column Types")
    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Type":   df.dtypes.astype(str).values,
        "Non-null": df.notna().sum().values,
        "Unique":   df.nunique().values,
    })
    st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    # Session state: remember path for Run Analysis page
    st.session_state["dataset_path"] = str(dest)
    st.session_state["dataset_name"] = uploaded.name

    st.info(
        f"Dataset registered. Go to **Run Analysis** to start an analysis on `{uploaded.name}`."
    )

# ── Existing datasets ──────────────────────────────────────────────────────────
st.divider()
st.subheader("Available Datasets")
files = sorted(data_dir.glob("*.csv")) + sorted(data_dir.glob("*.xlsx"))
if files:
    for f in files:
        size_kb = f.stat().st_size // 1024
        col_a, col_b = st.columns([3, 1])
        col_a.write(f"`{f.name}` — {size_kb} KB")
        if col_b.button("Select", key=f"sel_{f.name}"):
            st.session_state["dataset_path"] = str(f)
            st.session_state["dataset_name"] = f.name
            st.success(f"Selected `{f.name}`. Go to Run Analysis.")
else:
    st.info("No datasets in `data/` yet. Upload one above.")
