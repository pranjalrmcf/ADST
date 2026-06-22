"""
Page 08: Settings — view and edit config, check Ollama models.
"""
import streamlit as st
import yaml
from pathlib import Path

st.title("⚙️ Settings")
st.caption("View configuration and check system status.")

from src.core.config import get_settings
settings = get_settings()

tab_cfg, tab_models, tab_system = st.tabs(["Configuration", "Ollama Models", "System Status"])

# ── Configuration tab ─────────────────────────────────────────────────────────
with tab_cfg:
    st.subheader("config.yaml — current values")

    config_path = Path("config.yaml")
    if config_path.exists():
        with st.expander("Raw config.yaml", expanded=False):
            st.code(config_path.read_text(encoding="utf-8"), language="yaml")

    # Model assignments
    st.subheader("Model Assignments")
    model_rows = []
    for agent, model in vars(settings.models).items():
        model_rows.append({"Agent": agent, "Model": model})
    import pandas as pd
    st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

    # Workflow settings
    st.subheader("Workflow Settings")
    st.json({
        "phases":              settings.workflow.phases,
        "human_approval_mode": settings.workflow.human_approval_mode,
        "approval_gates":      settings.workflow.approval_gates,
        "determinism_first":   settings.workflow.determinism_first,
    })

    # Paths
    st.subheader("Artifact Paths")
    st.json({k: v for k, v in vars(settings.paths).items()})

# ── Ollama models tab ─────────────────────────────────────────────────────────
with tab_models:
    st.subheader("Ollama Model Status")
    st.caption(f"Ollama base URL: `{settings.ollama.base_url}`")

    if st.button("🔄 Check Ollama models"):
        import httpx
        try:
            resp = httpx.get(
                f"{settings.ollama.base_url}/api/tags", timeout=5
            )
            resp.raise_for_status()
            models_data = resp.json().get("models", [])
            if models_data:
                model_info = []
                for m in models_data:
                    size_gb = m.get("size", 0) / (1024**3)
                    model_info.append({
                        "Name":     m.get("name", "?"),
                        "Size":     f"{size_gb:.1f} GB",
                        "Modified": m.get("modified_at", "?")[:10],
                    })
                st.success(f"Ollama is running. {len(models_data)} model(s) available.")
                st.dataframe(pd.DataFrame(model_info), use_container_width=True, hide_index=True)

                # Check required models
                available_names = {m.get("name", "") for m in models_data}
                required = set(vars(settings.models).values()) | {settings.ollama.embedding_model}
                st.subheader("Required Models")
                for req in sorted(required):
                    present = any(req in name for name in available_names)
                    icon = "✅" if present else "❌"
                    st.write(f"{icon} `{req}`")
                    if not present:
                        st.code(f"ollama pull {req}")
            else:
                st.warning("Ollama is running but no models are installed.")
        except Exception as exc:
            st.error(f"Cannot connect to Ollama at `{settings.ollama.base_url}`: {exc}")
            st.info("Start Ollama with: `ollama serve`")

# ── System status tab ─────────────────────────────────────────────────────────
with tab_system:
    st.subheader("System Status")

    checks = []

    # DB
    try:
        from src.ui.db_utils import ensure_db, query
        ensure_db()
        rows = query("SELECT COUNT(*) as n FROM analyses")
        n_analyses = rows[0]["n"] if rows else 0
        checks.append(("SQLite Database", "✅ OK", f"{n_analyses} analyses stored"))
    except Exception as exc:
        checks.append(("SQLite Database", "❌ Error", str(exc)[:80]))

    # ChromaDB
    try:
        import chromadb
        from chromadb.config import Settings as CS
        client = chromadb.PersistentClient(
            path=settings.paths.chroma_dir,
            settings=CS(anonymized_telemetry=False),
        )
        cols_list = client.list_collections()
        checks.append(("ChromaDB", "✅ OK", f"{len(cols_list)} collection(s)"))
    except Exception as exc:
        checks.append(("ChromaDB", "❌ Error", str(exc)[:80]))

    # MLflow
    try:
        import mlflow
        mlflow.set_tracking_uri(f"file://{settings.paths.mlflow_uri}")
        exps = mlflow.search_experiments()
        checks.append(("MLflow", "✅ OK", f"{len(exps)} experiment(s)"))
    except Exception as exc:
        checks.append(("MLflow", "❌ Error", str(exc)[:80]))

    # Artifacts dirs
    for dir_name, dir_path in [
        ("Plots dir",         settings.paths.plots_dir),
        ("Reports dir",       settings.paths.reports_dir),
        ("Models dir",        settings.paths.models_dir),
        ("Preprocessing dir", settings.paths.preprocessing_dir),
    ]:
        p = Path(dir_path)
        if p.exists():
            n_files = len(list(p.rglob("*")))
            checks.append((dir_name, "✅ OK", f"{n_files} file(s)"))
        else:
            checks.append((dir_name, "⚠️ Missing", "Run an analysis to create"))

    check_df = pd.DataFrame(checks, columns=["Component", "Status", "Details"])
    st.dataframe(check_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Python Environment")
    import sys, platform
    st.json({
        "python_version": sys.version,
        "platform":       platform.system(),
        "architecture":   platform.machine(),
    })
