"""
Page 05: Memory Explorer — browse episodic + semantic memory collections.
"""
import streamlit as st
import pandas as pd

st.title("🧠 Memory Explorer")
st.caption("Browse past analyses stored in episodic memory and ML best practices in semantic memory.")

from src.core.config import get_settings
settings = get_settings()

tab_ep, tab_sem = st.tabs(["Episodic Memory", "Semantic Memory"])

# ── Episodic memory ────────────────────────────────────────────────────────────
with tab_ep:
    st.subheader("Past Analysis Episodes")
    st.caption("Each row is a completed analysis stored as a vector for future retrieval.")

    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        client = chromadb.PersistentClient(
            path=settings.paths.chroma_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        col = client.get_or_create_collection(settings.memory.episodic_collection)
        count = col.count()
        st.metric("Episodes stored", count)

        if count > 0:
            results = col.get(limit=min(count, 50),
                              include=["documents", "metadatas"])
            rows = []
            for doc, meta in zip(results["documents"], results["metadatas"]):
                rows.append({
                    "SHA-256":       (meta.get("sha256") or "")[:12] + "...",
                    "Task":          meta.get("task_type", "?"),
                    "Best model":    meta.get("best_model", "?"),
                    "Score":         round(float(meta.get("primary_metric_value") or 0), 4),
                    "Exp. Score":    round(float(meta.get("experience_score") or 0), 3),
                    "Rows":          meta.get("n_rows", "?"),
                    "Created":       (meta.get("created_at") or "")[:10],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Search
            st.divider()
            st.subheader("Semantic Search")
            query = st.text_input("Search episodes", placeholder="credit risk XGBoost classification")
            if query:
                from src.memory.embedder import _hash_embedding
                emb = _hash_embedding(query)
                search = col.query(query_embeddings=[emb], n_results=min(5, count),
                                   include=["documents", "metadatas", "distances"])
                for doc, meta, dist in zip(
                    search["documents"][0],
                    search["metadatas"][0],
                    search["distances"][0],
                ):
                    with st.expander(
                        f"Score: {1-dist:.3f} | {meta.get('best_model','?')} | {meta.get('task_type','?')}"
                    ):
                        st.write(doc)
                        st.json(meta)
        else:
            st.info("No episodes yet. Complete an analysis to populate episodic memory.")

    except Exception as exc:
        st.warning(f"ChromaDB not accessible: {exc}")

# ── Semantic memory ────────────────────────────────────────────────────────────
with tab_sem:
    st.subheader("ML Best Practices Knowledge Base")
    st.caption("Pre-seeded best practices + strategy templates learned from past runs.")

    try:
        col_sem = client.get_or_create_collection(settings.memory.semantic_collection)
        count_sem = col_sem.count()
        st.metric("Knowledge items", count_sem)

        if count_sem > 0:
            results_sem = col_sem.get(limit=min(count_sem, 100),
                                      include=["documents", "metadatas"])
            rows_sem = []
            for doc, meta in zip(results_sem["documents"], results_sem["metadatas"]):
                rows_sem.append({
                    "Category":    meta.get("category", "?"),
                    "Task type":   meta.get("task_type", "any"),
                    "Applies to":  meta.get("applies_to", ""),
                    "Document":    doc[:100] + "...",
                })
            st.dataframe(pd.DataFrame(rows_sem), use_container_width=True, hide_index=True)
        else:
            st.info("Semantic memory not yet seeded. Run an analysis to initialise.")

    except Exception as exc:
        st.warning(f"ChromaDB not accessible: {exc}")
