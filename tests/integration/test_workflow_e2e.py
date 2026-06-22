"""
Integration tests: LangGraph workflow — full pipeline on a real CSV.

All LLM calls mocked (no Ollama). Real sklearn training. Real DB.
Tests the complete 4-phase flow end-to-end.
"""

from __future__ import annotations

import asyncio
import uuid
import numpy as np
import pandas as pd
import pytest
import joblib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from src.core.config import Settings
from src.graph.workflow import build_workflow
from src.database.migrations import init_db
from sklearn.preprocessing import LabelEncoder


# ---------------------------------------------------------------------------
# Workflow graph construction tests (no runtime needed)
# ---------------------------------------------------------------------------

def test_workflow_builds_without_error():
    wf = build_workflow(Settings())
    assert wf is not None


def test_workflow_has_all_phases():
    wf     = build_workflow(Settings())
    nodes  = set(wf.nodes)
    expected = {
        "validate", "profile", "memory_retrieval", "eda", "feature_eng",
        "leakage", "gate_post_leakage", "experimentation", "evaluation",
        "gate_post_eval", "reviewer", "architect", "rca",
        "gate_post_review", "learning", "self_eval", "report_gen",
    }
    missing = expected - nodes
    assert not missing, f"Workflow missing nodes: {missing}"


def test_workflow_entry_and_exit():
    wf = build_workflow(Settings())
    # LangGraph compiled graphs have graph.nodes dict
    assert "validate" in wf.nodes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_clf_csv(tmp_path: Path, n: int = 200) -> Path:
    rng = np.random.default_rng(42)
    X   = rng.uniform(0, 1, (n, 4))
    y   = (X[:, 0] + X[:, 1] > 1.0).astype(int)
    df  = pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"])
    df["target"] = y
    fpath = tmp_path / "clf.csv"
    df.to_csv(fpath, index=False)
    return fpath


def _make_preprocessed_parquet(tmp_path: Path, n: int = 200) -> tuple[str, str]:
    """Create a pre-transformed parquet + label encoder for FE mock."""
    rng = np.random.default_rng(42)
    X   = rng.uniform(0, 1, (n, 4))
    y   = (X[:, 0] + X[:, 1] > 1.0).astype(int)
    parquet = str(tmp_path / "X_transformed.parquet")
    pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"]).to_parquet(parquet)
    le = LabelEncoder().fit(y.astype(str))
    le_path = str(tmp_path / "le.joblib")
    joblib.dump(le, le_path)
    return parquet, le_path


# ---------------------------------------------------------------------------
# Full pipeline e2e test (all LLMs mocked, sklearn real)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_full_pipeline_classification(tmp_path):
    """
    End-to-end pipeline test. Runs all 13 nodes.
    LLMs mocked; sklearn training real; DB real.
    """
    import aiosqlite

    csv_path   = _make_clf_csv(tmp_path)
    db_path    = str(tmp_path / "e2e.db")
    mlflow_dir = str(tmp_path / "mlflow")
    models_dir = str(tmp_path / "models")
    prep_dir   = str(tmp_path / "preprocessing")
    reports_dir = str(tmp_path / "reports")
    chroma_dir  = str(tmp_path / "chroma")

    await init_db(db_path)

    parquet, le_path = _make_preprocessed_parquet(tmp_path)

    # ── Patch Settings paths ──────────────────────────────────────────────────
    settings = Settings()
    settings.paths.db_path          = db_path
    settings.paths.mlflow_uri       = mlflow_dir
    settings.paths.models_dir       = models_dir
    settings.paths.preprocessing_dir = prep_dir
    settings.paths.reports_dir      = reports_dir
    settings.paths.chroma_dir       = chroma_dir
    settings.paths.plots_dir        = str(tmp_path / "plots")

    # Fast settings
    settings.experimentation.n_trials = 2
    settings.experimentation.cv_folds = 2
    settings.experimentation.classification_candidates = ["logistic_regression"]
    settings.leakage.llm_reasoning.enabled = False
    settings.workflow.human_approval_mode  = False

    # ── Build a mock MCPRegistry ──────────────────────────────────────────────
    plot_n = {"n": 0}

    async def fake_tool(server, tool, **kw):
        # File MCP
        if server == "file" and tool == "read_dataset":
            df = pd.read_csv(str(csv_path))
            return {"n_rows": len(df), "n_cols": len(df.columns),
                    "columns": df.columns.tolist(),
                    "schema": {c: str(df[c].dtype) for c in df.columns},
                    "records": df.to_dict(orient="records"),
                    "path": str(csv_path)}
        if server == "file":
            return {"success": True}

        # SQLite MCP
        if server == "sqlite" and tool == "upsert":
            import json
            rec   = kw.get("record", {})
            table = kw.get("table", "datasets")
            cols  = list(rec.keys())
            vals  = [json.dumps(v) if isinstance(v, (dict, list)) else v
                     for v in rec.values()]
            ph    = ", ".join(["?"] * len(cols))
            async with aiosqlite.connect(db_path) as conn:
                await conn.execute(
                    f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({ph})",
                    vals
                )
                await conn.commit()
            return {"id": rec.get("id", str(uuid.uuid4()))}
        if server == "sqlite" and tool == "query":
            async with aiosqlite.connect(db_path) as conn:
                conn.row_factory = aiosqlite.Row
                cur  = await conn.execute(kw.get("sql","SELECT 1"), kw.get("params",[]))
                rows = await cur.fetchall()
                return [dict(r) for r in rows]
        if server == "sqlite":
            return []

        # MLflow MCP
        if server == "mlflow" and tool == "start_run":
            return {"run_id": f"mock-run-{uuid.uuid4().hex[:8]}"}
        if server == "mlflow":
            return {"success": True}

        # Plot MCP
        if server == "plot" and tool == "save_plot":
            plot_n["n"] += 1
            return {"id": f"plot-{plot_n['n']}", "path": "/tmp/p.png"}
        if server == "plot":
            return []

        # Memory MCP
        if server == "memory" and tool == "retrieve_similar":
            return []
        if server == "memory" and tool == "count_documents":
            return {"count": 5}
        if server == "memory":
            return {"id": "mem-ok"}

        return {}

    mcp = MagicMock()
    mcp.call_tool = AsyncMock(side_effect=fake_tool)

    # ── Patch get_settings and MCPRegistry globally ───────────────────────────
    with patch("src.core.config.get_settings", return_value=settings), \
         patch("src.graph.nodes.get_settings",  return_value=settings), \
         patch("src.graph.nodes._mcp",          return_value=mcp),      \
         patch("src.graph.nodes.get_bus",        return_value=MagicMock(send=AsyncMock())):

        # Patch all LLM calls for reviewer, architect, rca
        with patch("src.agents.reviewer.ReviewerAgent._llm_review",
                   AsyncMock(return_value={
                       "dimensions": {k: {"score": 8, "findings": "OK.", "severity": "ok"}
                                      for k in ["data_quality","feature_engineering",
                                                "leakage_risk","model_selection",
                                                "evaluation","deployment_risk"]},
                       "top_issues": [], "recommendations": ["Deploy with monitoring."],
                       "overall_verdict": "approve",
                       "verdict_reasoning": "Pipeline is solid.",
                   })), \
             patch("src.agents.ml_architect.MLArchitectAgent._llm_strategy",
                   AsyncMock(side_effect=Exception("offline"))), \
             patch("src.agents.rca.RCAAgent._llm_rca",
                   AsyncMock(side_effect=Exception("offline"))), \
             patch("src.agents.learning_agent.EpisodicMemory") as MockEp, \
             patch("src.agents.learning_agent.ExperienceReplayEngine") as MockRe, \
             patch("src.agents.feature_engineering.FeatureEngineeringAgent.execute") as MockFE:

            # Episodic + replay mocks
            MockEp.return_value.store_episode = AsyncMock(return_value="sha")
            MockRe.return_value.run           = AsyncMock(return_value=[])

            # FE agent mock — inject pre-built parquet so Experimentation loads it
            async def fake_fe(context):
                return {
                    "preprocessing_artifact": {
                        "analysis_id":     context["analysis_id"],
                        "pipeline_path":   "",
                        "feature_names":   ["f0","f1","f2","f3"],
                        "target_encoder":  le_path,
                        "created_at":      "2024-01-01T00:00:00Z",
                        "transformed_path": parquet,
                    },
                    "safe_features": ["f0","f1","f2","f3"],
                    "agent_outputs": {
                        **context.get("agent_outputs", {}),
                        "feature_engineering": {
                            "n_features_in": 4, "n_features_out": 4,
                            "pipeline_success": True, "dropped_features": {},
                            "fe_decisions": [{"step": "numeric_scaling"}],
                            "memory_hints": [], "safe_features": ["f0","f1","f2","f3"],
                            "artifact": {"pipeline_path": "", "feature_names": ["f0","f1","f2","f3"],
                                         "target_encoder": le_path, "transformed_path": parquet},
                        },
                    },
                }
            MockFE.side_effect = fake_fe

            workflow = build_workflow(settings)
            final    = await workflow.ainvoke({
                "analysis_id":    "e2e-clf-001",
                "dataset_path":   str(csv_path),
                "target_column":  "target",
                "user_question":  "predict binary outcome",
                "task_type":      "classification",
                "current_phase":  "planning",
                "agent_outputs":  {},
                "approval_gates": {},
                "errors": [], "warnings": [], "completed_steps": [],
            })

    # ── Assertions ────────────────────────────────────────────────────────────
    completed = final.get("completed_steps", [])
    assert "validate"      in completed, f"validate missing. Completed: {completed}"
    assert "profile"       in completed, f"profile missing"
    assert "eda"           in completed, f"eda missing"
    assert "leakage"       in completed, f"leakage missing"
    assert "experimentation" in completed, f"experimentation missing"
    assert "evaluation"    in completed, f"evaluation missing"
    assert "reviewer"      in completed, f"reviewer missing"
    assert "architect"     in completed, f"architect missing"
    assert "learning"      in completed, f"learning missing"
    assert "self_eval"     in completed, f"self_eval missing"
    assert "report_gen"    in completed, f"report_gen missing"

    # Experiment results
    assert len(final.get("experiment_results", [])) >= 1

    # Evaluation summary
    eval_s = final.get("evaluation_summary", {})
    assert eval_s.get("best_model") == "logistic_regression"
    assert 0 <= float(eval_s.get("best_metrics", {}).get("f1_weighted", 0)) <= 1

    # Reviewer output
    rv = final.get("reviewer_output", {})
    assert rv.get("overall_verdict") == "approve"
    assert rv.get("acceptance_flag") is True

    # Experience score
    exp_score = final.get("experience_score", 0.0)
    assert 0.0 <= float(exp_score) <= 1.0

    # Architect output
    arch = final.get("architect_output", {})
    assert "deployment_diagram" in arch
    assert "serving_diagram" in arch

    # Reports generated
    reports_path = Path(reports_dir) / "e2e-clf-001"
    report_files = list(reports_path.glob("*.html")) if reports_path.exists() else []
    assert len(report_files) >= 5, (
        f"Expected >= 5 reports, found {len(report_files)}: {[f.name for f in report_files]}"
    )


@pytest.mark.asyncio
async def test_pipeline_stops_on_approval_rejected(tmp_path):
    """
    Verify gate_post_leakage conditional edge correctly routes to END on rejection.
    Tests the graph wiring without running the full pipeline.
    """
    from src.graph.conditions import gate_post_leakage, gate_post_evaluation, gate_post_review

    # Each gate returns "stop" when rejected or pending
    for gate_fn, gate_key in [
        (gate_post_leakage,    "post_leakage"),
        (gate_post_evaluation, "post_evaluation"),
        (gate_post_review,     "post_review"),
    ]:
        assert gate_fn({"approval_gates": {gate_key: "rejected"}}) == "stop"
        assert gate_fn({"approval_gates": {gate_key: "pending"}})  == "stop"
        assert gate_fn({"approval_gates": {gate_key: "approved"}}) == "continue"
        assert gate_fn({"approval_gates": {gate_key: "modified"}}) == "continue"
        assert gate_fn({}) == "continue"   # no gate present = passthrough

    # The workflow graph wires these gates correctly
    wf = build_workflow(Settings())
    assert "gate_post_leakage" in wf.nodes
    assert "gate_post_eval"    in wf.nodes
    assert "gate_post_review"  in wf.nodes
