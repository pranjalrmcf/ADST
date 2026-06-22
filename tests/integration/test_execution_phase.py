"""
Integration tests: Experimentation -> Evaluation pipeline.

Real sklearn training on a real temp CSV (small n=150 dataset).
MLflow uses a real temp directory.
SQLite uses a real temp DB.
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
import aiosqlite

from src.core.config import Settings
from src.database.migrations import init_db
from sklearn.preprocessing import LabelEncoder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_clf_csv(tmp_path: Path, n: int = 150) -> Path:
    rng = np.random.default_rng(42)
    X   = rng.uniform(0, 1, (n, 4))
    y   = (X[:,0] + X[:,1] > 1.0).astype(int)
    df  = pd.DataFrame(X, columns=["f0","f1","f2","f3"])
    df["target"] = y
    fpath = tmp_path / "clf.csv"
    df.to_csv(fpath, index=False)
    return fpath


def _make_reg_csv(tmp_path: Path, n: int = 150) -> Path:
    rng = np.random.default_rng(0)
    X   = rng.uniform(0, 1, (n, 3))
    y   = X[:,0]*5 + X[:,1]*3 + rng.normal(0, 0.5, n)
    df  = pd.DataFrame(X, columns=["size","rooms","dist"])
    df["price"] = y
    fpath = tmp_path / "reg.csv"
    df.to_csv(fpath, index=False)
    return fpath


def _make_mcp(csv_path: Path, db_path: str, mlflow_uri: str) -> MagicMock:
    mcp = MagicMock()

    async def call_tool(server, tool, **kwargs):
        if server == "file" and tool == "read_dataset":
            df = pd.read_csv(str(csv_path))
            return {"n_rows":len(df),"n_cols":len(df.columns),
                    "columns":df.columns.tolist(),
                    "schema":{c:str(df[c].dtype) for c in df.columns},
                    "records":df.to_dict(orient="records"),"path":str(csv_path)}
        if server == "sqlite" and tool == "upsert":
            import json, uuid
            await init_db(db_path)
            async with aiosqlite.connect(db_path) as conn:
                rec   = kwargs.get("record", {})
                table = kwargs.get("table", "experiments")
                cols  = list(rec.keys())
                vals  = [json.dumps(v) if isinstance(v,(dict,list)) else v for v in rec.values()]
                ph    = ", ".join(["?"]*len(cols))
                await conn.execute(
                    f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({ph})", vals
                )
                await conn.commit()
            return {"id": rec.get("id", str(__import__("uuid").uuid4()))}
        if server == "mlflow":
            import mlflow
            mlflow.set_tracking_uri(f"file://{mlflow_uri}")
            if tool == "start_run":
                mlflow.set_experiment(kwargs.get("experiment_name","test"))
                run = mlflow.start_run()
                return {"run_id": run.info.run_id}
            if tool == "log_metrics":
                with mlflow.start_run(run_id=kwargs.get("run_id",""), nested=True):
                    safe = {k:float(v) for k,v in kwargs.get("metrics",{}).items()
                            if isinstance(v,(int,float)) and v is not None}
                    if safe:
                        mlflow.log_metrics(safe)
                return {"success": True}
            if tool in ("log_params","log_artifact","end_run"):
                return {"success": True}
        return {}

    mcp.call_tool = AsyncMock(side_effect=call_tool)
    return mcp


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_experimentation_trains_real_models(tmp_path):
    from src.agents.experimentation import ExperimentationAgent

    csv_path  = _make_clf_csv(tmp_path)
    db_path   = str(tmp_path / "exp.db")
    mlflow_dir = str(tmp_path / "mlflow")
    models_dir = str(tmp_path / "models")
    prep_dir   = str(tmp_path / "preprocessing")
    await init_db(db_path)

    # Save real transformed data and label encoder
    df      = pd.read_csv(str(csv_path))
    X_arr   = df[["f0","f1","f2","f3"]].to_numpy(dtype=float)
    y_arr   = df["target"].to_numpy()
    parquet = str(tmp_path / "X_transformed.parquet")
    pd.DataFrame(X_arr, columns=["f0","f1","f2","f3"]).to_parquet(parquet)
    le      = LabelEncoder().fit(y_arr.astype(str))
    le_path = str(tmp_path / "le.joblib")
    joblib.dump(le, le_path)

    settings = Settings()
    settings.paths.models_dir        = models_dir
    settings.paths.preprocessing_dir = prep_dir
    settings.paths.mlflow_uri        = mlflow_dir
    settings.experimentation.n_trials = 3       # fast
    settings.experimentation.cv_folds = 3
    settings.experimentation.classification_candidates = ["logistic_regression"]

    bus = MagicMock(); bus.send = AsyncMock()
    mcp = _make_mcp(csv_path, db_path, mlflow_dir)

    agent = ExperimentationAgent(settings=settings, bus=bus, mcp=mcp,
                                 trace_id=__import__("uuid").uuid4())
    result = await agent.run({
        "dataset_path":   str(csv_path), "target_column":  "target",
        "task_type":      "classification", "analysis_id": "integ-exp-001",
        "safe_features":  ["f0","f1","f2","f3"], "memory_context": [],
        "agent_outputs":  {},
        "preprocessing_artifact": {
            "transformed_path": parquet, "pipeline_path": "",
            "target_encoder": le_path, "feature_names": ["f0","f1","f2","f3"],
        },
    })

    assert len(result["experiment_results"]) == 1
    exp     = result["experiment_results"][0]
    assert exp["cv_mean"] > 0
    assert len(exp["cv_scores"]) == 3
    assert exp["artifact_path"] != ""
    assert Path(exp["artifact_path"]).exists()


@pytest.mark.asyncio
async def test_experimentation_then_evaluation_full(tmp_path):
    """E2E: train LR, then rank it with EvaluationAgent."""
    from src.agents.experimentation import ExperimentationAgent
    from src.agents.evaluation import EvaluationAgent

    csv_path   = _make_clf_csv(tmp_path)
    db_path    = str(tmp_path / "full.db")
    mlflow_dir = str(tmp_path / "mlflow")
    models_dir = str(tmp_path / "models")
    await init_db(db_path)

    df      = pd.read_csv(str(csv_path))
    X_arr   = df[["f0","f1","f2","f3"]].to_numpy(dtype=float)
    parquet = str(tmp_path / "X.parquet")
    pd.DataFrame(X_arr, columns=["f0","f1","f2","f3"]).to_parquet(parquet)
    le      = LabelEncoder().fit(df["target"].astype(str))
    le_path = str(tmp_path / "le.joblib")
    joblib.dump(le, le_path)

    settings = Settings()
    settings.paths.models_dir = models_dir
    settings.paths.mlflow_uri = mlflow_dir
    settings.experimentation.n_trials = 2
    settings.experimentation.cv_folds = 2
    settings.experimentation.classification_candidates = ["logistic_regression"]

    bus = MagicMock(); bus.send = AsyncMock()
    mcp = _make_mcp(csv_path, db_path, mlflow_dir)
    tid = __import__("uuid").uuid4()

    # Step 1: Experimentation
    exp_agent = ExperimentationAgent(settings=settings, bus=bus, mcp=mcp, trace_id=tid)
    exp_result = await exp_agent.run({
        "dataset_path": str(csv_path), "target_column": "target",
        "task_type": "classification", "analysis_id": "integ-full-001",
        "safe_features": ["f0","f1","f2","f3"], "memory_context": [],
        "agent_outputs": {},
        "preprocessing_artifact": {
            "transformed_path": parquet, "pipeline_path": "",
            "target_encoder": le_path, "feature_names": ["f0","f1","f2","f3"],
        },
    })

    assert len(exp_result["experiment_results"]) >= 1

    # Step 2: Evaluation
    eval_agent = EvaluationAgent(settings=settings, bus=bus, mcp=mcp, trace_id=tid)
    eval_result = await eval_agent.run({
        "experiment_results": exp_result["experiment_results"],
        "task_type": "classification", "analysis_id": "integ-full-001",
        "target_column": "target", "agent_outputs": {},
    })

    summary = eval_result["evaluation_summary"]
    assert summary["best_model"] == "logistic_regression"
    assert 0 <= summary["best_metrics"].get("f1_weighted", 0) <= 1
    assert len(summary["comparison_table"]) == 1
    # underperforming depends on actual model performance
    assert isinstance(summary["underperforming"], bool)


@pytest.mark.asyncio
async def test_regression_experimentation(tmp_path):
    """Regression task trains and evaluates with R² as primary metric."""
    from src.agents.experimentation import ExperimentationAgent

    csv_path   = _make_reg_csv(tmp_path)
    db_path    = str(tmp_path / "reg.db")
    mlflow_dir = str(tmp_path / "mlflow")
    models_dir = str(tmp_path / "models")
    await init_db(db_path)

    df      = pd.read_csv(str(csv_path))
    X_arr   = df[["size","rooms","dist"]].to_numpy(dtype=float)
    parquet = str(tmp_path / "Xreg.parquet")
    pd.DataFrame(X_arr, columns=["size","rooms","dist"]).to_parquet(parquet)

    settings = Settings()
    settings.paths.models_dir = models_dir
    settings.paths.mlflow_uri = mlflow_dir
    settings.experimentation.n_trials = 2
    settings.experimentation.cv_folds = 2
    settings.experimentation.regression_candidates = ["linear_regression"]

    bus = MagicMock(); bus.send = AsyncMock()
    mcp = _make_mcp(csv_path, db_path, mlflow_dir)

    agent = ExperimentationAgent(settings=settings, bus=bus, mcp=mcp,
                                 trace_id=__import__("uuid").uuid4())
    result = await agent.run({
        "dataset_path": str(csv_path), "target_column": "price",
        "task_type": "regression", "analysis_id": "integ-reg-001",
        "safe_features": ["size","rooms","dist"], "memory_context": [],
        "agent_outputs": {},
        "preprocessing_artifact": {
            "transformed_path": parquet, "pipeline_path": "",
            "target_encoder": "", "feature_names": ["size","rooms","dist"],
        },
    })

    assert len(result["experiment_results"]) == 1
    exp = result["experiment_results"][0]
    assert "r2" in exp["test_metrics"]
    assert exp["test_metrics"]["r2"] is not None
