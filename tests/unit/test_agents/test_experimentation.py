"""
Unit tests: ExperimentationAgent + trainer module.

Real sklearn training with tiny datasets (fast).
MLflow, file MCP, and SQLite MCP are mocked.
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from src.ml.trainer import cross_validate_model, _extract_feature_importance, CVResult
from src.ml.model_factory import get_candidates
from src.ml.evaluator import rank_models, primary_metric_name
from src.core.config import Settings


# ---------------------------------------------------------------------------
# Pure trainer / factory tests (no async needed)
# ---------------------------------------------------------------------------

class TestCrossValidate:
    def _make_data(self, n=150, task="classification", seed=0):
        rng = np.random.default_rng(seed)
        X   = rng.uniform(0, 1, (n, 5))
        if task == "classification":
            y = (X[:, 0] + X[:, 1] > 1.0).astype(int)
        else:
            y = X[:, 0] * 2 + X[:, 1] + rng.normal(0, 0.1, n)
        return X, y

    def test_classification_returns_cv_result(self):
        X, y = self._make_data()
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=200)
        result = cross_validate_model(model, X, y, "classification", n_splits=3, random_state=42)
        assert isinstance(result.scores, list)
        assert len(result.scores) == 3
        assert 0 <= result.mean <= 1
        assert result.std >= 0

    def test_regression_returns_cv_result(self):
        X, y = self._make_data(task="regression")
        from sklearn.linear_model import Ridge
        model = Ridge()
        result = cross_validate_model(model, X, y, "regression", n_splits=3, random_state=42)
        assert isinstance(result.scores, list)
        assert len(result.scores) == 3

    def test_cv_mean_is_average_of_scores(self):
        X, y = self._make_data()
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=200)
        result = cross_validate_model(model, X, y, "classification", n_splits=5, random_state=42)
        assert abs(result.mean - np.mean(result.scores)) < 1e-10


class TestExtractFeatureImportance:
    def test_tree_model_returns_importances(self):
        from sklearn.ensemble import RandomForestClassifier
        X   = np.random.default_rng(0).uniform(0,1,(100,5))
        y   = (X[:,0] > 0.5).astype(int)
        model = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
        imp = _extract_feature_importance(model)
        assert len(imp) == 5
        assert all(v >= 0 for v in imp.values())

    def test_linear_model_returns_coef(self):
        from sklearn.linear_model import LogisticRegression
        X   = np.random.default_rng(0).uniform(0,1,(100,4))
        y   = (X[:,0] > 0.5).astype(int)
        model = LogisticRegression(max_iter=200).fit(X, y)
        imp = _extract_feature_importance(model)
        assert len(imp) == 4

    def test_unknown_model_returns_empty(self):
        class NoImportance:
            pass
        imp = _extract_feature_importance(NoImportance())
        assert imp == {}


class TestGetCandidates:
    def _settings(self):
        s = Settings()
        return s

    def test_classification_candidates(self):
        s          = self._settings()
        candidates = get_candidates("classification", s.experimentation)
        assert len(candidates) == 3

    def test_regression_candidates(self):
        s          = self._settings()
        candidates = get_candidates("regression", s.experimentation)
        assert len(candidates) == 3


class TestRankModels:
    def test_classification_rank_by_f1(self):
        results = [
            {"model_type":"lr",  "cv_mean":0.7,"cv_std":0.01,"training_time_s":1,
             "test_metrics":{"f1_weighted":0.68,"accuracy":0.70}},
            {"model_type":"rf",  "cv_mean":0.8,"cv_std":0.01,"training_time_s":5,
             "test_metrics":{"f1_weighted":0.82,"accuracy":0.83}},
            {"model_type":"xgb", "cv_mean":0.85,"cv_std":0.01,"training_time_s":8,
             "test_metrics":{"f1_weighted":0.79,"accuracy":0.80}},
        ]
        ranked = rank_models(results, "classification")
        assert ranked[0]["model_type"] == "rf"
        assert ranked[0]["rank"] == 1
        assert ranked[-1]["rank"] == 3

    def test_regression_rank_by_r2(self):
        results = [
            {"model_type":"ridge","cv_mean":0.5,"cv_std":0.02,"training_time_s":1,
             "test_metrics":{"r2":0.55,"mae":10.0,"rmse":14.0}},
            {"model_type":"xgbr","cv_mean":0.8,"cv_std":0.02,"training_time_s":10,
             "test_metrics":{"r2":0.82,"mae":7.0,"rmse":9.0}},
        ]
        ranked = rank_models(results, "regression")
        assert ranked[0]["model_type"] == "xgbr"


# ---------------------------------------------------------------------------
# Async agent tests
# ---------------------------------------------------------------------------

def _make_experiment_agent(tmp_path: Path) -> tuple:
    """Build ExperimentationAgent with fully mocked MCP."""
    from src.agents.experimentation import ExperimentationAgent

    # Generate small training data
    rng    = np.random.default_rng(42)
    n      = 120
    X_data = rng.uniform(0, 1, (n, 4))
    y_data = (X_data[:,0] + X_data[:,1] > 1.0).astype(int)
    df     = pd.DataFrame(X_data, columns=["f0","f1","f2","f3"])
    df["target"] = y_data

    # Save as parquet (what FE agent would produce)
    parquet_path = str(tmp_path / "X_transformed.parquet")
    pd.DataFrame(X_data, columns=["f0","f1","f2","f3"]).to_parquet(parquet_path)

    settings = Settings()
    settings.paths.models_dir        = str(tmp_path / "models")
    settings.paths.preprocessing_dir = str(tmp_path / "preprocessing")
    settings.experimentation.n_trials    = 2   # fast for tests
    settings.experimentation.cv_folds    = 2
    settings.experimentation.classification_candidates = ["logistic_regression"]

    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock()

    async def fake_call_tool(server, tool, **kwargs):
        if server == "file" and tool == "read_dataset":
            return {
                "n_rows": n, "n_cols": len(df.columns),
                "columns": df.columns.tolist(),
                "schema":  {c: str(df[c].dtype) for c in df.columns},
                "records": df.to_dict(orient="records"),
                "path":    "/tmp/data.csv",
            }
        if server in ("sqlite", "mlflow"):
            return {"id": "mock", "run_id": "mock-run-id"}
        return {}

    mcp.call_tool = AsyncMock(side_effect=fake_call_tool)
    agent = ExperimentationAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4()
    )
    return agent, parquet_path, y_data, df


@pytest.mark.asyncio
async def test_experimentation_produces_results(tmp_path):
    agent, parquet_path, y_data, df = _make_experiment_agent(tmp_path)
    # Save a fake label encoder
    import joblib
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder().fit(["0","1"])
    le_path = str(tmp_path / "le.joblib")
    joblib.dump(le, le_path)

    result = await agent.run({
        "dataset_path":   "/tmp/data.csv",
        "target_column":  "target",
        "task_type":      "classification",
        "analysis_id":    "exp-test-001",
        "safe_features":  ["f0","f1","f2","f3"],
        "memory_context": [],
        "agent_outputs":  {},
        "preprocessing_artifact": {
            "transformed_path": parquet_path,
            "pipeline_path":    "",
            "target_encoder":   le_path,
            "feature_names":    ["f0","f1","f2","f3"],
        },
    })

    assert "experiment_results" in result
    assert len(result["experiment_results"]) >= 1
    exp_out = result["agent_outputs"]["experimentation"]
    assert exp_out["n_models_trained"] >= 1


@pytest.mark.asyncio
async def test_experimentation_saves_model_file(tmp_path):
    agent, parquet_path, _, _ = _make_experiment_agent(tmp_path)
    import joblib
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder().fit(["0","1"])
    le_path = str(tmp_path / "le.joblib")
    joblib.dump(le, le_path)

    result = await agent.run({
        "dataset_path":   "/tmp/data.csv",
        "target_column":  "target",
        "task_type":      "classification",
        "analysis_id":    "exp-save-001",
        "safe_features":  ["f0","f1","f2","f3"],
        "memory_context": [],
        "agent_outputs":  {},
        "preprocessing_artifact": {
            "transformed_path": parquet_path,
            "pipeline_path": "", "target_encoder": le_path,
            "feature_names": ["f0","f1","f2","f3"],
        },
    })
    for r in result["experiment_results"]:
        if r.get("artifact_path"):
            assert Path(r["artifact_path"]).exists()


@pytest.mark.asyncio
async def test_experimentation_empty_when_no_data(tmp_path):
    """Agent must not crash when no usable data is available."""
    from src.agents.experimentation import ExperimentationAgent
    settings = Settings()
    settings.paths.models_dir = str(tmp_path)
    settings.experimentation.n_trials = 1
    settings.experimentation.cv_folds = 2
    settings.experimentation.classification_candidates = ["logistic_regression"]

    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock()

    async def fake_empty(server, tool, **kwargs):
        if server == "file":
            # Return a dataset with no numeric features
            return {"n_rows":50,"n_cols":2,"columns":["cat","target"],
                    "schema":{"cat":"object","target":"int64"},
                    "records":[{"cat":"a","target":0},{"cat":"b","target":1}]*25,
                    "path":"/tmp/empty.csv"}
        if server in ("sqlite","mlflow"):
            return {"id":"mock","run_id":"mock"}
        return {}

    mcp.call_tool = AsyncMock(side_effect=fake_empty)
    agent = ExperimentationAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4()
    )
    result = await agent.run({
        "dataset_path":"empty.csv","target_column":"target",
        "task_type":"classification","analysis_id":"exp-empty-001",
        "safe_features":[],"memory_context":[],"agent_outputs":{},
        "preprocessing_artifact":{},
    })
    # Should not crash; experiment_results may be empty
    assert "experiment_results" in result


# ---------------------------------------------------------------------------
# EvaluationAgent tests
# ---------------------------------------------------------------------------

def _make_eval_agent():
    from src.agents.evaluation import EvaluationAgent
    settings = Settings()
    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock()
    mcp.call_tool = AsyncMock(return_value={"id": "eval-uuid"})
    return EvaluationAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4()
    )


def _make_experiment_results(task="classification"):
    if task == "classification":
        return [
            {"model_type":"logistic_regression","cv_mean":0.70,"cv_std":0.02,
             "cv_scores":[0.68,0.72],"training_time_s":1.0,"artifact_path":"",
             "mlflow_run_id":"","hyperparameters":{},"feature_importance":{},
             "test_metrics":{"f1_weighted":0.69,"accuracy":0.70,"precision":0.70,
                             "recall":0.69,"roc_auc":0.75,"f1":0.69,
                             "n_samples":30,"n_classes":2,"confusion_matrix":[[10,5],[3,12]]}},
            {"model_type":"random_forest","cv_mean":0.80,"cv_std":0.02,
             "cv_scores":[0.78,0.82],"training_time_s":3.0,"artifact_path":"",
             "mlflow_run_id":"","hyperparameters":{},"feature_importance":{},
             "test_metrics":{"f1_weighted":0.82,"accuracy":0.83,"precision":0.83,
                             "recall":0.82,"roc_auc":0.90,"f1":0.82,
                             "n_samples":30,"n_classes":2,"confusion_matrix":[[12,3],[2,13]]}},
        ]
    else:
        return [
            {"model_type":"linear_regression","cv_mean":0.55,"cv_std":0.03,
             "cv_scores":[0.52,0.58],"training_time_s":0.5,"artifact_path":"",
             "mlflow_run_id":"","hyperparameters":{},"feature_importance":{},
             "test_metrics":{"r2":0.58,"mae":5.0,"rmse":7.0,"mape":0.12,
                             "n_samples":30,"y_true_mean":50.0,"y_pred_mean":50.5,"residual_std":7.0}},
            {"model_type":"xgboost_regressor","cv_mean":0.75,"cv_std":0.03,
             "cv_scores":[0.72,0.78],"training_time_s":8.0,"artifact_path":"",
             "mlflow_run_id":"","hyperparameters":{},"feature_importance":{},
             "test_metrics":{"r2":0.78,"mae":3.0,"rmse":4.5,"mape":0.08,
                             "n_samples":30,"y_true_mean":50.0,"y_pred_mean":50.2,"residual_std":4.5}},
        ]


@pytest.mark.asyncio
async def test_evaluation_ranks_models():
    agent  = _make_eval_agent()
    result = await agent.run({
        "experiment_results": _make_experiment_results("classification"),
        "task_type":  "classification",
        "analysis_id": "eval-001",
        "target_column": "target",
        "agent_outputs": {},
    })
    eval_out = result["agent_outputs"]["evaluation"]
    ranked   = eval_out["ranked_models"]
    assert ranked[0]["model_type"] == "random_forest"
    assert ranked[0]["rank"] == 1
    assert ranked[1]["rank"] == 2


@pytest.mark.asyncio
async def test_evaluation_identifies_best_model():
    agent  = _make_eval_agent()
    result = await agent.run({
        "experiment_results": _make_experiment_results("classification"),
        "task_type": "classification", "analysis_id": "eval-002",
        "target_column": "target", "agent_outputs": {},
    })
    assert result["evaluation_summary"]["best_model"] == "random_forest"


@pytest.mark.asyncio
async def test_evaluation_detects_underperformance():
    """Low-performing models trigger underperforming=True."""
    from src.agents.evaluation import EvaluationAgent
    settings = Settings()
    settings.evaluation.underperformance_threshold.classification_f1 = 0.90  # very high bar
    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock(); mcp.call_tool = AsyncMock(return_value={"id":"x"})
    agent = EvaluationAgent(settings=settings, bus=bus, mcp=mcp,
                            trace_id=__import__("uuid").uuid4())
    result = await agent.run({
        "experiment_results": _make_experiment_results("classification"),
        "task_type": "classification", "analysis_id": "eval-under",
        "target_column": "target", "agent_outputs": {},
    })
    assert result["evaluation_summary"]["underperforming"] is True


@pytest.mark.asyncio
async def test_evaluation_regression_ranking():
    agent  = _make_eval_agent()
    result = await agent.run({
        "experiment_results": _make_experiment_results("regression"),
        "task_type": "regression", "analysis_id": "eval-reg",
        "target_column": "price", "agent_outputs": {},
    })
    eval_out = result["agent_outputs"]["evaluation"]
    assert eval_out["ranked_models"][0]["model_type"] == "xgboost_regressor"


@pytest.mark.asyncio
async def test_evaluation_comparison_table_has_all_models():
    agent  = _make_eval_agent()
    result = await agent.run({
        "experiment_results": _make_experiment_results("classification"),
        "task_type": "classification", "analysis_id": "eval-tbl",
        "target_column": "target", "agent_outputs": {},
    })
    table = result["evaluation_summary"]["comparison_table"]
    assert len(table) == 2
    model_names = {row["model"] for row in table}
    assert "logistic_regression" in model_names
    assert "random_forest" in model_names


@pytest.mark.asyncio
async def test_evaluation_empty_results():
    agent  = _make_eval_agent()
    result = await agent.run({
        "experiment_results": [],
        "task_type": "classification", "analysis_id": "eval-empty",
        "target_column": "target", "agent_outputs": {},
    })
    assert result["evaluation_summary"]["underperforming"] is True
    assert result["evaluation_summary"]["best_model"] == "none"
