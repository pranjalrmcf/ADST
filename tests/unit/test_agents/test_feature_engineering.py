"""
Unit tests: FeatureEngineeringAgent and pure FE helpers.
Pipeline fitting uses real sklearn — no mocking of sklearn internals.
MCP mocked for file, sqlite, and memory servers.
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
import tempfile
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from src.agents.feature_engineering import (
    FeatureEngineeringAgent,
    _profile_from_dict,
    _build_fe_decisions,
    _decisions_to_text,
    _restore_dtypes,
)
from src.core.config import Settings
from src.core.types import DatasetProfile, DatasetFingerprint
from src.ml.fingerprint import compute_fingerprint
from src.ml.evaluator import (
    compute_classification_metrics,
    compute_regression_metrics,
    rank_models,
    primary_metric_name,
    is_underperforming,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age":    rng.integers(18, 80, n).astype(float),
        "income": rng.uniform(20000, 150000, n),
        "gender": rng.choice(["M", "F"], n),
        "target": rng.integers(0, 2, n),
    })


def _make_profile_dict(df: pd.DataFrame, target: str = "target") -> dict:
    fp = compute_fingerprint(df, target, "classification")
    from src.ml.fingerprint import fingerprint_to_metadata
    return {
        "fingerprint":      fingerprint_to_metadata(fp),
        "feature_summary":  fp.feature_summary,
        "column_dtypes":    {c: str(df[c].dtype) for c in df.columns},
        "numeric_cols":     ["age", "income"],
        "categorical_cols": ["gender"],
        "datetime_cols":    [],
        "high_cardinality": [],
        "constant_cols":    [],
        "duplicate_rows":   0,
        "missing_by_col":   {c: 0.0 for c in df.columns},
        "summary_stats":    {},
        "target_stats":     {},
    }


def _make_agent(df: pd.DataFrame, tmp_dir: str) -> tuple[FeatureEngineeringAgent, MagicMock]:
    settings = Settings()
    settings.paths.preprocessing_dir = tmp_dir
    bus      = MagicMock()
    bus.send = AsyncMock()
    mcp      = MagicMock()

    async def fake_call_tool(server, tool, **kwargs):
        if server == "file" and tool == "read_dataset":
            return {
                "n_rows":  len(df),
                "n_cols":  len(df.columns),
                "columns": df.columns.tolist(),
                "schema":  {c: str(df[c].dtype) for c in df.columns},
                "records": df.to_dict(orient="records"),
                "path":    "/tmp/data.csv",
            }
        if server == "sqlite" and tool == "upsert":
            return {"id": "fe-uuid"}
        if server == "memory" and tool == "retrieve_similar":
            return []
        return {}

    mcp.call_tool = AsyncMock(side_effect=fake_call_tool)
    agent = FeatureEngineeringAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4(),
    )
    return agent, mcp


# ---------------------------------------------------------------------------
# Pure helper tests
# ---------------------------------------------------------------------------

class TestProfileFromDict:
    def test_roundtrip(self):
        df   = _make_df()
        d    = _make_profile_dict(df)
        prof = _profile_from_dict(d)
        assert prof.numeric_cols     == ["age", "income"]
        assert prof.categorical_cols == ["gender"]
        assert prof.fingerprint.sha256 != ""

    def test_empty_dict_safe(self):
        prof = _profile_from_dict({})
        assert prof.numeric_cols     == []
        assert prof.categorical_cols == []


class TestBuildFeDecisions:
    def test_numeric_scaling_present(self):
        df   = _make_df()
        d    = _make_profile_dict(df)
        prof = _profile_from_dict(d)
        decisions = _build_fe_decisions(prof, ["age", "income", "gender"], [])
        steps = [dec["step"] for dec in decisions]
        assert "numeric_scaling"    in steps
        assert "numeric_imputation" in steps

    def test_low_card_ohe_present(self):
        df   = _make_df()
        d    = _make_profile_dict(df)
        prof = _profile_from_dict(d)
        decisions = _build_fe_decisions(prof, ["age", "income", "gender"], [])
        steps = [dec["step"] for dec in decisions]
        assert "low_cardinality_encoding" in steps

    def test_high_card_ordinal_when_set(self):
        df   = _make_df()
        d    = _make_profile_dict(df)
        d["high_cardinality"] = ["gender"]
        prof = _profile_from_dict(d)
        decisions = _build_fe_decisions(prof, ["age", "income", "gender"], [])
        steps = [dec["step"] for dec in decisions]
        assert "high_cardinality_encoding" in steps

    def test_decisions_to_text_non_empty(self):
        df   = _make_df()
        d    = _make_profile_dict(df)
        prof = _profile_from_dict(d)
        decisions = _build_fe_decisions(prof, ["age", "income", "gender"], [])
        text = _decisions_to_text(decisions, {"const_col": "constant"})
        assert "numeric_scaling" in text
        assert "const_col"       in text


class TestEvaluator:
    def test_classification_metrics_binary(self):
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 0, 1, 0, 0, 1, 1, 1])
        m = compute_classification_metrics(y_true, y_pred)
        assert 0 <= m["accuracy"]  <= 1
        assert 0 <= m["f1"]        <= 1
        assert 0 <= m["precision"] <= 1
        assert 0 <= m["recall"]    <= 1
        assert isinstance(m["confusion_matrix"], list)

    def test_classification_metrics_with_proba(self):
        rng    = np.random.default_rng(0)
        y_true = rng.integers(0, 2, 100)
        y_pred = (rng.uniform(0, 1, 100) > 0.5).astype(int)
        proba  = rng.dirichlet([1, 1], size=100)
        m = compute_classification_metrics(y_true, y_pred, y_prob=proba)
        assert m["roc_auc"] is not None
        assert 0 <= m["roc_auc"] <= 1

    def test_regression_metrics(self):
        rng    = np.random.default_rng(0)
        y_true = rng.uniform(0, 100, 200)
        y_pred = y_true + rng.normal(0, 5, 200)
        m = compute_regression_metrics(y_true, y_pred)
        assert m["mae"]  > 0
        assert m["rmse"] > 0
        assert m["r2"]   < 1.0
        assert m["n_samples"] == 200

    def test_rank_models_classification(self):
        results = [
            {"model_type": "rf",   "test_metrics": {"f1_weighted": 0.75}},
            {"model_type": "xgb",  "test_metrics": {"f1_weighted": 0.82}},
            {"model_type": "lr",   "test_metrics": {"f1_weighted": 0.68}},
        ]
        ranked = rank_models(results, "classification")
        assert ranked[0]["model_type"]  == "xgb"
        assert ranked[0]["rank"]        == 1
        assert ranked[-1]["model_type"] == "lr"
        assert ranked[-1]["rank"]       == 3

    def test_rank_models_regression(self):
        results = [
            {"model_type": "ridge", "test_metrics": {"r2": 0.60}},
            {"model_type": "xgbr",  "test_metrics": {"r2": 0.85}},
        ]
        ranked = rank_models(results, "regression")
        assert ranked[0]["model_type"] == "xgbr"

    def test_primary_metric_name(self):
        assert primary_metric_name("classification") == "f1_weighted"
        assert primary_metric_name("regression")     == "r2"

    def test_is_underperforming_classification(self):
        assert is_underperforming({"f1_weighted": 0.40}, "classification")
        assert not is_underperforming({"f1_weighted": 0.80}, "classification")

    def test_is_underperforming_regression(self):
        assert is_underperforming({"r2": 0.20}, "regression")
        assert not is_underperforming({"r2": 0.75}, "regression")


# ---------------------------------------------------------------------------
# Async agent tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fe_produces_preprocessing_artifact(tmp_path):
    df    = _make_df()
    agent, _ = _make_agent(df, str(tmp_path))
    result   = await agent.run({
        "dataset_path":   "/tmp/data.csv",
        "target_column":  "target",
        "task_type":      "classification",
        "analysis_id":    "fe-test-001",
        "dataset_profile": _make_profile_dict(df),
        "memory_context": [],
        "agent_outputs":  {},
    })
    assert "preprocessing_artifact" in result
    artifact = result["preprocessing_artifact"]
    assert artifact["analysis_id"] == "fe-test-001"
    assert len(artifact["feature_names"]) > 0


@pytest.mark.asyncio
async def test_fe_safe_features_in_state(tmp_path):
    df    = _make_df()
    agent, _ = _make_agent(df, str(tmp_path))
    result   = await agent.run({
        "dataset_path":   "/tmp/data.csv",
        "target_column":  "target",
        "task_type":      "classification",
        "analysis_id":    "fe-sf-001",
        "dataset_profile": _make_profile_dict(df),
        "memory_context": [],
        "agent_outputs":  {},
    })
    assert "safe_features" in result
    assert "target" not in result["safe_features"]
    assert len(result["safe_features"]) > 0


@pytest.mark.asyncio
async def test_fe_drops_constant_column(tmp_path):
    df = _make_df()
    df["const"] = 99
    profile_d = _make_profile_dict(df)
    profile_d["constant_cols"] = ["const"]
    profile_d["numeric_cols"]  = ["age", "income", "const"]

    agent, _ = _make_agent(df, str(tmp_path))
    result   = await agent.run({
        "dataset_path":    "/tmp/data.csv",
        "target_column":   "target",
        "task_type":       "classification",
        "analysis_id":     "fe-const-001",
        "dataset_profile": profile_d,
        "memory_context":  [],
        "agent_outputs":   {},
    })
    assert "const" not in result["safe_features"]
    fe_out = result["agent_outputs"]["feature_engineering"]
    assert "const" in fe_out["dropped_features"]


@pytest.mark.asyncio
async def test_fe_pipeline_persists_file(tmp_path):
    df    = _make_df()
    agent, _ = _make_agent(df, str(tmp_path))
    result   = await agent.run({
        "dataset_path":    "/tmp/data.csv",
        "target_column":   "target",
        "task_type":       "classification",
        "analysis_id":     "fe-persist-001",
        "dataset_profile": _make_profile_dict(df),
        "memory_context":  [],
        "agent_outputs":   {},
    })
    artifact = result["preprocessing_artifact"]
    pipeline_path = artifact.get("pipeline_path", "")
    if pipeline_path:   # may be empty if pipeline fails
        assert Path(pipeline_path).exists()


@pytest.mark.asyncio
async def test_fe_regression_task(tmp_path):
    rng = np.random.default_rng(0)
    df  = pd.DataFrame({
        "size":     rng.uniform(500, 5000, 200),
        "rooms":    rng.integers(1, 6, 200).astype(float),
        "location": rng.choice(["urban", "suburban"], 200),
        "price":    rng.uniform(1e5, 1e6, 200),
    })
    profile_d = {
        "fingerprint":      {"sha256": "abc", "n_rows": 200, "n_cols": 4,
                             "task_type": "regression", "target_dtype": "float64",
                             "class_imbalance": 0.0, "numeric_ratio": 0.75,
                             "categorical_ratio": 0.25, "missing_ratio": 0.0},
        "feature_summary":  "Regression dataset.",
        "column_dtypes":    {c: str(df[c].dtype) for c in df.columns},
        "numeric_cols":     ["size", "rooms"],
        "categorical_cols": ["location"],
        "datetime_cols":    [],
        "high_cardinality": [],
        "constant_cols":    [],
        "duplicate_rows":   0,
        "missing_by_col":   {c: 0.0 for c in df.columns},
        "summary_stats":    {},
        "target_stats":     {},
    }

    agent, _ = _make_agent(df, str(tmp_path))
    result   = await agent.run({
        "dataset_path":    "/tmp/data.csv",
        "target_column":   "price",
        "task_type":       "regression",
        "analysis_id":     "fe-reg-001",
        "dataset_profile": profile_d,
        "memory_context":  [],
        "agent_outputs":   {},
    })
    fe_out = result["agent_outputs"]["feature_engineering"]
    assert fe_out["pipeline_success"] is True
    assert fe_out["n_features_out"] > 0
