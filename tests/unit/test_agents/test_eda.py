"""
Unit tests: EDAAgent.

All MCP calls mocked — no filesystem, no DB, no real plot saving.
Tests cover the pure analysis functions extensively.
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
from unittest.mock import AsyncMock, MagicMock

from src.agents.eda import (
    EDAAgent,
    _compute_summary_stats,
    _compute_correlations,
    _compute_outliers,
    _compute_class_balance,
    _restore_dtypes,
    _CORR_HIGH_THRESHOLD,
)
from src.core.config import Settings


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age":    rng.integers(18, 80, n).astype(float),
        "income": rng.uniform(20000, 150000, n),
        "score":  rng.uniform(0, 100, n),
        "gender": rng.choice(["M", "F"], n),
        "city":   rng.choice(["London", "Paris", "Berlin"], n),
        "target": rng.integers(0, 2, n),
    })


def _make_agent(df: pd.DataFrame) -> tuple[EDAAgent, MagicMock]:
    settings = Settings()
    bus      = MagicMock()
    bus.send = AsyncMock()
    mcp      = MagicMock()

    plot_counter = {"n": 0}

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
        if server == "plot" and tool == "save_plot":
            plot_counter["n"] += 1
            return {"id": f"plot-{plot_counter['n']}", "path": "/tmp/plot.png"}
        if server == "sqlite" and tool == "upsert":
            return {"id": "eda-uuid"}
        return {}

    mcp.call_tool = AsyncMock(side_effect=fake_call_tool)
    agent = EDAAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4(),
    )
    return agent, mcp


def _make_context(df: pd.DataFrame, task_type: str = "classification") -> dict:
    return {
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "task_type":     task_type,
        "analysis_id":   "eda-test-001",
        "agent_outputs": {},
        "dataset_profile": {
            "numeric_cols":     ["age", "income", "score"],
            "categorical_cols": ["gender", "city"],
            "constant_cols":    [],
            "high_cardinality": [],
            "missing_by_col":   {c: 0.0 for c in df.columns},
        },
    }


# ---------------------------------------------------------------------------
# Pure function tests
# ---------------------------------------------------------------------------

class TestComputeSummaryStats:
    def test_numeric_keys_present(self):
        df    = _make_df()
        stats = _compute_summary_stats(df, ["age", "income"], ["gender"])
        assert "age"    in stats
        assert "income" in stats
        assert "mean"   in stats["age"]
        assert "std"    in stats["age"]

    def test_skew_computed(self):
        df    = _make_df()
        stats = _compute_summary_stats(df, ["age"], [])
        assert "skew" in stats["age"]
        assert isinstance(stats["age"]["skew"], float)

    def test_categorical_top(self):
        df    = _make_df()
        stats = _compute_summary_stats(df, [], ["gender"])
        assert "top"      in stats["gender"]
        assert "n_unique" in stats["gender"]
        assert stats["gender"]["n_unique"] == 2

    def test_missing_counted(self):
        df = _make_df()
        df.loc[:9, "age"] = None   # 10 missing
        stats = _compute_summary_stats(df, ["age"], [])
        assert stats["age"]["missing"] == 10

    def test_empty_numeric_cols(self):
        df    = _make_df()
        stats = _compute_summary_stats(df, [], ["gender"])
        assert "age" not in stats


class TestComputeCorrelations:
    def test_no_high_corr_random_data(self):
        rng = np.random.default_rng(0)
        df  = pd.DataFrame({
            "a": rng.uniform(0, 1, 200),
            "b": rng.uniform(0, 1, 200),
            "c": rng.uniform(0, 1, 200),
        })
        _, pairs = _compute_correlations(df, ["a", "b", "c"])
        assert len(pairs) == 0

    def test_detects_high_corr_pair(self):
        rng = np.random.default_rng(0)
        x   = rng.uniform(0, 1, 200)
        df  = pd.DataFrame({
            "x": x,
            "y": x * 2 + rng.normal(0, 0.001, 200),  # near-perfect correlation
            "z": rng.uniform(0, 1, 200),
        })
        _, pairs = _compute_correlations(df, ["x", "y", "z"])
        assert len(pairs) > 0
        assert pairs[0][0] in ("x", "y")
        assert abs(pairs[0][2]) >= _CORR_HIGH_THRESHOLD

    def test_corr_matrix_symmetric(self):
        df = _make_df()
        matrix, _ = _compute_correlations(df, ["age", "income", "score"])
        assert matrix["age"]["income"] == matrix["income"]["age"]

    def test_single_col_returns_empty(self):
        df = _make_df()
        matrix, pairs = _compute_correlations(df, ["age"])
        assert matrix == {}
        assert pairs == []


class TestComputeOutliers:
    def test_detects_obvious_outlier(self):
        df = _make_df()
        df.loc[0, "income"] = 1e9   # extreme outlier
        report = _compute_outliers(df, ["income"], "target")
        assert report["income"]["n_outliers"] >= 1

    def test_no_outliers_in_uniform(self):
        rng = np.random.default_rng(0)
        df  = pd.DataFrame({
            "x":      np.linspace(0, 100, 200),
            "target": rng.integers(0, 2, 200),
        })
        report = _compute_outliers(df, ["x"], "target")
        # Uniform data: very few or no IQR outliers
        assert report["x"]["n_outliers"] <= 5

    def test_target_excluded_from_outliers(self):
        df     = _make_df()
        report = _compute_outliers(df, ["age", "target"], "target")
        assert "target" not in report

    def test_report_has_fence_keys(self):
        df     = _make_df()
        report = _compute_outliers(df, ["age"], "target")
        assert "lower_fence" in report["age"]
        assert "upper_fence" in report["age"]
        assert "iqr"         in report["age"]


class TestComputeClassBalance:
    def test_classification_balance(self):
        df = _make_df()
        balance = _compute_class_balance(df, "target", "classification")
        assert balance["type"] == "classification"
        assert balance["n_classes"] == 2
        assert "majority_ratio" in balance
        assert "minority_ratio" in balance
        assert 0 < balance["majority_ratio"] <= 1

    def test_regression_returns_type(self):
        df = _make_df()
        df["price"] = np.random.uniform(0, 1e6, len(df))
        balance = _compute_class_balance(df, "price", "regression")
        assert balance["type"] == "regression"

    def test_imbalance_ratio_positive(self):
        df            = _make_df()
        df["target"]  = [0] * 180 + [1] * 20   # 9:1 imbalance
        balance = _compute_class_balance(df, "target", "classification")
        assert balance["imbalance_ratio"] > 1.0


# ---------------------------------------------------------------------------
# Async agent tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_eda_produces_output_keys():
    df    = _make_df()
    agent, _ = _make_agent(df)
    result   = await agent.run(_make_context(df))
    eda = result["agent_outputs"]["eda"]
    assert "summary_stats"     in eda
    assert "correlation_matrix" in eda
    assert "outlier_report"    in eda
    assert "class_balance"     in eda
    assert "plot_ids"          in eda


@pytest.mark.asyncio
async def test_eda_generates_plots():
    df    = _make_df()
    agent, _ = _make_agent(df)
    result   = await agent.run(_make_context(df))
    eda = result["agent_outputs"]["eda"]
    # Should have at least target distribution + numeric distributions
    assert len(eda["plot_ids"]) >= 2


@pytest.mark.asyncio
async def test_eda_upserts_to_sqlite():
    df    = _make_df()
    agent, mcp = _make_agent(df)
    await agent.run(_make_context(df))
    sqlite_calls = [
        c for c in mcp.call_tool.call_args_list
        if c.args[0] == "sqlite"
    ]
    assert len(sqlite_calls) >= 1


@pytest.mark.asyncio
async def test_eda_regression_task():
    df = _make_df()
    df["price"] = np.random.default_rng(0).uniform(0, 1e6, len(df))
    agent, _ = _make_agent(df)
    ctx = _make_context(df, task_type="regression")
    ctx["target_column"] = "price"
    ctx["dataset_profile"]["numeric_cols"] = ["age", "income", "score", "price"]
    result = await agent.run(ctx)
    balance = result["agent_outputs"]["eda"]["class_balance"]
    assert balance["type"] == "regression"


@pytest.mark.asyncio
async def test_eda_handles_empty_numeric_cols():
    """EDA must not crash when there are no numeric feature columns."""
    df = pd.DataFrame({
        "gender": ["M", "F"] * 100,
        "city":   ["London", "Paris"] * 100,
        "target": [0, 1] * 100,
    })
    agent, _ = _make_agent(df)
    ctx = {
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "task_type":     "classification",
        "analysis_id":   "test-no-num",
        "agent_outputs": {},
        "dataset_profile": {
            "numeric_cols":     [],
            "categorical_cols": ["gender", "city"],
            "constant_cols":    [],
            "high_cardinality": [],
            "missing_by_col":   {},
        },
    }
    result = await agent.run(ctx)
    assert "eda" in result["agent_outputs"]
