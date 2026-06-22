"""
Unit tests: DataValidationAgent.

The MCP registry is mocked so no filesystem or DB access occurs.
All tests verify the deterministic logic path only.
"""

from __future__ import annotations

import json
import pytest
from unittest.mock import AsyncMock, MagicMock
import pandas as pd
import numpy as np

from src.agents.data_validation import (
    DataValidationAgent,
    _compute_quality_score,
    _grade,
    _infer_dtype,
    _issue,
    _restore_dtypes,
)
from src.core.config import Settings


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_agent(df: pd.DataFrame) -> tuple[DataValidationAgent, MagicMock]:
    """Build a DataValidationAgent with a fully mocked MCP registry."""
    settings = Settings()
    bus      = MagicMock()
    bus.send = AsyncMock()
    mcp      = MagicMock()

    records = df.to_dict(orient="records")

    # file.read_dataset returns DataFrame-style payload
    async def fake_call_tool(server, tool, **kwargs):
        if server == "file" and tool == "read_dataset":
            return {
                "n_rows":   len(df),
                "n_cols":   len(df.columns),
                "columns":  df.columns.tolist(),
                "schema":   {c: str(df[c].dtype) for c in df.columns},
                "records":  records,
                "path":     kwargs.get("path", "/tmp/data.csv"),
            }
        if server == "sqlite" and tool == "upsert":
            return {"id": "test-uuid"}
        return {}

    mcp.call_tool = AsyncMock(side_effect=fake_call_tool)

    agent = DataValidationAgent(
        settings=settings,
        bus=bus,
        mcp=mcp,
        trace_id=__import__("uuid").uuid4(),
    )
    return agent, mcp


def _clean_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age":    rng.integers(18, 80, n).astype(float),
        "income": rng.uniform(20000, 150000, n),
        "gender": rng.choice(["M", "F"], n),
        "target": rng.integers(0, 2, n),
    })


# ---------------------------------------------------------------------------
# Pure function tests (no async needed)
# ---------------------------------------------------------------------------

def test_issue_factory():
    i = _issue("ERROR", "col_a", "Something wrong")
    assert i["severity"] == "ERROR"
    assert i["column"]   == "col_a"
    assert i["message"]  == "Something wrong"


def test_grade_boundaries():
    assert _grade(95)  == "A"
    assert _grade(80)  == "B"
    assert _grade(65)  == "C"
    assert _grade(45)  == "D"
    assert _grade(20)  == "F"
    assert _grade(0)   == "F"
    assert _grade(100) == "A"


def test_quality_score_perfect():
    score = _compute_quality_score(
        n_rows=1000, overall_missing=0.0, dupe_ratio=0.0,
        n_critical=0, n_errors=0, n_warnings=0,
        n_target_nulls=0, n_infinite=0,
    )
    assert score == 100.0


def test_quality_score_critical_deductions():
    score = _compute_quality_score(
        n_rows=1000, overall_missing=0.0, dupe_ratio=0.0,
        n_critical=3, n_errors=0, n_warnings=0,
        n_target_nulls=0, n_infinite=0,
    )
    assert score == max(0.0, 100.0 - 3 * 20)


def test_quality_score_floor_zero():
    score = _compute_quality_score(
        n_rows=10, overall_missing=0.8, dupe_ratio=0.5,
        n_critical=10, n_errors=10, n_warnings=10,
        n_target_nulls=5, n_infinite=5,
    )
    assert score == 0.0


def test_quality_score_small_dataset_deduction():
    score_small = _compute_quality_score(
        n_rows=30, overall_missing=0, dupe_ratio=0,
        n_critical=0, n_errors=0, n_warnings=0,
        n_target_nulls=0, n_infinite=0,
    )
    score_large = _compute_quality_score(
        n_rows=5000, overall_missing=0, dupe_ratio=0,
        n_critical=0, n_errors=0, n_warnings=0,
        n_target_nulls=0, n_infinite=0,
    )
    assert score_small < score_large


def test_infer_dtype_integer():
    s = pd.Series([1, 2, 3, 4])
    assert _infer_dtype(s) == "integer"


def test_infer_dtype_float():
    s = pd.Series([1.0, 2.5, 3.7])
    assert _infer_dtype(s) == "float"


def test_infer_dtype_boolean():
    s = pd.Series([True, False, True])
    assert _infer_dtype(s) == "boolean"


def test_infer_dtype_categorical():
    s = pd.Series(["cat", "dog", "cat", "bird"])
    assert _infer_dtype(s) == "categorical"


def test_restore_dtypes_converts_numeric():
    df = pd.DataFrame({"a": ["1", "2", "3"], "b": ["x", "y", "z"]})
    df_restored = _restore_dtypes(df)
    assert pd.api.types.is_numeric_dtype(df_restored["a"])
    assert df_restored["b"].dtype == object


# ---------------------------------------------------------------------------
# Async agent tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_validation_clean_dataset():
    df    = _clean_df()
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "analysis_id":   "test-123",
        "agent_outputs": {},
        "warnings":      [],
        "errors":        [],
    })
    vr = result["agent_outputs"]["data_validation"]
    assert vr["quality_score"] > 50
    assert vr["quality_grade"] in ("A", "B", "C")
    assert result.get("errors", []) == []


@pytest.mark.asyncio
async def test_validation_detects_constant_column():
    df = _clean_df()
    df["constant_col"] = 42
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "analysis_id":   "test-456",
        "agent_outputs": {},
        "warnings":      [],
        "errors":        [],
    })
    vr       = result["agent_outputs"]["data_validation"]
    col_msgs = [i["message"] for i in vr["issues"]]
    assert any("constant" in m.lower() or "constant_col" in m for m in col_msgs)


@pytest.mark.asyncio
async def test_validation_detects_target_nulls():
    df = _clean_df()
    df.loc[0:9, "target"] = None
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "analysis_id":   "test-789",
        "agent_outputs": {},
        "warnings":      [],
        "errors":        [],
    })
    vr       = result["agent_outputs"]["data_validation"]
    col_msgs = " ".join(i["message"] for i in vr["issues"])
    assert "null" in col_msgs.lower() or "target" in col_msgs.lower()


@pytest.mark.asyncio
async def test_validation_missing_target_column_returns_critical():
    df    = _clean_df()
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "nonexistent_col",
        "analysis_id":   "test-000",
        "agent_outputs": {},
        "warnings":      [],
        "errors":        [],
    })
    assert len(result.get("errors", [])) > 0


@pytest.mark.asyncio
async def test_validation_detects_duplicates():
    df = _clean_df(n=100)
    df = pd.concat([df, df.head(20)], ignore_index=True)  # 20% dupes
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "analysis_id":   "test-dup",
        "agent_outputs": {},
        "warnings":      [],
        "errors":        [],
    })
    vr       = result["agent_outputs"]["data_validation"]
    assert vr["n_duplicate_rows"] == 20


@pytest.mark.asyncio
async def test_validation_detects_infinite_values():
    df = _clean_df()
    df.loc[0, "income"] = float("inf")
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "analysis_id":   "test-inf",
        "agent_outputs": {},
        "warnings":      [],
        "errors":        [],
    })
    vr    = result["agent_outputs"]["data_validation"]
    msgs  = " ".join(i["message"] for i in vr["issues"])
    assert "infinite" in msgs.lower()


@pytest.mark.asyncio
async def test_validation_sets_task_type():
    df    = _clean_df()
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "analysis_id":   "test-tt",
        "agent_outputs": {},
        "warnings":      [],
        "errors":        [],
    })
    assert result.get("task_type") in ("classification", "regression")


@pytest.mark.asyncio
async def test_validation_mcp_upsert_called():
    """Ensure the agent persists a dataset record via SQLite MCP."""
    df = _clean_df()
    agent, mcp = _make_agent(df)
    await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "analysis_id":   "test-persist",
        "agent_outputs": {},
        "warnings":      [],
        "errors":        [],
    })
    sqlite_calls = [
        c for c in mcp.call_tool.call_args_list
        if c.args[0] == "sqlite"
    ]
    assert len(sqlite_calls) >= 1
