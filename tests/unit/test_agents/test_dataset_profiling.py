"""
Unit tests: DatasetProfilingAgent.
MCP fully mocked — no Ollama, no ChromaDB, no filesystem access.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock
import pandas as pd
import numpy as np

from src.agents.dataset_profiling import (
    DatasetProfilingAgent,
    _profile_to_dict,
    _restore_dtypes,
)
from src.core.config import Settings
from src.core.types import DatasetFingerprint, DatasetProfile
from src.ml.fingerprint import compute_fingerprint


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _clean_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age":      rng.integers(18, 80, n).astype(float),
        "income":   rng.uniform(20000, 150000, n),
        "gender":   rng.choice(["M", "F"], n),
        "category": rng.choice(["A", "B", "C"], n),
        "target":   rng.integers(0, 2, n),
    })


def _make_agent(df: pd.DataFrame) -> tuple[DatasetProfilingAgent, MagicMock]:
    settings = Settings()
    bus      = MagicMock()
    bus.send = AsyncMock()
    mcp      = MagicMock()

    records = df.to_dict(orient="records")

    async def fake_call_tool(server, tool, **kwargs):
        if server == "file" and tool == "read_dataset":
            return {
                "n_rows":  len(df),
                "n_cols":  len(df.columns),
                "columns": df.columns.tolist(),
                "schema":  {c: str(df[c].dtype) for c in df.columns},
                "records": records,
                "path":    "/tmp/data.csv",
            }
        if server == "sqlite" and tool == "upsert":
            return {"id": "mock-uuid"}
        if server == "memory":
            if tool == "count_documents":
                return {"count": 10}   # already seeded
            if tool == "retrieve_similar":
                return []
        return {}

    mcp.call_tool = AsyncMock(side_effect=fake_call_tool)

    agent = DatasetProfilingAgent(
        settings=settings,
        bus=bus,
        mcp=mcp,
        trace_id=__import__("uuid").uuid4(),
    )
    return agent, mcp


# ---------------------------------------------------------------------------
# Pure helper tests
# ---------------------------------------------------------------------------

def test_restore_dtypes_numeric():
    df = pd.DataFrame({"num": ["1.5", "2.5", "3.5"], "cat": ["a", "b", "c"]})
    restored = _restore_dtypes(df)
    assert pd.api.types.is_numeric_dtype(restored["num"])
    assert restored["cat"].dtype == object


def test_profile_to_dict_serialisable():
    """_profile_to_dict must produce a JSON-serialisable dict."""
    import json
    df = _clean_df()
    fp = compute_fingerprint(df, "target", "classification")
    profile = DatasetProfile(
        fingerprint=fp,
        column_dtypes={"age": "float64"},
        numeric_cols=["age", "income"],
        categorical_cols=["gender", "category"],
        datetime_cols=[],
        high_cardinality=[],
        constant_cols=[],
        duplicate_rows=0,
        missing_by_col={"age": 0.0},
        summary_stats={},
        target_stats={"type": "classification", "n_classes": 2},
    )
    d = _profile_to_dict(profile)
    # Must not raise
    json.dumps(d)
    assert "fingerprint" in d
    assert "numeric_cols" in d
    assert "categorical_cols" in d


def test_profile_fingerprint_sha256_in_dict():
    df = _clean_df()
    fp = compute_fingerprint(df, "target", "classification")
    profile = DatasetProfile(
        fingerprint=fp,
        column_dtypes={}, numeric_cols=[], categorical_cols=[],
        datetime_cols=[], high_cardinality=[], constant_cols=[],
        duplicate_rows=0, missing_by_col={}, summary_stats={}, target_stats={},
    )
    d = _profile_to_dict(profile)
    assert d["fingerprint"]["sha256"] == fp.sha256


# ---------------------------------------------------------------------------
# Async agent tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_profiling_produces_dataset_profile():
    df    = _clean_df()
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "task_type":     "classification",
        "analysis_id":   "test-prof-001",
        "agent_outputs": {},
        "warnings":      [],
    })
    assert "dataset_profile" in result
    profile = result["dataset_profile"]
    assert "fingerprint" in profile
    assert "numeric_cols" in profile
    assert "categorical_cols" in profile
    assert profile["fingerprint"]["sha256"] != ""


@pytest.mark.asyncio
async def test_profiling_correct_column_taxonomy():
    df    = _clean_df()
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "task_type":     "classification",
        "analysis_id":   "test-tax",
        "agent_outputs": {},
        "warnings":      [],
    })
    profile = result["dataset_profile"]
    # age and income are numeric, gender and category are categorical
    assert "age"      in profile["numeric_cols"]
    assert "income"   in profile["numeric_cols"]
    assert "gender"   in profile["categorical_cols"]
    assert "category" in profile["categorical_cols"]
    # target excluded from feature cols
    assert "target" not in profile["numeric_cols"]
    assert "target" not in profile["categorical_cols"]


@pytest.mark.asyncio
async def test_profiling_detects_constant_cols():
    df = _clean_df()
    df["const"] = 99
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "task_type":     "classification",
        "analysis_id":   "test-const",
        "agent_outputs": {},
        "warnings":      [],
    })
    profile = result["dataset_profile"]
    assert "const" in profile["constant_cols"]


@pytest.mark.asyncio
async def test_profiling_drops_target_nulls():
    df = _clean_df(n=100)
    df.loc[0:9, "target"] = None   # 10 null targets
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "task_type":     "classification",
        "analysis_id":   "test-null",
        "agent_outputs": {},
        "warnings":      [],
    })
    profiling_out = result["agent_outputs"]["dataset_profiling"]
    assert profiling_out["n_target_nulls_dropped"] == 10
    assert profiling_out["n_rows_after_null_drop"] == 90


@pytest.mark.asyncio
async def test_profiling_fingerprint_deterministic():
    """Same data -> same SHA-256 across two agent runs."""
    df = _clean_df()
    agent1, _ = _make_agent(df)
    agent2, _ = _make_agent(df)

    ctx = {
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "task_type":     "classification",
        "analysis_id":   "test-fp",
        "agent_outputs": {},
        "warnings":      [],
    }

    r1 = await agent1.run(ctx)
    r2 = await agent2.run(ctx)
    assert (r1["dataset_profile"]["fingerprint"]["sha256"] ==
            r2["dataset_profile"]["fingerprint"]["sha256"])


@pytest.mark.asyncio
async def test_profiling_target_stats_classification():
    df    = _clean_df()
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "task_type":     "classification",
        "analysis_id":   "test-ts",
        "agent_outputs": {},
        "warnings":      [],
    })
    ts = result["dataset_profile"]["target_stats"]
    assert ts["type"] == "classification"
    assert "n_classes" in ts
    assert "class_counts" in ts
    assert ts["n_classes"] == 2


@pytest.mark.asyncio
async def test_profiling_target_stats_regression():
    df = _clean_df()
    df["price"] = np.random.default_rng(0).uniform(100000, 1000000, len(df))
    # Use price as continuous target
    df_reg = df.drop(columns=["target"])
    agent, _ = _make_agent(df_reg)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "price",
        "task_type":     "regression",
        "analysis_id":   "test-reg",
        "agent_outputs": {},
        "warnings":      [],
    })
    ts = result["dataset_profile"]["target_stats"]
    assert ts["type"] == "regression"
    assert "mean" in ts
    assert "std" in ts


@pytest.mark.asyncio
async def test_profiling_high_cardinality_detection():
    df = _clean_df()
    # Add a high-cardinality categorical (100 unique values)
    df["city"] = [f"city_{i}" for i in range(len(df))]
    agent, _ = _make_agent(df)
    result   = await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "task_type":     "classification",
        "analysis_id":   "test-hc",
        "agent_outputs": {},
        "warnings":      [],
    })
    profile = result["dataset_profile"]
    assert "city" in profile["high_cardinality"]


@pytest.mark.asyncio
async def test_profiling_persists_fingerprint_to_db():
    df = _clean_df()
    agent, mcp = _make_agent(df)
    await agent.run({
        "dataset_path":  "/tmp/data.csv",
        "target_column": "target",
        "task_type":     "classification",
        "analysis_id":   "test-db",
        "agent_outputs": {},
        "warnings":      [],
    })
    sqlite_calls = [
        c for c in mcp.call_tool.call_args_list
        if c.args[0] == "sqlite" and c.args[1] == "upsert"
    ]
    assert len(sqlite_calls) >= 1
    # Fingerprint must have been passed
    record = sqlite_calls[0].kwargs.get("record", {})
    assert "fingerprint_sha256" in record
    assert record["fingerprint_sha256"] != "pending"
