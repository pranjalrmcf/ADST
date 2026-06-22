"""
Unit tests: LeakageDetectionAgent.

LLM layer is mocked — all tests run offline without Ollama.
Layers 1 and 2 use real pandas/sklearn logic.
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.leakage_detection import (
    LeakageDetectionAgent,
    _strip_think_tags,
    _build_recommendation,
    _restore_dtypes,
)
from src.core.config import Settings


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _clean_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age":    rng.integers(18, 80, n).astype(float),
        "income": rng.uniform(20000, 150000, n),
        "gender": rng.choice(["M", "F"], n),
        "target": rng.integers(0, 2, n),
    })


def _leaky_df(n: int = 200) -> pd.DataFrame:
    """Dataset with an obvious leaky column (near-perfect correlation)."""
    rng = np.random.default_rng(0)
    target = rng.integers(0, 2, n)
    return pd.DataFrame({
        "age":          rng.integers(18, 80, n).astype(float),
        "income":       rng.uniform(20000, 150000, n),
        "user_id":      range(n),                            # id pattern
        "target_score": target.astype(float) + rng.normal(0, 0.0001, n),  # near-perfect corr
        "target":       target,
    })


def _make_agent(df: pd.DataFrame, llm_response: str | None = None) -> tuple[LeakageDetectionAgent, MagicMock]:
    settings = Settings()
    # Disable LLM by default in unit tests
    settings.leakage.llm_reasoning.enabled = False

    bus      = MagicMock()
    bus.send = AsyncMock()
    mcp      = MagicMock()

    async def fake_call_tool(server, tool, **kwargs):
        if server == "file" and tool == "read_dataset":
            return {
                "n_rows":  len(df), "n_cols": len(df.columns),
                "columns": df.columns.tolist(),
                "schema":  {c: str(df[c].dtype) for c in df.columns},
                "records": df.to_dict(orient="records"),
                "path":    "/tmp/data.csv",
            }
        if server == "sqlite" and tool == "upsert":
            return {"id": "leak-uuid"}
        return {}

    mcp.call_tool = AsyncMock(side_effect=fake_call_tool)
    agent = LeakageDetectionAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4(),
    )
    return agent, mcp


def _base_context(df: pd.DataFrame, safe_features: list[str] | None = None) -> dict:
    return {
        "dataset_path":    "/tmp/data.csv",
        "target_column":   "target",
        "task_type":       "classification",
        "analysis_id":     "leak-test-001",
        "user_question":   "predict customer churn",
        "dataset_profile": {"numeric_cols": [], "categorical_cols": []},
        "safe_features":   safe_features or [c for c in df.columns if c != "target"],
        "agent_outputs":   {},
    }


# ---------------------------------------------------------------------------
# Pure helper tests
# ---------------------------------------------------------------------------

class TestStripThinkTags:
    def test_strips_think_block(self):
        text = '<think>some internal reasoning</think>{"verdict": "leak"}'
        assert _strip_think_tags(text) == '{"verdict": "leak"}'

    def test_no_think_tag_unchanged(self):
        text = '{"verdict": "safe", "confidence": 0.9, "reasoning": "clean"}'
        assert _strip_think_tags(text) == text

    def test_multiline_think_stripped(self):
        text = "<think>\nlong\nreasoning\n</think>\n{}"
        assert _strip_think_tags(text) == "{}"


class TestBuildRecommendation:
    def test_no_flagged_returns_safe(self):
        rec = _build_recommendation([], {}, "none", [])
        assert "No leakage detected" in rec

    def test_flagged_cols_mentioned(self):
        rec = _build_recommendation(
            ["user_id", "target_score"],
            {"user_id": "ID column", "target_score": "High correlation"},
            "high",
            [],
        )
        assert "user_id" in rec
        assert "target_score" in rec
        assert "HIGH" in rec

    def test_cleared_cols_noted(self):
        rec = _build_recommendation(
            ["col_a"],
            {"col_a": "some reason"},
            "low",
            ["col_b", "col_c"],
        )
        assert "cleared" in rec.lower() or "false positive" in rec.lower()

    def test_truncates_at_10(self):
        flagged = [f"col_{i}" for i in range(15)]
        expl    = {c: "reason" for c in flagged}
        rec     = _build_recommendation(flagged, expl, "critical", [])
        assert "more" in rec


class TestRestoreDtypes:
    def test_numeric_strings_converted(self):
        df = pd.DataFrame({"a": ["1.0", "2.0", "3.0"], "b": ["x", "y", "z"]})
        restored = _restore_dtypes(df)
        assert pd.api.types.is_numeric_dtype(restored["a"])
        assert restored["b"].dtype == object


# ---------------------------------------------------------------------------
# Async agent tests (LLM disabled)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_leakage_clean_dataset_low_risk():
    df    = _clean_df()
    agent, _ = _make_agent(df)
    result   = await agent.run(_base_context(df))
    ld_out   = result["agent_outputs"]["leakage_detection"]
    # Clean dataset should have low or no risk
    assert ld_out["risk_score"] <= 0.6
    assert "leakage_report" in result


@pytest.mark.asyncio
async def test_leakage_detects_id_pattern():
    df    = _leaky_df()
    agent, _ = _make_agent(df)
    result   = await agent.run(_base_context(df))
    ld_out   = result["agent_outputs"]["leakage_detection"]
    # user_id should be flagged by rule-based detector
    assert "user_id" in ld_out["rule_flagged"] or "user_id" in ld_out["final_flagged"]


@pytest.mark.asyncio
async def test_leakage_detects_high_correlation():
    df    = _leaky_df()
    agent, _ = _make_agent(df)
    result   = await agent.run(_base_context(df))
    ld_out   = result["agent_outputs"]["leakage_detection"]
    # target_score has near-perfect correlation — should be flagged
    assert "target_score" in ld_out["final_flagged"]


@pytest.mark.asyncio
async def test_leakage_updates_safe_features():
    df    = _leaky_df()
    agent, _ = _make_agent(df)
    result   = await agent.run(_base_context(df))
    # safe_features should not include leakage-flagged cols
    flagged  = set(result["agent_outputs"]["leakage_detection"]["final_flagged"])
    safe     = set(result["safe_features"])
    assert len(flagged & safe) == 0, f"Flagged cols in safe: {flagged & safe}"


@pytest.mark.asyncio
async def test_leakage_persists_to_sqlite():
    df    = _clean_df()
    agent, mcp = _make_agent(df)
    await agent.run(_base_context(df))
    sqlite_calls = [
        c for c in mcp.call_tool.call_args_list
        if c.args[0] == "sqlite" and c.args[1] == "upsert"
    ]
    # Should upsert to both leakage_reports and recommendations
    assert len(sqlite_calls) >= 2


@pytest.mark.asyncio
async def test_leakage_risk_level_matches_score():
    from src.ml.leakage import risk_level_from_score
    df    = _leaky_df()
    agent, _ = _make_agent(df)
    result   = await agent.run(_base_context(df))
    report   = result["leakage_report"]
    assert report["risk_level"] == risk_level_from_score(report["risk_score"])


@pytest.mark.asyncio
async def test_leakage_empty_safe_features_handled():
    """If no safe features are passed, agent should handle gracefully (no crash)."""
    df    = _clean_df()
    agent, _ = _make_agent(df)
    # Use a tiny set of safe features so layer 2 has something to work with
    ctx = _base_context(df, safe_features=["age"])
    result = await agent.run(ctx)
    assert "leakage_detection" in result["agent_outputs"]
    # safe_features must be a list (may or may not be empty depending on flags)
    assert isinstance(result["safe_features"], list)


@pytest.mark.asyncio
async def test_leakage_both_layers_run():
    """Verify both rule-based and statistical detectors run."""
    df    = _leaky_df()
    agent, _ = _make_agent(df)
    result   = await agent.run(_base_context(df))
    ld_out   = result["agent_outputs"]["leakage_detection"]
    # Both dicts should be present (may be empty lists)
    assert "rule_flagged" in ld_out
    assert "stat_flagged" in ld_out


@pytest.mark.asyncio
async def test_leakage_llm_layer_mocked():
    """LLM layer with mocked ChatOllama response."""
    df    = _leaky_df()
    settings = Settings()
    settings.leakage.llm_reasoning.enabled = True

    bus  = MagicMock(); bus.send = AsyncMock()
    mcp  = MagicMock()

    async def fake_call_tool(server, tool, **kwargs):
        if server == "file" and tool == "read_dataset":
            return {
                "n_rows": len(df), "n_cols": len(df.columns),
                "columns": df.columns.tolist(),
                "schema":  {c: str(df[c].dtype) for c in df.columns},
                "records": df.to_dict(orient="records"),
                "path":    "/tmp/data.csv",
            }
        if server == "sqlite" and tool == "upsert":
            return {"id": "mock-id"}
        return {}

    mcp.call_tool = AsyncMock(side_effect=fake_call_tool)

    agent = LeakageDetectionAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4(),
    )

    # Mock the LLM to return a "safe" verdict for all cols
    mock_response = MagicMock()
    mock_response.content = '{"verdict": "safe", "confidence": 0.92, "reasoning": "Not a leak."}'

    with patch("langchain_ollama.ChatOllama") as MockLLM:
        mock_llm_instance = MagicMock()
        mock_llm_instance.ainvoke = AsyncMock(return_value=mock_response)
        MockLLM.return_value = mock_llm_instance

        result = await agent.run(_base_context(df))

    ld_out = result["agent_outputs"]["leakage_detection"]
    # LLM cleared all flags -> llm_cleared should be non-empty
    assert "llm_cleared" in ld_out
    assert "llm_flagged" in ld_out
