"""
Integration tests: Reviewer -> Architect -> RCA reflection phase.

All LLM calls mocked (no Ollama needed).
Real DB writes. Real deterministic logic.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import aiosqlite

from src.core.config import Settings
from src.database.migrations import init_db


def _make_mcp(db_path: str) -> MagicMock:
    mcp = MagicMock()

    async def call_tool(server, tool, **kwargs):
        if server == "sqlite" and tool == "upsert":
            import json, uuid
            await init_db(db_path)
            async with aiosqlite.connect(db_path) as conn:
                rec   = kwargs.get("record", {})
                table = kwargs.get("table", "recommendations")
                cols  = list(rec.keys())
                vals  = [json.dumps(v) if isinstance(v,(dict,list)) else v for v in rec.values()]
                ph    = ", ".join(["?"]*len(cols))
                await conn.execute(
                    f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({ph})", vals
                )
                await conn.commit()
            return {"id": rec.get("id", str(__import__("uuid").uuid4()))}
        return {}

    mcp.call_tool = AsyncMock(side_effect=call_tool)
    return mcp


def _make_shared_context(underperf=False):
    return {
        "task_type":      "classification",
        "user_question":  "predict loan defaults",
        "analysis_id":    "integ-ref-001",
        "agent_outputs": {
            "data_validation":    {"quality_score": 78, "quality_grade": "B", "issues": []},
            "feature_engineering": {"n_features_in": 10, "n_features_out": 13,
                                    "pipeline_success": True, "dropped_features": {}},
            "experimentation":    {"n_models_trained": 3},
            "evaluation":         {
                "best_model": "xgboost", "best_score": 0.35 if underperf else 0.78,
                "primary_metric": "f1_weighted", "underperforming": underperf,
                "ranked_models": [{"rank":1,"model_type":"xgboost",
                                   "cv_mean":0.35 if underperf else 0.78,"cv_std":0.03}],
            },
        },
        "leakage_report": {
            "risk_score": 0.1, "risk_level": "low",
            "rule_flagged":[], "stat_flagged":[], "llm_flagged":[],
            "combined_flagged":[], "recommendation": "All clear.",
        },
        "evaluation_summary": {
            "best_model": "xgboost",
            "best_metrics": {"f1_weighted": 0.35 if underperf else 0.78},
            "underperforming": underperf,
            "primary_metric": "f1_weighted",
        },
        "dataset_profile": {
            "fingerprint": {"n_rows":5000,"n_cols":12,"missing_ratio":0.02,"class_imbalance":0.25},
            "high_cardinality": [],
        },
        "preprocessing_artifact": {"feature_names": [f"f{i}" for i in range(13)]},
        "safe_features": [f"f{i}" for i in range(13)],
    }


@pytest.mark.asyncio
async def test_reviewer_produces_verdict(tmp_path):
    from src.agents.reviewer import ReviewerAgent

    db_path  = str(tmp_path / "ref.db")
    await init_db(db_path)
    settings = Settings()
    bus      = MagicMock(); bus.send = AsyncMock()
    mcp      = _make_mcp(db_path)

    agent = ReviewerAgent(settings=settings, bus=bus, mcp=mcp,
                          trace_id=__import__("uuid").uuid4())

    with patch.object(agent, "_llm_review", side_effect=Exception("offline")):
        result = await agent.run(_make_shared_context())

    rv = result["reviewer_output"]
    assert rv["overall_verdict"] in ("approve","approve_with_conditions","reject")
    assert "dimensions" in rv
    assert len(rv["dimensions"]) == 6


@pytest.mark.asyncio
async def test_architect_produces_mermaid_diagrams(tmp_path):
    from src.agents.ml_architect import MLArchitectAgent

    db_path  = str(tmp_path / "arch.db")
    await init_db(db_path)
    settings = Settings()
    bus      = MagicMock(); bus.send = AsyncMock()
    mcp      = _make_mcp(db_path)

    agent = MLArchitectAgent(settings=settings, bus=bus, mcp=mcp,
                             trace_id=__import__("uuid").uuid4())

    with patch.object(agent, "_llm_strategy", side_effect=Exception("offline")):
        result = await agent.run(_make_shared_context())

    out = result["architect_output"]
    assert "deployment_diagram" in out
    assert "serving_diagram" in out
    # Both must start with valid Mermaid
    for key in ("deployment_diagram", "serving_diagram"):
        d = out[key].strip()
        assert d.startswith("flowchart") or d.startswith("graph"), \
            f"{key} does not start with valid Mermaid: {d[:50]}"


@pytest.mark.asyncio
async def test_rca_triggered_on_underperformance(tmp_path):
    from src.agents.rca import RCAAgent

    db_path  = str(tmp_path / "rca.db")
    await init_db(db_path)
    settings = Settings()
    bus      = MagicMock(); bus.send = AsyncMock()
    mcp      = _make_mcp(db_path)

    agent = RCAAgent(settings=settings, bus=bus, mcp=mcp,
                     trace_id=__import__("uuid").uuid4())

    with patch.object(agent, "_llm_rca", side_effect=Exception("offline")):
        result = await agent.run(_make_shared_context(underperf=True))

    rca = result["rca_output"]
    assert len(rca["root_causes"]) >= 1
    assert len(rca["action_plan"]) >= 1
    assert rca["severity"] in ("low","medium","high")


@pytest.mark.asyncio
async def test_full_reflection_chain(tmp_path):
    """Reviewer -> Architect -> RCA (conditional) in sequence."""
    from src.agents.reviewer   import ReviewerAgent
    from src.agents.ml_architect import MLArchitectAgent
    from src.agents.rca         import RCAAgent

    db_path  = str(tmp_path / "chain.db")
    await init_db(db_path)
    settings = Settings()
    bus      = MagicMock(); bus.send = AsyncMock()
    mcp      = _make_mcp(db_path)
    tid      = __import__("uuid").uuid4()

    ctx = _make_shared_context(underperf=True)

    # Step 1: Reviewer
    rev_agent = ReviewerAgent(settings=settings, bus=bus, mcp=mcp, trace_id=tid)
    with patch.object(rev_agent, "_llm_review", side_effect=Exception("offline")):
        rev_result = await rev_agent.run(ctx)

    ctx = {**ctx, **rev_result}
    assert "reviewer_output" in ctx

    # Step 2: Architect
    arch_agent = MLArchitectAgent(settings=settings, bus=bus, mcp=mcp, trace_id=tid)
    with patch.object(arch_agent, "_llm_strategy", side_effect=Exception("offline")):
        arch_result = await arch_agent.run(ctx)

    ctx = {**ctx, **arch_result}
    assert "architect_output" in ctx

    # Step 3: RCA (underperformance triggered)
    rca_agent = RCAAgent(settings=settings, bus=bus, mcp=mcp, trace_id=tid)
    with patch.object(rca_agent, "_llm_rca", side_effect=Exception("offline")):
        rca_result = await rca_agent.run(ctx)

    assert "rca_output" in rca_result
    rca = rca_result["rca_output"]
    assert len(rca["root_causes"]) >= 1
    assert len(rca["action_plan"]) >= 1

    # Verify DB has recommendations from all three agents
    async with aiosqlite.connect(db_path) as conn:
        cursor = await conn.execute("SELECT COUNT(*) FROM recommendations")
        count  = (await cursor.fetchone())[0]
    assert count >= 3
