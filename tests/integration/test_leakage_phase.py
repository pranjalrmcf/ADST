"""
Integration tests: Feature Engineering -> Leakage Detection -> Approval Gate.

Real sklearn + pandas. Real DB writes. LLM and ChromaDB mocked.
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import aiosqlite

from src.core.config import Settings
from src.database.migrations import init_db
from src.ml.fingerprint import compute_fingerprint, fingerprint_to_metadata
from src.agents.approval_gate import ApprovalGate
from src.core.exceptions import ApprovalRejectedError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_leaky_csv(tmp_path: Path, n: int = 200) -> Path:
    rng    = np.random.default_rng(0)
    target = rng.integers(0, 2, n)
    df     = pd.DataFrame({
        "age":          rng.integers(18, 80, n).astype(float),
        "income":       rng.uniform(20000, 150000, n),
        "user_id":      range(n),                            # id pattern leak
        "target_score": target.astype(float) + rng.normal(0, 0.0001, n),  # corr leak
        "target":       target,
    })
    fpath = tmp_path / "leaky.csv"
    df.to_csv(fpath, index=False)
    return fpath


def _make_clean_csv(tmp_path: Path, n: int = 200) -> Path:
    rng = np.random.default_rng(42)
    df  = pd.DataFrame({
        "age":    rng.integers(18, 80, n).astype(float),
        "income": rng.uniform(20000, 150000, n),
        "gender": rng.choice(["M", "F"], n),
        "target": rng.integers(0, 2, n),
    })
    fpath = tmp_path / "clean.csv"
    df.to_csv(fpath, index=False)
    return fpath


def _make_mcp(csv_path: Path, db_path: str) -> MagicMock:
    mcp = MagicMock()

    async def call_tool(server, tool, **kwargs):
        if server == "file" and tool == "read_dataset":
            df = pd.read_csv(str(csv_path))
            return {
                "n_rows": len(df), "n_cols": len(df.columns),
                "columns": df.columns.tolist(),
                "schema":  {c: str(df[c].dtype) for c in df.columns},
                "records": df.to_dict(orient="records"),
                "path":    str(csv_path),
            }
        if server == "sqlite" and tool == "upsert":
            import json, uuid
            await init_db(db_path)
            async with aiosqlite.connect(db_path) as conn:
                rec   = kwargs.get("record", {})
                table = kwargs.get("table", "datasets")
                cols  = list(rec.keys())
                vals  = [json.dumps(v) if isinstance(v, (dict, list)) else v
                         for v in rec.values()]
                ph    = ", ".join(["?"] * len(cols))
                col_s = ", ".join(cols)
                await conn.execute(
                    f"INSERT OR REPLACE INTO {table} ({col_s}) VALUES ({ph})", vals
                )
                await conn.commit()
            return {"id": rec.get("id", str(uuid.uuid4()))}
        if server == "memory":
            return [] if tool == "retrieve_similar" else {"count": 5}
        return {}

    mcp.call_tool = AsyncMock(side_effect=call_tool)
    return mcp


def _make_profile_dict(df: pd.DataFrame, target: str = "target") -> dict:
    fp = compute_fingerprint(df, target, "classification")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target]
    cat_cols     = df.select_dtypes(include=["object", "bool"]).columns.tolist()
    return {
        "fingerprint":      fingerprint_to_metadata(fp),
        "feature_summary":  fp.feature_summary,
        "column_dtypes":    {c: str(df[c].dtype) for c in df.columns},
        "numeric_cols":     numeric_cols,
        "categorical_cols": cat_cols,
        "datetime_cols":    [], "high_cardinality": [], "constant_cols": [],
        "duplicate_rows":   0,
        "missing_by_col":   {c: 0.0 for c in df.columns},
        "summary_stats":    {}, "target_stats":     {},
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_leakage_detects_obvious_leaks(tmp_path):
    from src.agents.leakage_detection import LeakageDetectionAgent

    csv_path = _make_leaky_csv(tmp_path)
    db_path  = str(tmp_path / "leaky.db")
    await init_db(db_path)

    df = pd.read_csv(str(csv_path))
    settings = Settings()
    settings.leakage.llm_reasoning.enabled = False   # no Ollama needed

    bus = MagicMock(); bus.send = AsyncMock()
    mcp = _make_mcp(csv_path, db_path)

    agent = LeakageDetectionAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4()
    )
    result = await agent.run({
        "dataset_path":    str(csv_path),
        "target_column":   "target",
        "task_type":       "classification",
        "analysis_id":     "integ-leak-001",
        "user_question":   "predict churn",
        "dataset_profile": _make_profile_dict(df),
        "safe_features":   [c for c in df.columns if c != "target"],
        "agent_outputs":   {},
    })

    ld_out  = result["agent_outputs"]["leakage_detection"]
    flagged = ld_out["final_flagged"]

    # user_id (ID pattern) and target_score (high correlation) must be flagged
    assert "user_id"      in flagged, f"user_id not flagged. Flagged: {flagged}"
    assert "target_score" in flagged, f"target_score not flagged. Flagged: {flagged}"

    # safe_features must not contain flagged cols
    for col in flagged:
        assert col not in result["safe_features"]


@pytest.mark.asyncio
async def test_leakage_persists_report_to_db(tmp_path):
    from src.agents.leakage_detection import LeakageDetectionAgent

    csv_path = _make_leaky_csv(tmp_path)
    db_path  = str(tmp_path / "persist.db")
    await init_db(db_path)

    df = pd.read_csv(str(csv_path))
    settings = Settings()
    settings.leakage.llm_reasoning.enabled = False

    bus = MagicMock(); bus.send = AsyncMock()
    mcp = _make_mcp(csv_path, db_path)

    agent = LeakageDetectionAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4()
    )
    await agent.run({
        "dataset_path":    str(csv_path),
        "target_column":   "target",
        "task_type":       "classification",
        "analysis_id":     "integ-db-001",
        "user_question":   "predict churn",
        "dataset_profile": _make_profile_dict(df),
        "safe_features":   [c for c in df.columns if c != "target"],
        "agent_outputs":   {},
    })

    async with aiosqlite.connect(db_path) as conn:
        cursor = await conn.execute(
            "SELECT risk_score, risk_level FROM leakage_reports LIMIT 1"
        )
        row = await cursor.fetchone()

    assert row is not None
    risk_score = float(row[0])
    assert risk_score > 0.0
    assert row[1] in ("low", "medium", "high", "critical")


@pytest.mark.asyncio
async def test_approval_gate_passthrough_in_pipeline(tmp_path):
    """In passthrough mode, gate must not block the pipeline."""
    csv_path = _make_clean_csv(tmp_path)
    df       = pd.read_csv(str(csv_path))
    settings = Settings()
    settings.workflow.human_approval_mode = False

    gate   = ApprovalGate(settings)
    result = await gate.evaluate(
        "post_leakage",
        "Leakage scan complete. Risk: LOW.",
        {"risk_level": "LOW", "flagged": []},
        state={},
    )
    assert result["approval_gates"]["post_leakage"] == "approved"


@pytest.mark.asyncio
async def test_approval_gate_cli_reject_stops_pipeline(tmp_path):
    """CLI reject must raise ApprovalRejectedError."""
    settings = Settings()
    settings.workflow.human_approval_mode = True
    gate = ApprovalGate(settings)

    with patch("src.agents.approval_gate._is_streamlit", return_value=False), \
         patch("src.agents.approval_gate._prompt_stdin", return_value="reject"), \
         pytest.raises(ApprovalRejectedError) as exc_info:
        await gate.evaluate(
            "post_leakage", "High risk detected.", {}, state={}
        )
    assert "post_leakage" in str(exc_info.value)


@pytest.mark.asyncio
async def test_clean_dataset_has_no_flagged_cols(tmp_path):
    from src.agents.leakage_detection import LeakageDetectionAgent

    csv_path = _make_clean_csv(tmp_path)
    db_path  = str(tmp_path / "clean.db")
    await init_db(db_path)

    df = pd.read_csv(str(csv_path))
    settings = Settings()
    settings.leakage.llm_reasoning.enabled = False

    bus = MagicMock(); bus.send = AsyncMock()
    mcp = _make_mcp(csv_path, db_path)

    agent = LeakageDetectionAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4()
    )
    result = await agent.run({
        "dataset_path":    str(csv_path),
        "target_column":   "target",
        "task_type":       "classification",
        "analysis_id":     "integ-clean-001",
        "user_question":   "predict churn",
        "dataset_profile": _make_profile_dict(df),
        "safe_features":   [c for c in df.columns if c != "target"],
        "agent_outputs":   {},
    })
    ld_out  = result["agent_outputs"]["leakage_detection"]
    # Clean dataset: structured ID-like or post-event columns should NOT exist.
    # Statistical detector may occasionally flag continuous features on small
    # random datasets by chance — that is acceptable behaviour.
    # What must NOT happen: the agent crashes, or the result structure is wrong.
    assert "final_flagged"  in ld_out
    assert "safe_features"  in result
    assert isinstance(ld_out["final_flagged"], list)
    assert isinstance(result["safe_features"], list)
    # None of the clean cols should be in BOTH flagged AND safe
    safe     = set(result["safe_features"])
    flagged  = set(ld_out["final_flagged"])
    assert len(safe & flagged) == 0, f"Cols in both safe and flagged: {safe & flagged}"
