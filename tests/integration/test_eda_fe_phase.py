"""
Integration tests: EDA -> Feature Engineering pipeline.

Uses a real temporary CSV. sklearn pipeline runs for real.
Plot MCP mocked (no matplotlib rendering needed for CI).
SQLite MCP uses a real temp DB.
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
import aiosqlite

from src.core.config import Settings
from src.database.migrations import init_db
from src.ml.fingerprint import compute_fingerprint, fingerprint_to_metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_csv(tmp_path: Path, n: int = 200) -> Path:
    rng = np.random.default_rng(42)
    df  = pd.DataFrame({
        "age":    rng.integers(18, 80, n).astype(float),
        "income": rng.uniform(20000, 150000, n),
        "gender": rng.choice(["M", "F"], n),
        "target": rng.integers(0, 2, n),
    })
    fpath = tmp_path / "data.csv"
    df.to_csv(fpath, index=False)
    return fpath


def _make_profile_dict(df: pd.DataFrame, target: str = "target") -> dict:
    fp = compute_fingerprint(df, target, "classification")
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


def _make_mcp(csv_path: Path, db_path: str, preprocessing_dir: str) -> MagicMock:
    mcp = MagicMock()
    plot_counter = {"n": 0}

    async def call_tool(server, tool, **kwargs):
        if server == "file" and tool == "read_dataset":
            df = pd.read_csv(str(csv_path))
            return {
                "n_rows":  len(df), "n_cols":  len(df.columns),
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
        if server == "plot" and tool == "save_plot":
            plot_counter["n"] += 1
            return {"id": f"plot-{plot_counter['n']}", "path": "/tmp/fake.png"}
        if server == "memory" and tool == "retrieve_similar":
            return []
        if server == "memory" and tool == "count_documents":
            return {"count": 5}
        return {}

    mcp.call_tool = AsyncMock(side_effect=call_tool)
    return mcp


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_eda_then_fe_full_pipeline(tmp_path):
    """EDA followed by FE — verify state keys produced by each are correct."""
    from src.agents.eda import EDAAgent
    from src.agents.feature_engineering import FeatureEngineeringAgent

    csv_path    = _make_csv(tmp_path)
    db_path     = str(tmp_path / "test.db")
    prep_dir    = str(tmp_path / "preprocessing")
    await init_db(db_path)

    df           = pd.read_csv(str(csv_path))
    profile_dict = _make_profile_dict(df)

    settings     = Settings()
    settings.paths.preprocessing_dir = prep_dir
    bus          = MagicMock(); bus.send = AsyncMock()
    mcp          = _make_mcp(csv_path, db_path, prep_dir)
    tid          = __import__("uuid").uuid4()

    # --- EDA ---
    eda_agent = EDAAgent(settings=settings, bus=bus, mcp=mcp, trace_id=tid)
    eda_ctx   = {
        "dataset_path":    str(csv_path),
        "target_column":   "target",
        "task_type":       "classification",
        "dataset_profile": profile_dict,
        "analysis_id":     "integ-eda-001",
        "agent_outputs":   {},
    }
    eda_result = await eda_agent.run(eda_ctx)
    assert "eda" in eda_result["agent_outputs"]
    eda_out = eda_result["agent_outputs"]["eda"]
    assert eda_out["n_rows"] == len(df)
    assert "summary_stats" in eda_out
    assert "class_balance" in eda_out

    # --- Feature Engineering ---
    fe_agent = FeatureEngineeringAgent(settings=settings, bus=bus, mcp=mcp, trace_id=tid)
    fe_ctx   = {
        **eda_ctx,
        **eda_result,
        "memory_context": [],
    }
    fe_result = await fe_agent.run(fe_ctx)

    assert "preprocessing_artifact" in fe_result
    assert "safe_features"          in fe_result
    assert "target" not in fe_result["safe_features"]

    fe_out = fe_result["agent_outputs"]["feature_engineering"]
    assert fe_out["pipeline_success"] is True
    assert fe_out["n_features_out"]   > 0


@pytest.mark.asyncio
async def test_fe_pipeline_file_written_to_disk(tmp_path):
    """The fitted sklearn pipeline must be persisted as a .joblib file."""
    from src.agents.feature_engineering import FeatureEngineeringAgent

    csv_path    = _make_csv(tmp_path)
    db_path     = str(tmp_path / "persist.db")
    prep_dir    = str(tmp_path / "preprocessing")
    await init_db(db_path)

    df           = pd.read_csv(str(csv_path))
    profile_dict = _make_profile_dict(df)

    settings     = Settings()
    settings.paths.preprocessing_dir = prep_dir
    bus          = MagicMock(); bus.send = AsyncMock()
    mcp          = _make_mcp(csv_path, db_path, prep_dir)

    agent = FeatureEngineeringAgent(
        settings=settings, bus=bus, mcp=mcp,
        trace_id=__import__("uuid").uuid4()
    )
    result = await agent.run({
        "dataset_path":    str(csv_path),
        "target_column":   "target",
        "task_type":       "classification",
        "analysis_id":     "integ-fe-persist",
        "dataset_profile": profile_dict,
        "memory_context":  [],
        "agent_outputs":   {},
    })

    pipeline_path = result["preprocessing_artifact"].get("pipeline_path", "")
    assert pipeline_path != ""
    assert Path(pipeline_path).exists(), f"Pipeline not found at: {pipeline_path}"
    assert pipeline_path.endswith(".joblib")


@pytest.mark.asyncio
async def test_eda_high_corr_detected(tmp_path):
    """EDA must flag highly correlated feature pairs."""
    from src.agents.eda import EDAAgent

    rng = np.random.default_rng(0)
    x   = rng.uniform(0, 1, 200)
    df  = pd.DataFrame({
        "feature_a": x,
        "feature_b": x * 10 + rng.normal(0, 0.001, 200),  # near-perfect corr
        "noise":     rng.uniform(0, 1, 200),
        "target":    rng.integers(0, 2, 200),
    })
    csv_path = tmp_path / "corr.csv"
    df.to_csv(csv_path, index=False)

    db_path  = str(tmp_path / "corr.db")
    await init_db(db_path)
    settings = Settings()
    bus      = MagicMock(); bus.send = AsyncMock()
    mcp      = _make_mcp(csv_path, db_path, str(tmp_path))

    fp = compute_fingerprint(df, "target", "classification")
    profile_d = {
        "fingerprint": fingerprint_to_metadata(fp),
        "feature_summary": fp.feature_summary,
        "column_dtypes": {c: str(df[c].dtype) for c in df.columns},
        "numeric_cols": ["feature_a", "feature_b", "noise"],
        "categorical_cols": [],
        "constant_cols": [], "high_cardinality": [],
        "missing_by_col": {c: 0.0 for c in df.columns},
        "summary_stats": {}, "target_stats": {},
    }

    agent = EDAAgent(settings=settings, bus=bus, mcp=mcp,
                     trace_id=__import__("uuid").uuid4())
    result = await agent.run({
        "dataset_path":    str(csv_path),
        "target_column":   "target",
        "task_type":       "classification",
        "dataset_profile": profile_d,
        "analysis_id":     "integ-corr",
        "agent_outputs":   {},
    })
    eda_out    = result["agent_outputs"]["eda"]
    high_pairs = eda_out["high_corr_pairs"]
    assert len(high_pairs) >= 1
    cols_in_pair = {high_pairs[0][0], high_pairs[0][1]}
    assert "feature_a" in cols_in_pair or "feature_b" in cols_in_pair
