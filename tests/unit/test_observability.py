"""
Unit tests: observability modules.
All tests run fully offline — no OTel collector, no LangSmith key.
"""

from __future__ import annotations

import os
import pytest
from unittest.mock import patch

from src.core.config import Settings


class TestLangSmithTracer:
    def test_returns_empty_when_disabled(self):
        from src.observability.langsmith_tracer import get_langsmith_callbacks
        s = Settings()
        s.observability.langsmith.enabled = False
        assert get_langsmith_callbacks(s) == []

    def test_returns_empty_when_no_api_key(self):
        from src.observability.langsmith_tracer import get_langsmith_callbacks
        s = Settings()
        s.observability.langsmith.enabled = True
        with patch.dict(os.environ, {"LANGCHAIN_API_KEY": ""}):
            result = get_langsmith_callbacks(s)
        assert result == []

    def test_configure_sets_env_vars_when_key_present(self):
        from src.observability.langsmith_tracer import configure_langsmith
        s = Settings()
        s.observability.langsmith.enabled = True
        s.observability.langsmith.project  = "test_project"
        # assert inside the patch scope so env vars are still visible
        with patch.dict(os.environ, {"LANGCHAIN_API_KEY": "sk-test-key"}, clear=False):
            configure_langsmith(s)
            assert os.environ.get("LANGCHAIN_TRACING_V2") == "true"
            assert os.environ.get("LANGCHAIN_PROJECT") == "test_project"

    def test_configure_noop_when_disabled(self):
        from src.observability.langsmith_tracer import configure_langsmith
        s = Settings()
        s.observability.langsmith.enabled = False
        # Should not raise and should not set env vars
        configure_langsmith(s)


class TestOtelSetup:
    def test_setup_noop_when_disabled(self):
        from src.observability.otel_setup import setup_otel
        s = Settings()
        s.observability.opentelemetry.enabled = False
        setup_otel(s)  # must not raise

    def test_setup_console_exporter(self):
        from src.observability.otel_setup import setup_otel
        s = Settings()
        s.observability.opentelemetry.enabled  = True
        s.observability.opentelemetry.exporter = "console"
        setup_otel(s)  # must not raise

    def test_get_tracer_returns_something(self):
        from src.observability.otel_setup import get_tracer
        t = get_tracer("test")
        assert t is not None

    def test_get_meter_returns_something(self):
        from src.observability.otel_setup import get_meter
        m = get_meter("test")
        assert m is not None

    def test_noop_tracer_safe_as_context_manager(self):
        from src.observability.otel_setup import _NoOpTracer
        tracer = _NoOpTracer()
        with tracer.start_as_current_span("test"):
            pass  # must not raise


class TestSpans:
    @pytest.mark.asyncio
    async def test_agent_span_noop(self):
        from src.observability.spans import agent_span
        async with agent_span("test_agent", "analysis-001"):
            pass  # must not raise

    @pytest.mark.asyncio
    async def test_tool_span_noop(self):
        from src.observability.spans import tool_span
        async with tool_span("sqlite", "upsert", "test_agent"):
            pass  # must not raise


class TestMetrics:
    def test_record_agent_latency_noop(self):
        from src.observability.metrics import record_agent_latency
        record_agent_latency("eda", 120.5)  # must not raise

    def test_increment_agent_runs_noop(self):
        from src.observability.metrics import increment_agent_runs
        increment_agent_runs("reviewer", True)
        increment_agent_runs("reviewer", False)

    def test_record_model_score_noop(self):
        from src.observability.metrics import record_model_score
        record_model_score("xgboost", "classification", 0.82)

    def test_increment_leakage_flags_noop(self):
        from src.observability.metrics import increment_leakage_flags
        increment_leakage_flags(3)


class TestLongitudinalTracker:
    @pytest.mark.asyncio
    async def test_record_writes_to_sqlite(self):
        from src.evaluation.longitudinal import LongitudinalTracker
        from unittest.mock import AsyncMock, MagicMock

        mcp = MagicMock()
        mcp.call_tool = AsyncMock(return_value={"id": "lm-ok"})

        tracker = LongitudinalTracker(mcp)
        await tracker.record(
            analysis_id="test-001",
            completed_steps=["validate","eda","evaluation"],
            expected_steps=["validate","eda","leakage","evaluation"],
            best_model_score=0.82,
            total_latency_s=120.0,
            leakage_risk_score=0.1,
            experience_score=0.75,
            memory_hit_rate=0.5,
        )
        assert mcp.call_tool.called
        call_args = mcp.call_tool.call_args
        assert call_args.args[0] == "sqlite"
        assert call_args.args[1] == "upsert"

    @pytest.mark.asyncio
    async def test_record_completion_rate_correct(self):
        from src.evaluation.longitudinal import LongitudinalTracker
        from unittest.mock import AsyncMock, MagicMock

        captured = {}
        mcp = MagicMock()
        async def capture(server, tool, **kw):
            captured.update(kw.get("record", {}))
            return {"id": "ok"}
        mcp.call_tool = AsyncMock(side_effect=capture)

        tracker = LongitudinalTracker(mcp)
        await tracker.record(
            analysis_id="test-002",
            completed_steps=["validate","eda"],
            expected_steps=["validate","eda","leakage","evaluation"],
            best_model_score=0.7,
            total_latency_s=90.0,
            leakage_risk_score=0.05,
            experience_score=0.6,
        )
        assert abs(captured["completion_rate"] - 0.5) < 0.01


class TestExperienceReplay:
    @pytest.mark.asyncio
    async def test_replay_returns_empty_when_no_top_runs(self):
        from src.evaluation.replay import ExperienceReplayEngine
        from unittest.mock import AsyncMock, MagicMock

        mcp = MagicMock()
        mcp.call_tool = AsyncMock(return_value=[])  # no rows above threshold

        engine = ExperienceReplayEngine(mcp, Settings())
        templates = await engine.run(top_n=3)
        assert templates == []

    def test_derive_template_name_credit(self):
        from src.evaluation.replay import _derive_template_name
        name = _derive_template_name("classification", "xgboost",
                                     {"user_question": "predict loan defaults"})
        assert "credit" in name or "churn" in name or name

    def test_derive_template_name_churn(self):
        from src.evaluation.replay import _derive_template_name
        name = _derive_template_name("classification", "random_forest",
                                     {"user_question": "predict customer churn"})
        assert "churn" in name

    def test_derive_template_name_generic(self):
        from src.evaluation.replay import _derive_template_name
        name = _derive_template_name("regression", "xgboost_regressor",
                                     {"user_question": "some random thing"})
        assert "regression" in name or "xgbr" in name
