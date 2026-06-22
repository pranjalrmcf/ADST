"""
Unit tests: MLArchitectAgent + RCAAgent.
LLM mocked throughout. Diagrams verified for Mermaid syntax keywords.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.ml_architect import (
    MLArchitectAgent,
    _build_deployment_diagram,
    _build_serving_diagram,
    _template_strategy,
)
from src.agents.rca import (
    RCAAgent,
    _investigate,
    _overall_severity,
    _heuristic_rca,
)
from src.core.config import Settings


# ---------------------------------------------------------------------------
# MLArchitectAgent — pure function tests
# ---------------------------------------------------------------------------

class TestDeploymentDiagram:
    def test_contains_mermaid_keyword(self):
        d = _build_deployment_diagram("xgboost", "classification", 15)
        assert "flowchart" in d.lower() or "graph" in d.lower()

    def test_contains_model_name(self):
        d = _build_deployment_diagram("random_forest", "classification", 10)
        assert "Random Forest" in d or "random" in d.lower()

    def test_regression_output_label(self):
        d = _build_deployment_diagram("xgboost_regressor", "regression", 8)
        assert "Regression" in d or "Value" in d

    def test_classification_output_label(self):
        d = _build_deployment_diagram("logistic_regression", "classification", 5)
        assert "Class" in d or "Probability" in d

    def test_monitoring_block_present(self):
        d = _build_deployment_diagram("xgboost", "classification", 10)
        assert "Monitoring" in d or "monitoring" in d.lower() or "Drift" in d


class TestServingDiagram:
    def test_contains_api_block(self):
        d = _build_serving_diagram("xgboost", "classification")
        assert "API" in d or "api" in d.lower()

    def test_contains_client(self):
        d = _build_serving_diagram("xgboost", "classification")
        assert "Client" in d or "client" in d.lower()

    def test_is_valid_mermaid_start(self):
        d = _build_serving_diagram("xgboost", "classification")
        assert d.strip().startswith("flowchart") or d.strip().startswith("graph")


class TestTemplateStrategy:
    def test_has_required_keys(self):
        s = _template_strategy("classification", "xgboost", 10)
        assert "serving_notes"       in s
        assert "monitoring_strategy" in s
        assert "drift_detection"     in s
        assert "retraining_strategy" in s
        assert "risks"               in s

    def test_monitoring_has_metrics(self):
        s = _template_strategy("classification", "xgboost", 10)
        assert len(s["monitoring_strategy"]["key_metrics"]) >= 1

    def test_drift_has_method(self):
        s = _template_strategy("regression", "ridge", 5)
        assert s["drift_detection"]["method"] != ""

    def test_risks_non_empty(self):
        s = _template_strategy("classification", "rf", 15)
        assert len(s["risks"]) >= 1


# ---------------------------------------------------------------------------
# MLArchitectAgent — async tests
# ---------------------------------------------------------------------------

def _make_arch_agent() -> MLArchitectAgent:
    settings = Settings()
    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock(); mcp.call_tool = AsyncMock(return_value={"id":"arch-uuid"})
    return MLArchitectAgent(settings=settings, bus=bus, mcp=mcp,
                            trace_id=__import__("uuid").uuid4())


def _arch_context():
    return {
        "task_type":       "classification",
        "user_question":   "predict fraud",
        "analysis_id":     "arch-test-001",
        "evaluation_summary": {
            "best_model": "xgboost",
            "best_metrics": {"f1_weighted": 0.82, "accuracy": 0.85},
            "underperforming": False,
        },
        "dataset_profile": {"fingerprint": {"n_rows":10000,"n_cols":20,
                                            "class_imbalance":0.05,"missing_ratio":0.01}},
        "preprocessing_artifact": {"feature_names": [f"f{i}" for i in range(15)]},
        "leakage_report": {"risk_score": 0.1, "risk_level": "low"},
        "safe_features": [f"f{i}" for i in range(15)],
        "agent_outputs": {},
    }


@pytest.mark.asyncio
async def test_architect_produces_diagrams_on_llm_failure():
    agent = _make_arch_agent()
    with patch.object(agent, "_llm_strategy", side_effect=Exception("offline")):
        result = await agent.run(_arch_context())
    out = result["architect_output"]
    assert "deployment_diagram" in out
    assert "serving_diagram" in out
    assert "flowchart" in out["deployment_diagram"].lower() or "graph" in out["deployment_diagram"].lower()


@pytest.mark.asyncio
async def test_architect_with_mocked_llm():
    agent = _make_arch_agent()
    mock_strategy = {
        "serving_notes": "Deploy via REST API with FastAPI.",
        "monitoring_strategy": {
            "latency_budget_ms": 150,
            "key_metrics": ["prediction_rate", "positive_rate"],
            "alerting_thresholds": {"null_rate": ">5%"},
            "dashboard_panels": ["Volume over time"],
        },
        "drift_detection": {
            "method": "PSI",
            "features_to_monitor": ["f0", "f1"],
            "check_frequency": "daily",
            "drift_threshold": 0.2,
            "action_on_drift": "Alert and retrain.",
        },
        "retraining_strategy": {
            "trigger": "drift",
            "frequency": "Monthly",
            "min_new_samples": 1000,
            "validation_approach": "champion-challenger",
        },
        "risks": ["Distribution shift", "Label lag"],
    }
    with patch.object(agent, "_llm_strategy", AsyncMock(return_value=mock_strategy)):
        result = await agent.run(_arch_context())
    out = result["architect_output"]
    assert out["drift_detection"]["method"] == "PSI"
    assert "champion-challenger" in out["retraining_strategy"]["validation_approach"]


@pytest.mark.asyncio
async def test_architect_best_model_in_output():
    agent = _make_arch_agent()
    with patch.object(agent, "_llm_strategy", side_effect=Exception("offline")):
        result = await agent.run(_arch_context())
    assert result["architect_output"]["best_model"] == "xgboost"


# ---------------------------------------------------------------------------
# RCAAgent — pure function tests
# ---------------------------------------------------------------------------

class TestInvestigate:
    def _base_outputs(self, quality=80, n_features_out=10, n_features_in=15,
                      cv_mean=0.70, cv_std=0.02, underperf=True):
        return {
            "data_validation":    {"quality_score": quality, "quality_grade": "B", "issues": []},
            "feature_engineering": {"n_features_out": n_features_out, "n_features_in": n_features_in,
                                    "pipeline_success": True, "dropped_features": {}},
            "evaluation":         {"best_model": "xgb", "underperforming": underperf,
                                   "ranked_models": [{"rank":1,"model_type":"xgb",
                                                      "cv_mean":cv_mean,"cv_std":cv_std}]},
        }

    def test_no_causes_for_good_pipeline(self):
        outputs  = self._base_outputs(quality=90, cv_std=0.01, underperf=False)
        leakage  = {"risk_score": 0.05}
        profile  = {"fingerprint": {"n_rows": 5000, "class_imbalance": 0.3}}
        causes   = _investigate(outputs, {}, leakage, profile, "classification")
        # Good pipeline should have few or no critical causes
        high_causes = [c for c in causes if c["severity"] == "high"]
        assert len(high_causes) == 0

    def test_poor_quality_flagged(self):
        outputs  = self._base_outputs(quality=35)
        leakage  = {"risk_score": 0.0}
        profile  = {"fingerprint": {"n_rows": 5000, "class_imbalance": 0.3}}
        causes   = _investigate(outputs, {}, leakage, profile, "classification")
        names    = [c["cause"] for c in causes]
        assert "poor_data_quality" in names

    def test_class_imbalance_flagged(self):
        outputs  = self._base_outputs(quality=80)
        leakage  = {"risk_score": 0.0}
        profile  = {"fingerprint": {"n_rows": 5000, "class_imbalance": 0.95}}
        causes   = _investigate(outputs, {}, leakage, profile, "classification")
        names    = [c["cause"] for c in causes]
        assert "class_imbalance" in names

    def test_high_cv_std_flagged(self):
        outputs  = self._base_outputs(cv_mean=0.70, cv_std=0.15)
        leakage  = {"risk_score": 0.0}
        profile  = {"fingerprint": {"n_rows": 5000, "class_imbalance": 0.3}}
        causes   = _investigate(outputs, {}, leakage, profile, "classification")
        names    = [c["cause"] for c in causes]
        assert "high_cv_variance" in names

    def test_leakage_risk_flagged(self):
        outputs  = self._base_outputs(quality=80)
        leakage  = {"risk_score": 0.65, "combined_flagged": ["leaked_col"]}
        profile  = {"fingerprint": {"n_rows": 5000, "class_imbalance": 0.3}}
        causes   = _investigate(outputs, {}, leakage, profile, "classification")
        names    = [c["cause"] for c in causes]
        assert "residual_leakage_risk" in names

    def test_insufficient_samples_flagged(self):
        # 100 rows, 20 features -> ratio = 4 < threshold 10
        outputs  = self._base_outputs(n_features_out=20, n_features_in=22)
        leakage  = {"risk_score": 0.0}
        profile  = {"fingerprint": {"n_rows": 100, "class_imbalance": 0.3}}
        causes   = _investigate(outputs, {}, leakage, profile, "classification")
        names    = [c["cause"] for c in causes]
        assert "insufficient_training_samples" in names


class TestOverallSeverity:
    def test_high_when_any_high(self):
        causes = [{"severity":"low"},{"severity":"high"},{"severity":"medium"}]
        assert _overall_severity(causes) == "high"

    def test_medium_when_no_high(self):
        causes = [{"severity":"low"},{"severity":"medium"}]
        assert _overall_severity(causes) == "medium"

    def test_low_when_all_low(self):
        causes = [{"severity":"low"}]
        assert _overall_severity(causes) == "low"

    def test_low_when_empty(self):
        assert _overall_severity([]) == "low"


# ---------------------------------------------------------------------------
# RCAAgent — async tests
# ---------------------------------------------------------------------------

def _make_rca_agent() -> RCAAgent:
    settings = Settings()
    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock(); mcp.call_tool = AsyncMock(return_value={"id":"rca-uuid"})
    return RCAAgent(settings=settings, bus=bus, mcp=mcp,
                    trace_id=__import__("uuid").uuid4())


def _rca_context(underperf=True):
    return {
        "task_type":    "classification",
        "analysis_id":  "rca-test-001",
        "agent_outputs": {
            "data_validation":    {"quality_score": 55, "quality_grade": "C", "issues": ["missing values"]},
            "feature_engineering": {"n_features_out": 8, "n_features_in": 12,
                                    "pipeline_success": True, "dropped_features": {}},
            "evaluation":         {"best_model": "xgb", "underperforming": underperf, "best_score": 0.45,
                                   "ranked_models": [{"rank":1,"model_type":"xgb","cv_mean":0.45,"cv_std":0.08}]},
        },
        "evaluation_summary": {"best_model":"xgb","best_metrics":{"f1_weighted":0.45}},
        "leakage_report": {"risk_score": 0.0, "combined_flagged": []},
        "dataset_profile": {"fingerprint": {"n_rows":200,"class_imbalance":0.85}},
    }


@pytest.mark.asyncio
async def test_rca_runs_deterministic_investigation():
    agent  = _make_rca_agent()
    with patch.object(agent, "_llm_rca", side_effect=Exception("offline")):
        result = await agent.run(_rca_context())
    rca = result["rca_output"]
    assert "root_causes" in rca
    assert len(rca["root_causes"]) >= 1   # imbalance 0.85 + quality 55 should trigger


@pytest.mark.asyncio
async def test_rca_severity_set(self=None):
    agent  = _make_rca_agent()
    with patch.object(agent, "_llm_rca", side_effect=Exception("offline")):
        result = await _make_rca_agent().run(_rca_context())
    assert result["rca_output"]["severity"] in ("low","medium","high")


@pytest.mark.asyncio
async def test_rca_action_plan_non_empty():
    agent  = _make_rca_agent()
    with patch.object(agent, "_llm_rca", side_effect=Exception("offline")):
        result = await agent.run(_rca_context())
    assert len(result["rca_output"]["action_plan"]) >= 1


@pytest.mark.asyncio
async def test_rca_with_mocked_llm():
    agent = _make_rca_agent()
    mock_result = {
        "root_causes": [
            {"cause": "class_imbalance", "evidence": "85% majority class.", "severity": "high"}
        ],
        "action_plan": ["Apply SMOTE", "Use class_weight=balanced", "Optimise recall"],
        "estimated_improvement": "10-20% F1 improvement",
        "rca_narrative": "Primary cause is severe class imbalance.",
    }
    with patch.object(agent, "_llm_rca", AsyncMock(return_value=mock_result)):
        result = await agent.run(_rca_context())
    rca = result["rca_output"]
    assert "Apply SMOTE" in rca["action_plan"]
    assert "10-20%" in rca["estimated_improvement"]


@pytest.mark.asyncio
async def test_rca_persists_recommendations():
    agent = _make_rca_agent()
    with patch.object(agent, "_llm_rca", side_effect=Exception("offline")):
        await agent.run(_rca_context())
    sqlite_calls = [c for c in agent.mcp.call_tool.call_args_list
                    if c.args[0] == "sqlite"]
    assert len(sqlite_calls) >= 1
