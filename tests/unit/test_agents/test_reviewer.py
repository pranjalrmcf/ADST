"""
Unit tests: ReviewerAgent.
LLM is mocked. All tests run offline.
Tests cover heuristic review (LLM unavailable) and full mock path.
"""

from __future__ import annotations

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.reviewer import (
    ReviewerAgent,
    _strip_think_tags,
    _build_review_context,
    _heuristic_review,
)
from src.core.config import Settings


# ---------------------------------------------------------------------------
# Pure function tests
# ---------------------------------------------------------------------------

class TestStripThinkTags:
    def test_strips_basic(self):
        text = '<think>reasoning</think>{"verdict": "approve"}'
        assert _strip_think_tags(text) == '{"verdict": "approve"}'

    def test_no_tags_unchanged(self):
        text = '{"score": 8}'
        assert _strip_think_tags(text) == text

    def test_multiline_stripped(self):
        text = "<think>\nlong\nthinking\n</think>{}"
        assert _strip_think_tags(text) == "{}"


class TestBuildReviewContext:
    def test_contains_key_sections(self):
        ctx = _build_review_context(
            task_type="classification",
            user_question="predict churn",
            profile={"fingerprint": {"n_rows": 5000, "n_cols": 20, "missing_ratio": 0.02, "class_imbalance": 0.25}},
            agent_outputs={
                "data_validation":   {"quality_score": 85, "quality_grade": "B", "issues": []},
                "feature_engineering": {"n_features_in": 18, "n_features_out": 22,
                                        "pipeline_success": True, "dropped_features": {}},
                "experimentation":   {"n_models_trained": 3},
                "evaluation":        {"best_model": "xgboost", "best_score": 0.82,
                                      "primary_metric": "f1_weighted", "underperforming": False,
                                      "ranked_models": [{"rank":1,"model_type":"xgboost","cv_mean":0.80,"cv_std":0.02,"f1_weighted":0.82}]},
            },
            leakage_report={"risk_level":"low","risk_score":0.1,"rule_flagged":[],
                            "stat_flagged":[],"llm_flagged":[],"combined_flagged":[],"recommendation":"OK"},
            eval_summary={"best_model":"xgboost","best_metrics":{"f1_weighted":0.82}},
        )
        assert "classification" in ctx
        assert "predict churn" in ctx
        assert "5000" in ctx
        assert "xgboost" in ctx
        assert "0.82" in ctx


class TestHeuristicReview:
    def _make_context(self, quality_score=80, leakage=0.1, best_score=0.75, underperf=False):
        agent_outputs = {
            "data_validation":    {"quality_score": quality_score, "quality_grade": "B", "issues": []},
            "feature_engineering": {"pipeline_success": True},
            "evaluation":         {"best_model": "xgb", "best_score": best_score,
                                   "primary_metric": "f1_weighted", "underperforming": underperf,
                                   "ranked_models": [{"rank":1,"model_type":"xgb","cv_mean":best_score,"cv_std":0.02}]},
        }
        leakage_report = {"risk_score": leakage, "risk_level": "low" if leakage < 0.3 else "high"}
        eval_summary   = {"best_metrics": {"f1_weighted": best_score}}
        return _heuristic_review(agent_outputs, leakage_report, eval_summary, "classification")

    def test_approve_when_clean(self):
        review = self._make_context()
        assert review["overall_verdict"] == "approve"

    def test_approve_with_conditions_when_underperforming(self):
        review = self._make_context(best_score=0.60, underperf=True)
        assert review["overall_verdict"] in ("approve_with_conditions", "reject")

    def test_reject_when_high_leakage(self):
        review = self._make_context(leakage=0.85)
        assert review["overall_verdict"] == "reject"

    def test_dimensions_dict_has_six_keys(self):
        review = self._make_context()
        assert len(review["dimensions"]) == 6

    def test_all_dimension_scores_in_range(self):
        review = self._make_context()
        for dim, data in review["dimensions"].items():
            assert 0 <= data["score"] <= 10, f"{dim} score out of range"

    def test_top_issues_non_empty(self):
        review = self._make_context(leakage=0.85, quality_score=30)
        assert len(review["top_issues"]) >= 1

    def test_recommendations_non_empty(self):
        review = self._make_context()
        assert len(review["recommendations"]) >= 1


# ---------------------------------------------------------------------------
# Async agent tests
# ---------------------------------------------------------------------------

def _make_agent() -> ReviewerAgent:
    settings = Settings()
    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock()
    mcp.call_tool = AsyncMock(return_value={"id": "rev-uuid"})
    return ReviewerAgent(settings=settings, bus=bus, mcp=mcp,
                         trace_id=__import__("uuid").uuid4())


def _make_context(underperf=False):
    return {
        "task_type":     "classification",
        "user_question": "predict loan defaults",
        "analysis_id":   "rev-test-001",
        "agent_outputs": {
            "data_validation":    {"quality_score": 80, "quality_grade": "B", "issues": []},
            "feature_engineering": {"n_features_in": 10, "n_features_out": 12,
                                    "pipeline_success": True, "dropped_features": {}},
            "experimentation":    {"n_models_trained": 3},
            "evaluation":         {"best_model": "xgboost", "best_score": 0.78 if not underperf else 0.40,
                                   "primary_metric": "f1_weighted", "underperforming": underperf,
                                   "ranked_models": [{"rank":1,"model_type":"xgboost","cv_mean":0.78,"cv_std":0.02}]},
        },
        "leakage_report": {"risk_score": 0.1, "risk_level": "low",
                           "rule_flagged":[], "stat_flagged":[], "llm_flagged":[],
                           "combined_flagged":[], "recommendation": "OK"},
        "evaluation_summary": {"best_model":"xgboost","best_metrics":{"f1_weighted":0.78 if not underperf else 0.40}},
        "dataset_profile": {"fingerprint": {"n_rows":5000,"n_cols":12,"missing_ratio":0.02,"class_imbalance":0.25},
                            "high_cardinality":[]},
    }


@pytest.mark.asyncio
async def test_reviewer_heuristic_fallback_on_llm_error():
    """When LLM fails, agent must fall back to heuristic review."""
    agent = _make_agent()
    with patch.object(agent, "_llm_review", side_effect=Exception("Ollama unavailable")):
        result = await agent.run(_make_context())
    rv = result["reviewer_output"]
    assert "overall_verdict" in rv
    assert rv["overall_verdict"] in ("approve", "approve_with_conditions", "reject")
    assert "dimensions" in rv


@pytest.mark.asyncio
async def test_reviewer_with_mocked_llm():
    """Happy path with LLM returning valid JSON."""
    agent = _make_agent()
    mock_review = {
        "dimensions": {
            "data_quality":        {"score": 8, "findings": "Good.", "severity": "ok"},
            "feature_engineering": {"score": 7, "findings": "OK.", "severity": "ok"},
            "leakage_risk":        {"score": 9, "findings": "Low risk.", "severity": "ok"},
            "model_selection":     {"score": 8, "findings": "XGBoost is suitable.", "severity": "ok"},
            "evaluation":          {"score": 8, "findings": "F1=0.78 is acceptable.", "severity": "ok"},
            "deployment_risk":     {"score": 7, "findings": "Standard risks.", "severity": "ok"},
        },
        "top_issues":      ["Monitor for drift"],
        "recommendations": ["Deploy with monitoring", "Set up retraining pipeline"],
        "overall_verdict":   "approve",
        "verdict_reasoning": "Pipeline is solid.",
    }
    with patch.object(agent, "_llm_review", AsyncMock(return_value=mock_review)):
        result = await agent.run(_make_context())
    rv = result["reviewer_output"]
    assert rv["overall_verdict"] == "approve"
    assert rv["acceptance_flag"] is True
    assert rv["reviewer_score"] > 0.5


@pytest.mark.asyncio
async def test_reviewer_acceptance_false_on_reject():
    agent = _make_agent()
    mock_review = {
        "dimensions": {k: {"score": 2, "findings": "Bad.", "severity": "critical"}
                       for k in ["data_quality","feature_engineering","leakage_risk",
                                 "model_selection","evaluation","deployment_risk"]},
        "top_issues":      ["Critical failure"],
        "recommendations": ["Do not deploy"],
        "overall_verdict":   "reject",
        "verdict_reasoning": "Too many critical issues.",
    }
    with patch.object(agent, "_llm_review", AsyncMock(return_value=mock_review)):
        result = await agent.run(_make_context(underperf=True))
    rv = result["reviewer_output"]
    assert rv["overall_verdict"] == "reject"
    assert rv["acceptance_flag"] is False


@pytest.mark.asyncio
async def test_reviewer_persists_recommendations():
    agent = _make_agent()
    with patch.object(agent, "_llm_review", side_effect=Exception("offline")):
        result = await agent.run(_make_context())
    # Should have called sqlite upsert for recommendations
    sqlite_calls = [c for c in agent.mcp.call_tool.call_args_list
                    if c.args[0] == "sqlite"]
    assert len(sqlite_calls) >= 1


@pytest.mark.asyncio
async def test_reviewer_reviewer_score_in_range():
    agent = _make_agent()
    with patch.object(agent, "_llm_review", side_effect=Exception("offline")):
        result = await agent.run(_make_context())
    score = result["reviewer_output"]["reviewer_score"]
    assert 0.0 <= score <= 1.0
