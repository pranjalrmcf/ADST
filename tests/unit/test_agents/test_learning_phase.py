"""
Unit tests: ExperienceScorer, LongitudinalTracker, LearningAgent, SelfEvaluationAgent.
All MCP and ChromaDB calls mocked.
"""
from __future__ import annotations
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.evaluation.experience_scorer import compute_experience_score, ExperienceScore
from src.core.config import Settings


# ---------------------------------------------------------------------------
# ExperienceScorer pure tests
# ---------------------------------------------------------------------------

def _weights():
    return Settings().experience_scoring

def test_perfect_run_scores_high():
    score = compute_experience_score(
        completed_steps=["validate","profile","memory_retrieval","eda","feature_eng",
                         "leakage","experimentation","evaluation","reviewer","architect"],
        expected_steps= ["validate","profile","memory_retrieval","eda","feature_eng",
                         "leakage","experimentation","evaluation","reviewer","architect"],
        primary_metric_value=0.90,
        task_type="classification",
        leakage_risk_score=0.0,
        reviewer_accepted=True,
        total_latency_s=60.0,
        weights=_weights(),
    )
    assert score.total >= 0.80

def test_failed_run_scores_low():
    score = compute_experience_score(
        completed_steps=["validate"],
        expected_steps=["validate","profile","eda","feature_eng","leakage",
                        "experimentation","evaluation","reviewer","architect"],
        primary_metric_value=0.30,
        task_type="classification",
        leakage_risk_score=0.80,
        reviewer_accepted=False,
        total_latency_s=1200.0,
        weights=_weights(),
    )
    assert score.total <= 0.40

def test_score_in_0_1_range():
    for pv in [0.0, 0.5, 1.0]:
        for lr in [0.0, 0.5, 1.0]:
            s = compute_experience_score(
                completed_steps=["validate"],
                expected_steps=["validate","eda"],
                primary_metric_value=pv,
                task_type="classification",
                leakage_risk_score=lr,
                reviewer_accepted=True,
                total_latency_s=100.0,
                weights=_weights(),
            )
            assert 0.0 <= s.total <= 1.0, f"Score out of range: {s.total}"

def test_breakdown_sums_to_total():
    score = compute_experience_score(
        completed_steps=["validate","profile","eda","feature_eng","leakage",
                         "experimentation","evaluation","reviewer","architect"],
        expected_steps=["validate","profile","eda","feature_eng","leakage",
                        "experimentation","evaluation","reviewer","architect"],
        primary_metric_value=0.75,
        task_type="classification",
        leakage_risk_score=0.1,
        reviewer_accepted=True,
        total_latency_s=120.0,
        weights=_weights(),
    )
    bd_sum = sum(score.breakdown.values())
    assert abs(bd_sum - score.total) < 0.01

def test_reviewer_rejection_reduces_score():
    base = compute_experience_score(
        completed_steps=["validate","eda","experimentation","evaluation","reviewer"],
        expected_steps= ["validate","eda","experimentation","evaluation","reviewer"],
        primary_metric_value=0.75,task_type="classification",leakage_risk_score=0.1,
        reviewer_accepted=True,total_latency_s=100.0,weights=_weights(),
    )
    rejected = compute_experience_score(
        completed_steps=["validate","eda","experimentation","evaluation","reviewer"],
        expected_steps= ["validate","eda","experimentation","evaluation","reviewer"],
        primary_metric_value=0.75,task_type="classification",leakage_risk_score=0.1,
        reviewer_accepted=False,total_latency_s=100.0,weights=_weights(),
    )
    assert base.total > rejected.total

def test_high_latency_reduces_score():
    fast = compute_experience_score(
        completed_steps=["validate"],expected_steps=["validate"],
        primary_metric_value=0.8,task_type="classification",leakage_risk_score=0.0,
        reviewer_accepted=True,total_latency_s=30.0,weights=_weights(),
    )
    slow = compute_experience_score(
        completed_steps=["validate"],expected_steps=["validate"],
        primary_metric_value=0.8,task_type="classification",leakage_risk_score=0.0,
        reviewer_accepted=True,total_latency_s=600.0,weights=_weights(),
    )
    assert fast.total >= slow.total


# ---------------------------------------------------------------------------
# LearningAgent tests
# ---------------------------------------------------------------------------

def _make_learning_agent() -> tuple:
    from src.agents.learning_agent import LearningAgent
    settings = Settings()
    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock()

    mcp.call_tool = AsyncMock(side_effect=lambda s,t,**kw: (
        {"id":"ok"} if s == "sqlite" else
        [] if (s=="memory" and t in ("retrieve_similar","count_documents")) else
        {"count":0} if (s=="memory" and t=="count_documents") else
        {"id":"ep-ok"}
    ))

    agent = LearningAgent(settings=settings, bus=bus, mcp=mcp,
                          trace_id=__import__("uuid").uuid4())
    return agent, mcp

def _learning_context():
    return {
        "analysis_id":    "learn-001",
        "task_type":      "classification",
        "user_question":  "predict loan defaults",
        "completed_steps":["validate","profile","eda","feature_eng","leakage",
                           "experimentation","evaluation","reviewer","architect"],
        "dataset_profile": {"fingerprint":{"sha256":"abc123def456","n_rows":5000,"n_cols":12,
                                            "task_type":"classification","target_dtype":"int64",
                                            "class_imbalance":0.2,"numeric_ratio":0.7,
                                            "categorical_ratio":0.3,"missing_ratio":0.01},
                             "feature_summary":"5000 rows, 11 features"},
        "leakage_report":  {"risk_score":0.1,"risk_level":"low","combined_flagged":[]},
        "evaluation_summary":{"best_model":"xgboost","best_metrics":{"f1_weighted":0.82},
                               "primary_metric":"f1_weighted","underperforming":False},
        "reviewer_output": {"acceptance_flag":True,"recommendations":["Deploy with monitoring"]},
        "architect_output":{"serving_notes":"REST API"},
        "experiment_results":[{"model_type":"xgboost","hyperparameters":{"max_depth":5},"cv_mean":0.80,
                               "cv_std":0.02,"cv_scores":[0.78,0.82],"test_metrics":{"f1_weighted":0.82},
                               "feature_importance":{},"artifact_path":"","mlflow_run_id":"","training_time_s":5.0}],
        "memory_context":  [],
        "agent_outputs":   {"feature_engineering":{"fe_decisions":[{"step":"numeric_scaling"}]}},
    }

@pytest.mark.asyncio
async def test_learning_computes_experience_score():
    agent, _ = _make_learning_agent()
    with patch("src.agents.learning_agent.EpisodicMemory") as MockEp:
        MockEp.return_value.store_episode = AsyncMock(return_value="sha")
        with patch("src.agents.learning_agent.ExperienceReplayEngine") as MockRe:
            MockRe.return_value.run = AsyncMock(return_value=[])
            result = await agent.run(_learning_context())
    assert "experience_score" in result
    assert 0.0 <= result["experience_score"] <= 1.0

@pytest.mark.asyncio
async def test_learning_produces_learning_report():
    agent, _ = _make_learning_agent()
    with patch("src.agents.learning_agent.EpisodicMemory") as MockEp:
        MockEp.return_value.store_episode = AsyncMock(return_value="sha")
        with patch("src.agents.learning_agent.ExperienceReplayEngine") as MockRe:
            MockRe.return_value.run = AsyncMock(return_value=[])
            result = await agent.run(_learning_context())
    lr = result["learning_report"]
    assert "experience_score" in lr
    assert "what_succeeded" in lr
    assert "what_failed" in lr
    assert "created_at" in lr

@pytest.mark.asyncio
async def test_learning_episode_stored_on_valid_sha():
    agent, _ = _make_learning_agent()
    stored = {"called": False}
    with patch("src.agents.learning_agent.EpisodicMemory") as MockEp:
        async def mock_store(*a, **kw):
            stored["called"] = True
            return "sha"
        MockEp.return_value.store_episode = mock_store
        with patch("src.agents.learning_agent.ExperienceReplayEngine") as MockRe:
            MockRe.return_value.run = AsyncMock(return_value=[])
            await agent.run(_learning_context())
    assert stored["called"]


# ---------------------------------------------------------------------------
# SelfEvaluationAgent tests
# ---------------------------------------------------------------------------

def _make_self_eval_agent():
    from src.agents.self_evaluation import SelfEvaluationAgent, _score_agent
    settings = Settings()
    bus = MagicMock(); bus.send = AsyncMock()
    mcp = MagicMock(); mcp.call_tool = AsyncMock(return_value={"id":"se-ok"})
    return SelfEvaluationAgent(settings=settings, bus=bus, mcp=mcp,
                               trace_id=__import__("uuid").uuid4())

def _all_agent_outputs():
    return {
        "data_validation":    {"quality_score":82,"quality_grade":"B","issues":[],"n_rows":5000,"n_cols":12},
        "dataset_profiling":  {"fingerprint":{"sha256":"abc"},"numeric_cols":["a"],"categorical_cols":["b"]},
        "eda":                {"summary_stats":{},"correlation_matrix":{},"outlier_report":{},"plot_ids":["p1","p2","p3"]},
        "feature_engineering":{"safe_features":["a","b"],"n_features_in":10,"n_features_out":12,
                               "pipeline_success":True,"dropped_features":{},"memory_hints":[]},
        "leakage_detection":  {"risk_score":0.1,"risk_level":"low","final_flagged":[],"safe_features":["a","b"]},
        "experimentation":    {"n_models_trained":3,"primary_metric":"f1_weighted"},
        "evaluation":         {"best_model":"xgb","best_score":0.82,"ranked_models":[{"rank":1,"model_type":"xgb","cv_mean":0.80,"cv_std":0.02}]},
        "reviewer":           {"overall_verdict":"approve","dimensions":{},"recommendations":["r1"],"reviewer_score":0.8,"acceptance_flag":True},
        "ml_architect":       {"deployment_diagram":"flowchart TD A-->B","serving_diagram":"flowchart LR A-->B","drift_detection":{"method":"PSI"}},
    }

@pytest.mark.asyncio
async def test_self_eval_scores_all_agents():
    agent  = _make_self_eval_agent()
    result = await agent.run({"analysis_id":"se-001","agent_outputs":_all_agent_outputs()})
    assert "agent_scorecards" in result
    assert len(result["agent_scorecards"]) == len(_all_agent_outputs())

@pytest.mark.asyncio
async def test_self_eval_scorecards_have_required_fields():
    agent  = _make_self_eval_agent()
    result = await agent.run({"analysis_id":"se-002","agent_outputs":_all_agent_outputs()})
    for sc in result["agent_scorecards"]:
        assert "agent_name"       in sc
        assert "task_success"     in sc
        assert "output_quality"   in sc
        assert 0.0 <= sc["output_quality"] <= 1.0

@pytest.mark.asyncio
async def test_self_eval_failed_agent_flagged():
    ao = _all_agent_outputs()
    ao["feature_engineering"]["pipeline_success"] = False
    agent  = _make_self_eval_agent()
    result = await agent.run({"analysis_id":"se-003","agent_outputs":ao})
    fe_sc  = next(sc for sc in result["agent_scorecards"] if sc["agent_name"] == "feature_engineering")
    assert not fe_sc["task_success"]

@pytest.mark.asyncio
async def test_self_eval_quality_scores_in_range():
    from src.agents.self_evaluation import _score_agent
    for name, output in _all_agent_outputs().items():
        sc = _score_agent(name, output, "test")
        assert 0.0 <= sc.output_quality <= 1.0, f"{name}: quality={sc.output_quality}"
        assert 0.0 <= sc.tool_usage_accuracy <= 1.0
