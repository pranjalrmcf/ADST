"""Unit tests: AgentEvaluator and WorkflowEvaluator."""
from __future__ import annotations
import pytest
from src.evaluation.agent_evaluator import (
    evaluate_agent, batch_evaluate, aggregate_scorecards,
)
from src.evaluation.workflow_evaluator import evaluate_workflow, WorkflowCheck
from src.core.config import Settings


# ---------------------------------------------------------------------------
# AgentEvaluator
# ---------------------------------------------------------------------------

def _good_outputs():
    return {
        "data_validation": {
            "quality_score": 85, "quality_grade": "B",
            "issues": [], "n_rows": 5000, "n_cols": 12,
        },
        "eda": {
            "summary_stats": {}, "correlation_matrix": {},
            "outlier_report": {}, "plot_ids": ["p1","p2","p3"],
        },
        "evaluation": {
            "best_model": "xgboost", "best_score": 0.82,
            "primary_metric": "f1_weighted", "underperforming": False,
            "ranked_models": [{"rank":1,"model_type":"xgboost","cv_mean":0.80,"cv_std":0.02}],
        },
        "reviewer": {
            "overall_verdict": "approve", "dimensions": {},
            "recommendations": ["Deploy with monitoring."],
            "reviewer_score": 0.8, "acceptance_flag": True,
        },
    }


class TestEvaluateAgent:
    def test_good_validation_output_scores_high(self):
        sc = evaluate_agent("data_validation", _good_outputs()["data_validation"], "a1")
        assert sc.task_success is True
        assert sc.output_quality >= 0.7

    def test_failed_pipeline_scores_low(self):
        output = {"pipeline_success": False, "n_features_out": 0, "n_features_in": 10,
                  "dropped_features": {}, "fe_decisions": [], "memory_hints": [], "safe_features": []}
        sc = evaluate_agent("feature_engineering", output, "a1")
        assert sc.task_success is False
        assert sc.output_quality < 0.5

    def test_tool_accuracy_checks_expected_keys(self):
        sc = evaluate_agent("evaluation", _good_outputs()["evaluation"], "a1")
        assert sc.tool_usage_accuracy > 0.5

    def test_scorecard_has_analysis_id(self):
        sc = evaluate_agent("eda", _good_outputs()["eda"], "my-analysis")
        assert sc.analysis_id == "my-analysis"
        assert sc.agent_name  == "eda"

    def test_all_scores_in_range(self):
        for name, output in _good_outputs().items():
            sc = evaluate_agent(name, output, "a1")
            assert 0.0 <= sc.output_quality    <= 1.0
            assert 0.0 <= sc.tool_usage_accuracy <= 1.0
            assert 0.0 <= sc.reasoning_depth    <= 1.0


class TestBatchEvaluate:
    def test_scores_all_agents(self):
        scs = batch_evaluate(_good_outputs(), "a1")
        assert len(scs) == len(_good_outputs())

    def test_skips_non_dict(self):
        outputs = {**_good_outputs(), "bad_agent": "not a dict"}
        scs = batch_evaluate(outputs, "a1")
        names = [sc.agent_name for sc in scs]
        assert "bad_agent" not in names


class TestAggregateScores:
    def test_aggregate_empty(self):
        agg = aggregate_scorecards([])
        assert agg.n_agents == 0
        assert agg.avg_quality == 0.0

    def test_aggregate_success_rate(self):
        scs = batch_evaluate(_good_outputs(), "a1")
        agg = aggregate_scorecards(scs)
        assert agg.n_agents      == len(_good_outputs())
        assert agg.n_successful  == agg.n_agents   # all good outputs succeed
        assert agg.failure_rate  == 0.0
        assert 0.0 <= agg.avg_quality <= 1.0

    def test_aggregate_identifies_top_bottom(self):
        scs  = batch_evaluate(_good_outputs(), "a1")
        agg  = aggregate_scorecards(scs)
        assert agg.top_agent    != ""
        assert agg.bottom_agent != ""


# ---------------------------------------------------------------------------
# WorkflowEvaluator
# ---------------------------------------------------------------------------

def _good_state():
    return {
        "completed_steps": [
            "validate","profile","eda","feature_eng","leakage",
            "experimentation","evaluation","reviewer","architect","learning","report_gen",
        ],
        "task_type": "classification",
        "experiment_results": [
            {"model_type":"xgboost","cv_mean":0.80,"cv_std":0.02,
             "test_metrics":{"f1_weighted":0.82}},
        ],
        "evaluation_summary": {
            "best_model": "xgboost",
            "best_metrics": {"f1_weighted": 0.82},
            "primary_metric": "f1_weighted",
            "underperforming": False,
        },
        "leakage_report": {"risk_score": 0.1, "combined_flagged": []},
        "reviewer_output": {"overall_verdict": "approve", "acceptance_flag": True},
        "experience_score": 0.78,
        "errors": [],
        "agent_outputs": {"report_generation": {"n_reports": 8}},
    }


class TestWorkflowEvaluator:
    def test_good_pipeline_passes(self):
        report = evaluate_workflow(_good_state(), Settings())
        assert report.passed is True
        assert report.n_critical_failed == 0

    def test_missing_experimentation_fails_critical(self):
        state = _good_state()
        state["completed_steps"] = ["validate","profile","eda","feature_eng","leakage"]
        state["experiment_results"] = []
        state["evaluation_summary"] = {"best_model": "", "best_metrics": {},
                                        "primary_metric": "f1_weighted", "underperforming": True}
        report = evaluate_workflow(state, Settings())
        assert report.n_critical_failed >= 1
        assert not report.passed

    def test_high_leakage_creates_warning(self):
        state = {**_good_state()}
        state["leakage_report"] = {"risk_score": 0.9, "combined_flagged": ["col1"]}
        report = evaluate_workflow(state, Settings())
        leak_check = next(c for c in report.checks if c.name == "leakage_risk_acceptable")
        assert not leak_check.passed

    def test_critical_errors_in_state_fails(self):
        state = {**_good_state(), "errors": ["memory allocation failed"]}
        report = evaluate_workflow(state, Settings())
        err_check = next(c for c in report.checks if c.name == "no_critical_errors")
        assert not err_check.passed
        assert not report.passed

    def test_reviewer_rejected_creates_warning(self):
        state = {**_good_state()}
        state["reviewer_output"] = {"overall_verdict": "reject", "acceptance_flag": False}
        report = evaluate_workflow(state, Settings())
        rv_check = next(c for c in report.checks if c.name == "reviewer_not_rejected")
        assert not rv_check.passed

    def test_summary_string_format(self):
        report = evaluate_workflow(_good_state(), Settings())
        assert "PASS" in report.summary or "FAIL" in report.summary
        assert "/" in report.summary

    def test_failed_checks_property(self):
        state = {**_good_state(), "errors": ["some error"]}
        report = evaluate_workflow(state, Settings())
        failed = report.failed_checks
        assert all(not c.passed for c in failed)

    def test_workflow_check_dataclass(self):
        chk = WorkflowCheck("test", True, "info", "All good", actual=1, expected=1)
        assert chk.name    == "test"
        assert chk.passed  is True
        assert chk.message == "All good"
