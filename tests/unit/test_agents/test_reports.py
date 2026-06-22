"""Unit tests: all report builder functions."""
from __future__ import annotations
import pytest
from src.reports.data_quality    import build_data_quality_report
from src.reports.eda_report       import build_eda_report
from src.reports.leakage_report   import build_leakage_report
from src.reports.model_comparison import build_model_comparison_report
from src.reports.evaluation_report import build_evaluation_report
from src.reports.executive_summary import build_executive_summary
from src.reports.deployment_arch   import build_deployment_arch_report
from src.reports.monitoring_plan   import build_monitoring_plan_report
from src.reports.rca_report        import build_rca_report
from src.reports.learning_report   import build_learning_report_html

def _is_valid_html(html: str) -> bool:
    return "<!DOCTYPE html>" in html and "<html" in html and "</html>" in html

def test_data_quality_report_valid_html():
    html = build_data_quality_report({
        "quality_score":85,"quality_grade":"B","n_rows":5000,"n_cols":12,
        "n_duplicate_rows":5,"overall_missing_ratio":0.02,
        "issues":[{"severity":"WARNING","column":"age","message":"5% missing"}],
        "column_reports":[{"name":"age","dtype_inferred":"integer","unique_count":62,
                           "missing_ratio":0.05,"is_constant":False,"sample_values":[25,30]}]
    })
    assert _is_valid_html(html)
    assert "Grade" in html
    assert "Quality Score" in html

def test_eda_report_valid_html():
    html = build_eda_report({
        "n_rows":1000,"n_cols":5,
        "summary_stats":{"age":{"mean":35,"std":10,"min":18,"max":80,"missing":0}},
        "outlier_report":{"age":{"n_outliers":3,"pct_outliers":0.003,"lower_fence":5,"upper_fence":75}},
        "class_balance":{"type":"classification","n_classes":2,
                         "counts":{"0":800,"1":200},"ratios":{"0":0.8,"1":0.2},
                         "majority_ratio":0.8,"minority_ratio":0.2,"imbalance_ratio":4.0},
        "high_corr_pairs":[("age","income",0.92)],
        "plot_ids":["p1","p2"],
    })
    assert _is_valid_html(html)
    assert "EDA" in html

def test_leakage_report_valid_html():
    html = build_leakage_report({
        "risk_score":0.3,"risk_level":"medium",
        "rule_flagged":["user_id"],"stat_flagged":[],"llm_flagged":[],
        "combined_flagged":["user_id"],
        "explanations":{"user_id":"ID column"},
        "recommendation":"Drop user_id",
    })
    assert _is_valid_html(html)
    assert "user_id" in html
    assert "MEDIUM" in html

def test_model_comparison_valid_html():
    html = build_model_comparison_report({
        "task_type":"classification",
        "evaluation":{"best_model":"xgboost","comparison_table":[
            {"rank":1,"model":"xgboost","cv_mean":0.80,"cv_std":0.02,"F1 (weighted)":0.82},
            {"rank":2,"model":"random_forest","cv_mean":0.78,"cv_std":0.02,"F1 (weighted)":0.78},
        ]},
    })
    assert _is_valid_html(html)
    assert "xgboost" in html

def test_evaluation_report_valid_html():
    html = build_evaluation_report({
        "task_type":"classification",
        "evaluation_summary":{
            "best_model":"xgboost","best_metrics":{"f1_weighted":0.82,"accuracy":0.84},
            "underperforming":False,"primary_metric":"f1_weighted",
        },
    })
    assert _is_valid_html(html)
    assert "xgboost" in html
    assert "acceptable" in html.lower()

def test_executive_summary_valid_html():
    html = build_executive_summary({
        "task_type":"classification","user_question":"predict churn",
        "agent_outputs":{
            "data_validation":{"quality_grade":"B"},
            "reviewer":{"overall_verdict":"approve","recommendations":["Deploy now"]},
        },
        "evaluation_summary":{"best_model":"xgboost","best_metrics":{"f1_weighted":0.82},
                               "primary_metric":"f1_weighted","underperforming":False},
        "leakage_report":{"risk_level":"low","risk_score":0.1,"combined_flagged":[]},
        "experience_score":0.78,
    })
    assert _is_valid_html(html)
    assert "Executive" in html
    assert "churn" in html

def test_deployment_arch_valid_html():
    html = build_deployment_arch_report({
        "best_model":"xgboost","n_features":12,
        "deployment_diagram":"flowchart TD\n    A[Input] --> B[Model]",
        "serving_diagram":"flowchart LR\n    Client --> API",
        "serving_notes":"Deploy via REST API.",
        "risks":["Distribution shift"],
    })
    assert _is_valid_html(html)
    assert "mermaid" in html.lower()

def test_monitoring_plan_valid_html():
    html = build_monitoring_plan_report({
        "monitoring_strategy":{"latency_budget_ms":200,
                               "key_metrics":["prediction_rate"],
                               "alerting_thresholds":{"null_rate":">5%"},
                               "dashboard_panels":["Volume"]},
        "drift_detection":{"method":"PSI","check_frequency":"daily",
                           "drift_threshold":0.2,"action_on_drift":"Retrain",
                           "features_to_monitor":["age"]},
        "retraining_strategy":{"trigger":"drift","frequency":"Monthly",
                               "min_new_samples":500,"validation_approach":"champion-challenger"},
    })
    assert _is_valid_html(html)
    assert "PSI" in html

def test_rca_report_valid_html():
    html = build_rca_report({
        "root_causes":[{"cause":"class_imbalance","evidence":"85% majority.","severity":"high"}],
        "severity":"high","action_plan":["Apply SMOTE"],
        "estimated_improvement":"10-20%","rca_narrative":"Severe imbalance.",
    })
    assert _is_valid_html(html)
    assert "class_imbalance" in html

def test_rca_report_empty_data():
    html = build_rca_report({})
    assert "RCA" in html   # minimal fallback

def test_learning_report_valid_html():
    html = build_learning_report_html({
        "learning_report":{
            "experience_score":0.75,"score_breakdown":{"model_metric_contrib":0.22},
            "what_was_learned":"Completed classification pipeline.",
            "what_succeeded":["High F1 score"],
            "what_failed":[],"what_to_reuse":["XGBoost"],"what_to_avoid":[],
            "episode_stored":True,"templates_created":["credit_risk_xgb_template"],
            "created_at":"2024-01-01T00:00:00Z",
        },
        "agent_scorecards":[{"agent_name":"evaluation","task_success":True,
                              "output_quality":0.85,"tool_usage_accuracy":1.0,"failure_modes":[]}],
    })
    assert _is_valid_html(html)
    assert "Learning Report" in html
    assert "0.75" in html

def test_all_reports_handle_empty_data():
    """All report builders must not crash on empty/minimal input."""
    builders = [
        (build_data_quality_report,   {}),
        (build_eda_report,            {}),
        (build_leakage_report,        {}),
        (build_model_comparison_report, {}),
        (build_evaluation_report,     {}),
        (build_executive_summary,     {}),
        (build_deployment_arch_report, {}),
        (build_monitoring_plan_report, {}),
        (build_rca_report,            {}),
        (build_learning_report_html,  {}),
    ]
    for fn, data in builders:
        try:
            html = fn(data)
            assert isinstance(html, str), f"{fn.__name__} returned non-string"
            assert len(html) > 0, f"{fn.__name__} returned empty string"
        except Exception as e:
            pytest.fail(f"{fn.__name__} raised {e}")
