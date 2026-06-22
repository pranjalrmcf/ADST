"""Unit tests: leakage detectors (rule-based and statistical)."""
import pandas as pd
import numpy as np
import pytest
from unittest.mock import MagicMock

from src.ml.leakage import (
    RuleBasedDetector, StatisticalDetector,
    combine_results, risk_level_from_score, ColumnFlag,
)


def _make_rule_config():
    cfg = MagicMock()
    cfg.id_pattern_cols = ["id", "_id", "index", "key", "uuid"]
    cfg.datetime_pattern_cols = ["date", "time", "timestamp", "_at"]
    cfg.target_correlation_threshold = 0.95
    cfg.near_zero_variance_threshold = 0.01
    return cfg


def _make_stat_config():
    cfg = MagicMock()
    cfg.mutual_info_threshold = 0.85
    cfg.auc_threshold = 0.98
    return cfg


def _make_df(n=200, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "user_id":   range(n),              # should be flagged: id pattern + unique identifier
        "age":       rng.integers(18, 80, n),
        "income":    rng.uniform(20000, 150000, n),
        "login_date": [f"2024-01-{(i%28)+1:02d}" for i in range(n)],  # date pattern
        "target":    rng.integers(0, 2, n),
    })


def _make_df_clean(n=200, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age":    rng.integers(18, 80, n),
        "income": rng.uniform(20000, 150000, n),
        "score":  rng.uniform(0, 100, n),
        "target": rng.integers(0, 2, n),
    })


# ── Rule-based tests ──────────────────────────────────────────────────────────

def test_rule_flags_id_pattern():
    df = _make_df()
    detector = RuleBasedDetector(_make_rule_config())
    result = detector.run(df, "target")
    flagged_names = [f.column for f in result.flagged]
    assert "user_id" in flagged_names


def test_rule_flags_date_pattern():
    df = _make_df()
    detector = RuleBasedDetector(_make_rule_config())
    result = detector.run(df, "target")
    flagged_names = [f.column for f in result.flagged]
    assert "login_date" in flagged_names


def test_rule_flags_high_correlation():
    n = 200
    rng = np.random.default_rng(0)
    target = rng.integers(0, 2, n).astype(float)
    df = pd.DataFrame({
        "leaked_col": target * 1000 + rng.normal(0, 0.001, n),  # near-perfect correlation
        "normal_col": rng.uniform(0, 1, n),
        "target":     target.astype(int),
    })
    cfg = _make_rule_config()
    cfg.target_correlation_threshold = 0.95
    detector = RuleBasedDetector(cfg)
    result = detector.run(df, "target")
    flagged_names = [f.column for f in result.flagged]
    assert "leaked_col" in flagged_names


def test_rule_flags_constant_column():
    df = _make_df_clean()
    df["const"] = 42   # zero variance
    detector = RuleBasedDetector(_make_rule_config())
    result = detector.run(df, "target")
    flagged_names = [f.column for f in result.flagged]
    assert "const" in flagged_names


def test_rule_flags_post_event_name():
    df = _make_df_clean()
    df["status_final"] = 1
    detector = RuleBasedDetector(_make_rule_config())
    result = detector.run(df, "target")
    flagged_names = [f.column for f in result.flagged]
    assert "status_final" in flagged_names


def test_rule_clean_columns_not_flagged():
    df = _make_df_clean()
    detector = RuleBasedDetector(_make_rule_config())
    result = detector.run(df, "target")
    # age, income, score should all pass
    flagged = {f.column for f in result.flagged}
    for col in ["age", "income", "score"]:
        assert col not in flagged, f"{col} was incorrectly flagged"


# ── Statistical tests ─────────────────────────────────────────────────────────

def test_stat_flags_perfect_auc():
    n = 200
    target = np.array([0] * (n // 2) + [1] * (n // 2))
    # Feature that perfectly predicts target
    df = pd.DataFrame({
        "perfect_predictor": target.astype(float) + np.random.default_rng(1).normal(0, 0.0001, n),
        "normal_feature":    np.random.default_rng(2).uniform(0, 1, n),
        "target":            target,
    })
    cfg = _make_stat_config()
    cfg.auc_threshold = 0.98
    detector = StatisticalDetector(cfg)
    result = detector.run(df, "target", "classification")
    flagged_names = [f.column for f in result.flagged]
    assert "perfect_predictor" in flagged_names


def test_stat_no_numeric_features_returns_empty():
    df = pd.DataFrame({
        "cat_a":  ["a", "b"] * 50,
        "target": [0, 1] * 50,
    })
    detector = StatisticalDetector(_make_stat_config())
    result = detector.run(df, "target", "classification")
    assert result.flagged == []


# ── Combine tests ─────────────────────────────────────────────────────────────

def test_combine_empty_results():
    from src.ml.leakage import RuleBasedResult, StatisticalResult
    rule = RuleBasedResult(flagged=[], clean=["a", "b"])
    stat = StatisticalResult(flagged=[], clean=["a", "b"], mutual_info={}, auc_scores={})
    combined = combine_results(rule, stat)
    assert combined.risk_score == 0.0
    assert combined.combined_flagged == []


def test_combine_union_of_flags():
    from src.ml.leakage import RuleBasedResult, StatisticalResult
    rule_flag = ColumnFlag("col_a", "rule", "id_pattern", 0.9, "ID column")
    stat_flag = ColumnFlag("col_b", "statistical", "high_mutual_info", 0.9, "High MI")
    rule = RuleBasedResult(flagged=[rule_flag], clean=["col_b"])
    stat = StatisticalResult(flagged=[stat_flag], clean=["col_a"],
                             mutual_info={"col_b": 0.9}, auc_scores={})
    combined = combine_results(rule, stat)
    assert "col_a" in combined.combined_flagged
    assert "col_b" in combined.combined_flagged


# ── Risk level tests ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("score,expected", [
    (0.0,  "none"),
    (0.10, "low"),
    (0.30, "medium"),
    (0.60, "high"),
    (0.80, "critical"),
    (1.0,  "critical"),
])
def test_risk_level_thresholds(score, expected):
    assert risk_level_from_score(score) == expected
