"""Unit tests: task detector."""
import pandas as pd
import numpy as np
import pytest
from src.core.enums import TaskType
from src.ml.task_detector import detect_task_type, compute_class_imbalance


def _make_df(target_vals, col_name="target"):
    return pd.DataFrame({"feature1": range(len(target_vals)), col_name: target_vals})


# ── Classification rules ──────────────────────────────────────────────────────

def test_string_target_is_classification():
    df = _make_df(["yes", "no", "yes", "no"] * 10)
    result = detect_task_type(df, "target")
    assert result.task_type == TaskType.CLASSIFICATION
    assert result.confidence == 1.0


def test_bool_target_is_classification():
    df = _make_df([True, False, True, False] * 10)
    result = detect_task_type(df, "target")
    assert result.task_type == TaskType.CLASSIFICATION


def test_low_cardinality_int_is_classification():
    df = _make_df([0, 1, 2, 0, 1, 2] * 10)
    result = detect_task_type(df, "target", classify_threshold=20)
    assert result.task_type == TaskType.CLASSIFICATION
    assert result.n_unique_target == 3


def test_binary_int_pattern_name_is_classification():
    vals = [0, 1] * 50
    df = pd.DataFrame({"feature": range(100), "is_default": vals})
    result = detect_task_type(df, "is_default")
    assert result.task_type == TaskType.CLASSIFICATION


def test_high_cardinality_float_is_regression():
    vals = np.random.uniform(0, 1000, 500).tolist()
    df = _make_df(vals)
    result = detect_task_type(df, "target", classify_threshold=20)
    assert result.task_type == TaskType.REGRESSION
    assert result.confidence >= 0.9


def test_class_labels_populated_for_classification():
    df = _make_df(["A", "B", "C"] * 10)
    result = detect_task_type(df, "target")
    assert set(result.class_labels) == {"A", "B", "C"}


def test_class_labels_empty_for_regression():
    vals = list(range(100))
    df = _make_df(vals)
    result = detect_task_type(df, "target", classify_threshold=20)
    assert result.task_type == TaskType.REGRESSION
    assert result.class_labels == []


def test_missing_target_raises():
    df = pd.DataFrame({"feature": [1, 2, 3]})
    with pytest.raises(ValueError, match="not found"):
        detect_task_type(df, "nonexistent_target")


def test_class_imbalance_binary():
    series = pd.Series([1] * 90 + [0] * 10)
    imbalance = compute_class_imbalance(series)
    assert abs(imbalance - 0.9) < 0.01


def test_class_imbalance_regression_returns_zero():
    series = pd.Series(np.random.uniform(0, 100, 200))
    imbalance = compute_class_imbalance(series)
    assert imbalance == 0.0
