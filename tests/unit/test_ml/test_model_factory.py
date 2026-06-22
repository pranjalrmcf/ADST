"""Unit tests: model factory."""
import pytest
from unittest.mock import MagicMock
from src.core.enums import TaskType
from src.ml.model_factory import (
    get_candidates, get_primary_metric, get_all_metrics, ModelCandidate
)


def _make_settings(task_type="classification"):
    cfg = MagicMock()
    cfg.random_state = 42
    cfg.classification_candidates = ["logistic_regression", "random_forest", "xgboost"]
    cfg.regression_candidates = ["linear_regression", "random_forest_regressor", "xgboost_regressor"]
    return cfg


def test_get_classification_candidates():
    settings = _make_settings()
    candidates = get_candidates(TaskType.CLASSIFICATION, settings)
    assert len(candidates) == 3
    names = [c.display_name for c in candidates]
    assert "Logistic Regression" in names
    assert "Random Forest" in names
    assert "XGBoost" in names


def test_get_regression_candidates():
    settings = _make_settings()
    candidates = get_candidates(TaskType.REGRESSION, settings)
    assert len(candidates) == 3
    names = [c.display_name for c in candidates]
    assert "Ridge Regression" in names
    assert "Random Forest Regressor" in names
    assert "XGBoost Regressor" in names


def test_candidates_are_buildable():
    settings = _make_settings()
    for candidate in get_candidates(TaskType.CLASSIFICATION, settings):
        model = candidate.build()
        assert model is not None


def test_candidate_build_with_custom_params():
    settings = _make_settings()
    candidates = get_candidates(TaskType.CLASSIFICATION, settings)
    rf = next(c for c in candidates if "Random Forest" in c.display_name)
    model = rf.build({"n_estimators": 10, "max_depth": 3})
    assert model.n_estimators == 10
    assert model.max_depth == 3


def test_unknown_candidate_skipped():
    settings = _make_settings()
    settings.classification_candidates = ["logistic_regression", "nonexistent_model"]
    candidates = get_candidates(TaskType.CLASSIFICATION, settings)
    assert len(candidates) == 1


def test_empty_candidates_raises():
    settings = _make_settings()
    settings.classification_candidates = []
    with pytest.raises(ValueError, match="No valid model candidates"):
        get_candidates(TaskType.CLASSIFICATION, settings)


def test_primary_metric_classification():
    assert get_primary_metric("classification") == "f1_weighted"


def test_primary_metric_regression():
    assert get_primary_metric("regression") == "r2"


def test_all_metrics_classification():
    metrics = get_all_metrics("classification")
    assert "accuracy" in metrics
    assert "recall_weighted" in metrics
    assert "roc_auc_ovr" in metrics


def test_all_metrics_regression():
    metrics = get_all_metrics("regression")
    assert "mae" in metrics
    assert "rmse" in metrics
    assert "r2" in metrics


def test_search_space_callable():
    """Each search space param must be a callable (for Optuna trial API)."""
    settings = _make_settings()
    for candidate in get_candidates(TaskType.CLASSIFICATION, settings):
        for param_name, sampler in candidate.search_space.items():
            assert callable(sampler), f"{candidate.display_name}.{param_name} is not callable"
