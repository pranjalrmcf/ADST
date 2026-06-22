"""
src/ml/model_factory.py
-----------------------
Factory pattern for ML model candidates.

All hyperparameter search spaces are defined here — deterministic,
version-controlled, zero LLM involvement.

The ExperimentationAgent calls:
  get_candidates(task_type, settings)  -> list[ModelCandidate]

Each ModelCandidate wraps a sklearn-compatible estimator and its
Optuna search space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.core.enums import ModelType, TaskType
from src.core.logging import get_logger

log = get_logger(__name__)


@dataclass
class ModelCandidate:
    """
    Wraps a model class with its default params and Optuna search space.

    search_space: dict mapping param_name -> callable(trial) -> value
                  Compatible with Optuna trial API.
    """
    model_type:   ModelType
    display_name: str
    model_class:  type
    default_params: dict[str, Any]
    search_space:   dict[str, Callable]      # param_name -> trial sampler
    primary_metric: str                       # 'f1_weighted' | 'r2' etc.
    fit_params:     dict[str, Any] = field(default_factory=dict)

    def build(self, params: dict[str, Any] | None = None) -> BaseEstimator:
        """Instantiate the estimator with given or default params."""
        merged = {**self.default_params, **(params or {})}
        return self.model_class(**merged)


# ---------------------------------------------------------------------------
# Classification candidates
# ---------------------------------------------------------------------------

def _logistic_regression_candidate(random_state: int) -> ModelCandidate:
    return ModelCandidate(
        model_type=ModelType.LOGISTIC_REGRESSION,
        display_name="Logistic Regression",
        model_class=LogisticRegression,
        default_params={
            "random_state": random_state,
            "max_iter": 1000,
            "solver": "lbfgs",
        },
        search_space={
            "C":       lambda trial: trial.suggest_float("C", 1e-4, 1e2, log=True),
            "penalty": lambda trial: trial.suggest_categorical("penalty", ["l2"]),
            "solver":  lambda trial: trial.suggest_categorical(
                "solver", ["lbfgs", "saga"]
            ),
        },
        primary_metric="f1_weighted",
    )


def _random_forest_classifier_candidate(random_state: int) -> ModelCandidate:
    return ModelCandidate(
        model_type=ModelType.RANDOM_FOREST,
        display_name="Random Forest",
        model_class=RandomForestClassifier,
        default_params={
            "random_state": random_state,
            "n_jobs": -1,
        },
        search_space={
            "n_estimators":       lambda trial: trial.suggest_int("n_estimators", 50, 500),
            "max_depth":          lambda trial: trial.suggest_int("max_depth", 3, 20),
            "min_samples_split":  lambda trial: trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf":   lambda trial: trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features":       lambda trial: trial.suggest_categorical(
                "max_features", ["sqrt", "log2", None]
            ),
            "class_weight":       lambda trial: trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
        },
        primary_metric="f1_weighted",
    )


def _xgboost_classifier_candidate(random_state: int) -> ModelCandidate:
    import subprocess, sys
    # Auto-detect GPU: use cuda if nvidia-smi is available, else cpu
    try:
        subprocess.check_output(["nvidia-smi"], stderr=subprocess.DEVNULL)
        _device = "cuda"
        _tree_method = "hist"   # hist + cuda is fastest on GPU
    except Exception:
        _device = "cpu"
        _tree_method = "hist"

    return ModelCandidate(
        model_type=ModelType.XGBOOST,
        display_name="XGBoost",
        model_class=XGBClassifier,
        default_params={
            "random_state":      random_state,
            "eval_metric":       "logloss",
            "verbosity":         0,
            "n_jobs":            -1,
            "use_label_encoder": False,
            "tree_method":       _tree_method,
            "device":            _device,
        },
        search_space={
            "n_estimators":       lambda trial: trial.suggest_int("n_estimators", 50, 500),
            "max_depth":          lambda trial: trial.suggest_int("max_depth", 2, 10),
            "learning_rate":      lambda trial: trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample":          lambda trial: trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":   lambda trial: trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight":   lambda trial: trial.suggest_int("min_child_weight", 1, 10),
            "gamma":              lambda trial: trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha":          lambda trial: trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":         lambda trial: trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "scale_pos_weight":   lambda trial: trial.suggest_float("scale_pos_weight", 1.0, 10.0),
        },
        primary_metric="f1_weighted",
    )


# ---------------------------------------------------------------------------
# Regression candidates
# ---------------------------------------------------------------------------

def _linear_regression_candidate(random_state: int) -> ModelCandidate:
    return ModelCandidate(
        model_type=ModelType.LINEAR_REGRESSION,
        display_name="Ridge Regression",
        model_class=Ridge,
        default_params={"random_state": random_state},
        search_space={
            "alpha":    lambda trial: trial.suggest_float("alpha", 1e-4, 1e3, log=True),
            "fit_intercept": lambda trial: trial.suggest_categorical("fit_intercept", [True, False]),
        },
        primary_metric="r2",
    )


def _random_forest_regressor_candidate(random_state: int) -> ModelCandidate:
    return ModelCandidate(
        model_type=ModelType.RANDOM_FOREST_REGRESSOR,
        display_name="Random Forest Regressor",
        model_class=RandomForestRegressor,
        default_params={
            "random_state": random_state,
            "n_jobs": -1,
        },
        search_space={
            "n_estimators":      lambda trial: trial.suggest_int("n_estimators", 50, 500),
            "max_depth":         lambda trial: trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": lambda trial: trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf":  lambda trial: trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features":      lambda trial: trial.suggest_categorical(
                "max_features", ["sqrt", "log2", None]
            ),
        },
        primary_metric="r2",
    )


def _xgboost_regressor_candidate(random_state: int) -> ModelCandidate:
    import subprocess
    try:
        subprocess.check_output(["nvidia-smi"], stderr=subprocess.DEVNULL)
        _device = "cuda"; _tree_method = "hist"
    except Exception:
        _device = "cpu";  _tree_method = "hist"

    return ModelCandidate(
        model_type=ModelType.XGBOOST_REGRESSOR,
        display_name="XGBoost Regressor",
        model_class=XGBRegressor,
        default_params={
            "random_state": random_state,
            "verbosity":    0,
            "n_jobs":       -1,
            "tree_method":  _tree_method,
            "device":       _device,
        },
        search_space={
            "n_estimators":      lambda trial: trial.suggest_int("n_estimators", 50, 500),
            "max_depth":         lambda trial: trial.suggest_int("max_depth", 2, 10),
            "learning_rate":     lambda trial: trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample":         lambda trial: trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  lambda trial: trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight":  lambda trial: trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha":         lambda trial: trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        lambda trial: trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        },
        primary_metric="r2",
    )


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

_CLASSIFICATION_FACTORY: dict[str, Callable[[int], ModelCandidate]] = {
    "logistic_regression": _logistic_regression_candidate,
    "random_forest":       _random_forest_classifier_candidate,
    "xgboost":             _xgboost_classifier_candidate,
}

_REGRESSION_FACTORY: dict[str, Callable[[int], ModelCandidate]] = {
    "linear_regression":         _linear_regression_candidate,
    "random_forest_regressor":   _random_forest_regressor_candidate,
    "xgboost_regressor":         _xgboost_regressor_candidate,
}


def get_candidates(
    task_type: TaskType | str,
    settings: Any,           # ExperimentationSettings
) -> list[ModelCandidate]:
    """
    Return the configured list of ModelCandidates for this task type.

    Uses settings.classification_candidates / regression_candidates to
    determine which models to include — fully config-driven.
    """
    random_state = settings.random_state
    task         = str(task_type).lower().replace("tasktype.", "")

    if task == "classification":
        factory    = _CLASSIFICATION_FACTORY
        configured = settings.classification_candidates
    elif task == "regression":
        factory    = _REGRESSION_FACTORY
        configured = settings.regression_candidates
    else:
        raise ValueError(f"Unknown task_type: {task_type!r}")

    candidates = []
    for name in configured:
        if name not in factory:
            log.warning("model_factory.unknown_candidate", name=name)
            continue
        candidate = factory[name](random_state)
        candidates.append(candidate)
        log.info("model_factory.added", model=candidate.display_name, task=task)

    if not candidates:
        raise ValueError(f"No valid model candidates found for task '{task}'")

    return candidates


def get_primary_metric(task_type: str) -> str:
    """Return the default optimisation metric for this task type."""
    return "f1_weighted" if task_type == "classification" else "r2"


def get_all_metrics(task_type: str) -> list[str]:
    """All metrics computed during evaluation for this task type."""
    if task_type == "classification":
        return ["accuracy", "precision_weighted", "recall_weighted",
                "f1_weighted", "roc_auc_ovr"]
    return ["mae", "rmse", "r2", "mape"]
