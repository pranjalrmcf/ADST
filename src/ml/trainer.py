"""
src/ml/trainer.py
-----------------
Pure ML training engine — Optuna HPO + cross-validation.

No agents, no MCP, no LLM. This module is the deterministic core
that ExperimentationAgent calls. Fully testable in isolation.

Public API
----------
  train_with_hpo(candidate, X, y, settings, task_type, run_id_prefix)
      -> TrainingResult

  cross_validate_model(model, X, y, settings, task_type)
      -> CVResult
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import optuna
import joblib
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from src.core.logging import get_logger
from src.ml.model_factory import ModelCandidate
from src.ml.evaluator import (
    compute_classification_metrics,
    compute_regression_metrics,
    primary_metric_name,
)

log = get_logger("trainer")

# Suppress Optuna and sklearn convergence noise
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class CVResult:
    scores:   list[float]
    mean:     float
    std:      float
    metric:   str


@dataclass
class TrainingResult:
    """Output of a single model's HPO + training run."""
    model_type:          str
    best_params:         dict[str, Any]
    best_cv_score:       float
    cv_result:           CVResult
    test_metrics:        dict[str, float]
    feature_importance:  dict[str, float]
    fitted_model:        BaseEstimator
    training_time_s:     float
    n_trials_run:        int
    optuna_best_value:   float


def cross_validate_model(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    task_type: str,
    n_splits: int,
    random_state: int,
) -> CVResult:
    """
    Run stratified (classification) or standard (regression) k-fold CV.
    Returns CVResult with scores list, mean, std.
    """
    metric = primary_metric_name(task_type)

    if task_type == "classification":
        cv = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        scoring = "f1_weighted"
    else:
        cv      = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = "r2"

    scores = cross_val_score(
        model, X, y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        error_score=0.0,
    )

    return CVResult(
        scores=scores.tolist(),
        mean=float(scores.mean()),
        std=float(scores.std()),
        metric=metric,
    )


def train_with_hpo(
    candidate:    ModelCandidate,
    X_train:      np.ndarray,
    y_train:      np.ndarray,
    X_test:       np.ndarray,
    y_test:       np.ndarray,
    task_type:    str,
    n_trials:     int,
    n_splits:     int,
    random_state: int,
) -> TrainingResult:
    """
    Run Optuna HPO to find best hyperparameters for a single ModelCandidate,
    then fit on full training set and evaluate on held-out test set.

    All randomness is seeded from random_state — deterministic given same seed.
    """
    t0     = time.perf_counter()
    metric = primary_metric_name(task_type)

    if task_type == "classification":
        cv      = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = "f1_weighted"
    else:
        cv      = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = "r2"

    # ── Optuna objective ──────────────────────────────────────────────────────
    def objective(trial: optuna.Trial) -> float:
        # Sample hyperparameters from search space
        params = {
            name: sampler(trial)
            for name, sampler in candidate.search_space.items()
        }
        model  = candidate.build(params)
        scores = cross_val_score(
            model, X_train, y_train,
            cv=cv, scoring=scoring, n_jobs=1,
            error_score=0.0,
        )
        return float(scores.mean())

    # ── Run HPO ───────────────────────────────────────────────────────────────
    sampler = optuna.samplers.TPESampler(seed=random_state)
    study   = optuna.create_study(
        direction="maximize",
        sampler=sampler,
    )

    # Warm-start: always evaluate defaults first
    default_trial_params = {
        name: sampler_fn(
            # Create a fixed-param trial by temporarily overriding suggest_*
            _FixedTrial({})
        )
        for name, sampler_fn in candidate.search_space.items()
    }

    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=False,
        gc_after_trial=True,
    )

    best_params     = study.best_params
    best_cv_score   = study.best_value
    n_trials_run    = len(study.trials)

    # ── Full CV with best params for reporting ────────────────────────────────
    best_model = candidate.build(best_params)
    cv_result  = cross_validate_model(
        best_model, X_train, y_train, task_type, n_splits, random_state
    )

    # ── Final fit on full training set ────────────────────────────────────────
    final_model = candidate.build(best_params)
    final_model.fit(X_train, y_train)

    # ── Test set evaluation ───────────────────────────────────────────────────
    y_pred = final_model.predict(X_test)
    y_prob = None
    if task_type == "classification" and hasattr(final_model, "predict_proba"):
        try:
            y_prob = final_model.predict_proba(X_test)
        except Exception:
            pass

    if task_type == "classification":
        test_metrics = compute_classification_metrics(y_test, y_pred, y_prob)
    else:
        test_metrics = compute_regression_metrics(y_test, y_pred)

    # ── Feature importance ────────────────────────────────────────────────────
    feature_importance = _extract_feature_importance(final_model)

    training_time_s = time.perf_counter() - t0

    log.info(
        "trainer.done",
        model=candidate.display_name,
        best_cv=round(best_cv_score, 4),
        test_metric=round(test_metrics.get("f1_weighted", test_metrics.get("r2", 0)), 4),
        n_trials=n_trials_run,
        time_s=round(training_time_s, 1),
    )

    return TrainingResult(
        model_type=candidate.model_type.value,
        best_params=best_params,
        best_cv_score=best_cv_score,
        cv_result=cv_result,
        test_metrics=test_metrics,
        feature_importance=feature_importance,
        fitted_model=final_model,
        training_time_s=training_time_s,
        n_trials_run=n_trials_run,
        optuna_best_value=best_cv_score,
    )


def _extract_feature_importance(model: BaseEstimator) -> dict[str, float]:
    """
    Extract feature importance from tree models; empty dict for linear models.
    Returns top-50 features sorted by importance descending.
    """
    try:
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
            n   = len(imp)
            names = [f"feature_{i}" for i in range(n)]
            pairs = sorted(zip(names, imp.tolist()), key=lambda x: x[1], reverse=True)
            return {k: round(float(v), 6) for k, v in pairs[:50]}
        elif hasattr(model, "coef_"):
            coef = model.coef_
            if coef.ndim > 1:
                coef = np.abs(coef).mean(axis=0)
            n     = len(coef)
            names = [f"feature_{i}" for i in range(n)]
            pairs = sorted(zip(names, coef.tolist()), key=lambda x: abs(x[1]), reverse=True)
            return {k: round(float(abs(v)), 6) for k, v in pairs[:50]}
    except Exception:
        pass
    return {}


class _FixedTrial:
    """Minimal trial-like object that returns empty dict for default sampling."""
    def __init__(self, params: dict) -> None:
        self._params = params

    def suggest_float(self, name, *a, **kw):
        return self._params.get(name, 0.1)

    def suggest_int(self, name, low, *a, **kw):
        return self._params.get(name, low)

    def suggest_categorical(self, name, choices, **kw):
        return self._params.get(name, choices[0])
