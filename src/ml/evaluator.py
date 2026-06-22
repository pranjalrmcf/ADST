"""
src/ml/evaluator.py
-------------------
Shared metric computation for classification and regression.
Used by FeatureEngineeringAgent (baseline) and EvaluationAgent (full).

All functions are pure (no side effects), deterministic, and fast.
No LLM involvement.

Public API:
  compute_classification_metrics(y_true, y_pred, y_prob?) -> dict
  compute_regression_metrics(y_true, y_pred)              -> dict
  rank_models(results, task_type)                         -> list[dict] sorted
  primary_metric_name(task_type)                          -> str
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    average: str = "weighted",
) -> dict[str, Any]:
    """
    Compute standard classification metrics.

    Parameters
    ----------
    y_true   True labels (integer encoded).
    y_pred   Predicted labels.
    y_prob   Predicted probabilities (n_samples x n_classes).
             Required for ROC AUC.
    average  Averaging strategy for multi-class: 'weighted' | 'macro'.
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
        classification_report,
    )

    metrics: dict[str, Any] = {}

    metrics["accuracy"]  = round(float(accuracy_score(y_true, y_pred)), 4)
    metrics["precision"] = round(float(
        precision_score(y_true, y_pred, average=average, zero_division=0)
    ), 4)
    metrics["recall"]    = round(float(
        recall_score(y_true, y_pred, average=average, zero_division=0)
    ), 4)
    metrics["f1"]        = round(float(
        f1_score(y_true, y_pred, average=average, zero_division=0)
    ), 4)
    metrics["f1_weighted"] = round(float(
        f1_score(y_true, y_pred, average="weighted", zero_division=0)
    ), 4)

    # ROC AUC (requires probability scores)
    n_classes = len(np.unique(y_true))
    if y_prob is not None:
        try:
            if n_classes == 2:
                # Binary: use probability of positive class
                prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                metrics["roc_auc"] = round(float(roc_auc_score(y_true, prob_pos)), 4)
            else:
                metrics["roc_auc"] = round(float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average=average)
                ), 4)
        except Exception:
            metrics["roc_auc"] = None
    else:
        metrics["roc_auc"] = None

    # Confusion matrix (as nested list for JSON serialisation)
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    metrics["n_classes"] = n_classes
    metrics["n_samples"] = int(len(y_true))

    return metrics


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute standard regression metrics."""
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score,
        mean_absolute_percentage_error,
    )

    metrics: dict[str, Any] = {}

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    metrics["mae"]  = round(float(mean_absolute_error(y_true, y_pred)), 4)
    metrics["rmse"] = round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4)
    metrics["r2"]   = round(float(r2_score(y_true, y_pred)), 4)

    # MAPE — guard against zero targets
    try:
        nonzero = y_true != 0
        if nonzero.sum() > 0:
            metrics["mape"] = round(float(
                mean_absolute_percentage_error(y_true[nonzero], y_pred[nonzero])
            ), 4)
        else:
            metrics["mape"] = None
    except Exception:
        metrics["mape"] = None

    metrics["n_samples"]    = int(len(y_true))
    metrics["y_true_mean"]  = round(float(y_true.mean()), 4)
    metrics["y_pred_mean"]  = round(float(y_pred.mean()), 4)
    metrics["residual_std"] = round(float((y_true - y_pred).std()), 4)

    return metrics


def primary_metric_name(task_type: str) -> str:
    """Return the primary optimisation metric for a given task type."""
    return "f1_weighted" if task_type == "classification" else "r2"


def rank_models(
    results: list[dict[str, Any]],
    task_type: str,
) -> list[dict[str, Any]]:
    """
    Sort model results by primary metric descending.
    Adds 'rank' key (1-indexed) to each result.
    Returns new sorted list — does not mutate input.
    """
    metric = primary_metric_name(task_type)

    def _get_score(r: dict) -> float:
        metrics = r.get("test_metrics", {})
        return float(metrics.get(metric, 0.0) or 0.0)

    ranked = sorted(results, key=_get_score, reverse=True)
    for i, r in enumerate(ranked):
        r = dict(r)   # don't mutate
        r["rank"] = i + 1
        ranked[i] = r

    return ranked


def is_underperforming(
    metrics: dict[str, Any],
    task_type: str,
    f1_threshold: float = 0.55,
    r2_threshold: float = 0.40,
) -> bool:
    """
    Return True if the best model's primary metric is below the threshold.
    Triggers RCA in the workflow.
    """
    if task_type == "classification":
        f1 = float(metrics.get("f1_weighted", metrics.get("f1", 0.0)) or 0.0)
        return f1 < f1_threshold
    else:
        r2 = float(metrics.get("r2", 0.0) or 0.0)
        return r2 < r2_threshold
