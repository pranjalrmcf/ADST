"""
src/ml/task_detector.py
-----------------------
Deterministic task-type detection.

Rules (applied in order, no LLM involved):
  1. Target is object/bool/category           -> classification
  2. Unique value count <= CLASSIFY_THRESHOLD -> classification
  3. Target name matches known patterns       -> classification hint
  4. Otherwise                                -> regression

All thresholds come from config / caller; nothing is hardcoded here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.core.enums import TaskType
from src.core.logging import get_logger

log = get_logger(__name__)

# Column-name patterns that strongly suggest a classification target
_CLASSIFICATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"^(is|has|was|did|will|can|should)_",
        r"_(flag|label|class|category|type|status|default|churn|fraud|spam)$",
        r"^(target|label|class|y|output)$",
        r"(approved|rejected|won|lost|survived|converted)$",
        r"^(gender|sex|race|ethnicity|grade|tier|segment)$",
    ]
]


@dataclass
class TaskDetectionResult:
    task_type:       TaskType
    confidence:      float          # 0.0 – 1.0 (rule certainty, not ML probability)
    reason:          str            # human-readable explanation
    n_unique_target: int
    target_dtype:    str
    class_labels:    list[Any]      # populated for classification, empty for regression


def detect_task_type(
    df: pd.DataFrame,
    target_col: str,
    classify_threshold: int = 20,
) -> TaskDetectionResult:
    """
    Deterministically decide classification vs regression.

    Parameters
    ----------
    df                  Full dataset (used to inspect target column).
    target_col          Name of the target column.
    classify_threshold  Max unique values before a numeric column is treated
                        as regression (default 20).

    Returns
    -------
    TaskDetectionResult with task_type, confidence, and explanation.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset")

    series      = df[target_col].dropna()
    dtype_str   = str(series.dtype)
    n_unique    = int(series.nunique())
    class_labels: list[Any] = []

    # ── Rule 1: non-numeric dtype ──────────────────────────────────────────
    if series.dtype == object or pd.api.types.is_bool_dtype(series) or isinstance(
        series.dtype, pd.CategoricalDtype
    ):
        class_labels = sorted(series.unique().tolist())
        result = TaskDetectionResult(
            task_type=TaskType.CLASSIFICATION,
            confidence=1.0,
            reason=f"Target dtype is '{dtype_str}' (non-numeric) — classification",
            n_unique_target=n_unique,
            target_dtype=dtype_str,
            class_labels=class_labels,
        )
        log.info("task_detector.result", task=result.task_type, reason=result.reason)
        return result

    # ── Rule 2: very low cardinality numeric ──────────────────────────────
    if n_unique <= classify_threshold:
        class_labels = sorted(series.unique().tolist())
        result = TaskDetectionResult(
            task_type=TaskType.CLASSIFICATION,
            confidence=0.95,
            reason=(
                f"Target has only {n_unique} unique values (<= threshold {classify_threshold})"
                " — treating as classification"
            ),
            n_unique_target=n_unique,
            target_dtype=dtype_str,
            class_labels=class_labels,
        )
        log.info("task_detector.result", task=result.task_type, reason=result.reason)
        return result

    # ── Rule 3: column-name pattern hint (soft signal) ────────────────────
    for pat in _CLASSIFICATION_PATTERNS:
        if pat.search(target_col):
            # Only override to classification if values look like integers {0,1,...}
            if set(series.unique()).issubset({0, 1, 0.0, 1.0}):
                class_labels = sorted(series.unique().tolist())
                result = TaskDetectionResult(
                    task_type=TaskType.CLASSIFICATION,
                    confidence=0.90,
                    reason=(
                        f"Column name '{target_col}' matches classification pattern "
                        f"and values are binary — classification"
                    ),
                    n_unique_target=n_unique,
                    target_dtype=dtype_str,
                    class_labels=class_labels,
                )
                log.info("task_detector.result", task=result.task_type, reason=result.reason)
                return result

    # ── Rule 4: continuous numeric -> regression ──────────────────────────
    result = TaskDetectionResult(
        task_type=TaskType.REGRESSION,
        confidence=0.95,
        reason=(
            f"Target is numeric with {n_unique} unique values (> threshold {classify_threshold})"
            " — regression"
        ),
        n_unique_target=n_unique,
        target_dtype=dtype_str,
        class_labels=[],
    )
    log.info("task_detector.result", task=result.task_type, reason=result.reason)
    return result


def compute_class_imbalance(series: pd.Series) -> float:
    """
    Return imbalance ratio for classification targets.
    = max_class_count / total_count  (1.0 = perfectly imbalanced, 1/n_classes = perfect balance)
    Returns 0.0 for regression (continuous targets).
    """
    if series.dtype == object or pd.api.types.is_bool_dtype(series) or series.nunique() <= 20:
        counts = series.value_counts(normalize=True)
        return float(counts.max())
    return 0.0
