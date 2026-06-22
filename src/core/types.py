"""
Shared TypedDicts and dataclasses used across agents, graph state, and MCP.
Keep this file import-free from other src/ modules to avoid circular imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID


@dataclass
class DatasetFingerprint:
    """
    Deterministic fingerprint for memory retrieval.
    Computed from schema + shape + target distribution -- no randomness.
    """
    sha256:           str            # hex digest of (sorted_cols + dtypes + shape + target_hist)
    n_rows:           int
    n_cols:           int
    task_type:        str
    target_dtype:     str
    class_imbalance:  float          # max_class_freq / total for classification, 0.0 for regression
    numeric_ratio:    float          # fraction of numeric columns
    categorical_ratio: float
    missing_ratio:    float          # fraction of cells that are NaN
    feature_summary:  str            # short deterministic description for embedding


@dataclass
class DatasetProfile:
    """
    Produced by DatasetProfilingAgent.  Consumed by every downstream agent.
    Avoids recomputing basics multiple times.
    """
    fingerprint:       DatasetFingerprint
    column_dtypes:     dict[str, str]
    numeric_cols:      list[str]
    categorical_cols:  list[str]
    datetime_cols:     list[str]
    high_cardinality:  list[str]        # categoricals with > threshold unique values
    constant_cols:     list[str]        # zero-variance columns
    duplicate_rows:    int
    missing_by_col:    dict[str, float] # col -> missing fraction
    summary_stats:     dict[str, Any]   # pandas describe() as dict
    target_stats:      dict[str, Any]   # value counts / describe for target


@dataclass
class LeakageReport:
    risk_score:         float            # 0.0 - 1.0
    risk_level:         str
    rule_flagged:       list[str]        # column names
    stat_flagged:       list[str]
    llm_flagged:        list[str]
    combined_flagged:   list[str]        # union, deduplicated
    explanations:       dict[str, str]   # col -> explanation
    recommendation:     str              # "drop X, Y before training"


@dataclass
class ExperimentResult:
    model_type:         str
    mlflow_run_id:      str
    hyperparameters:    dict[str, Any]
    cv_scores:          list[float]
    cv_mean:            float
    cv_std:             float
    test_metrics:       dict[str, float]
    feature_importance: dict[str, float]
    artifact_path:      str
    training_time_s:    float


@dataclass
class EvaluationSummary:
    ranked_models:      list[dict[str, Any]]   # sorted by primary metric
    best_model:         str
    best_metrics:       dict[str, float]
    comparison_table:   list[dict[str, Any]]
    underperforming:    bool
    primary_metric:     str


@dataclass
class AgentScorecard:
    agent_name:          str
    analysis_id:         str
    task_success:        bool
    output_quality:      float
    tool_usage_accuracy: float
    retrieval_quality:   float
    reasoning_depth:     float
    latency_ms:          float
    failure_modes:       list[str] = field(default_factory=list)


@dataclass
class PreprocessingArtifact:
    """Persisted sklearn pipeline + metadata."""
    analysis_id:    str
    pipeline_path:  str          # joblib file path
    feature_names:  list[str]    # post-transform feature names
    target_encoder: str | None   # path to label encoder if classification
    created_at:     str
