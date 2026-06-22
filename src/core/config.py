"""
Settings loader.  Reads config.yaml + environment variables.
Single source of truth for all runtime configuration.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class OllamaSettings(BaseModel):
    base_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3:latest"
    request_timeout: int = 120


class ModelSettings(BaseModel):
    # Field names must match agent.name + "_agent" (base.py uses getattr with this pattern)
    manager_agent:             str = "qwen3:14b"
    data_validation_agent:     str = "qwen3:8b"
    dataset_profiling_agent:   str = "qwen3:8b"
    eda_agent:                 str = "qwen3:8b"
    feature_engineering_agent: str = "qwen3:8b"
    leakage_detection_agent:   str = "deepseek-r1:14b"
    experimentation_agent:     str = "qwen3:14b"
    evaluation_agent:          str = "qwen3:8b"
    reviewer_agent:            str = "deepseek-r1:14b"
    architect_agent:           str = "qwen3:14b"
    memory_agent:              str = "qwen3:8b"
    learning_agent:            str = "qwen3:8b"
    self_evaluation_agent:     str = "qwen3:8b"
    rca_agent:                 str = "qwen3:8b"
    # Legacy aliases (kept for backward compat with old config.yaml keys)
    profiling_agent:           str = "qwen3:8b"
    feature_agent:             str = "qwen3:8b"
    self_eval_agent:           str = "qwen3:8b"
    leakage_agent:             str = "deepseek-r1:14b"


class PathSettings(BaseModel):
    data_dir:           str = "data"
    artifacts_dir:      str = "artifacts"
    plots_dir:          str = "artifacts/plots"
    reports_dir:        str = "artifacts/reports"
    models_dir:         str = "artifacts/models"
    preprocessing_dir:  str = "artifacts/preprocessing"
    templates_dir:      str = "artifacts/templates"
    db_path:            str = "artifacts/adst.db"
    chroma_dir:         str = "artifacts/chroma"
    mlflow_uri:         str = "artifacts/mlflow"


class ApprovalGateSettings(BaseModel):
    post_leakage:    bool = True
    post_evaluation: bool = True
    post_review:     bool = True


class WorkflowSettings(BaseModel):
    phases:               list[str] = ["planning", "execution", "reflection", "learning"]
    human_approval_mode:  bool = False
    approval_gates:       list[str] = ["post_leakage", "post_evaluation", "post_review"]
    determinism_first:    bool = True


class LeakageRuleSettings(BaseModel):
    enabled:                     bool = True
    id_pattern_cols:             list[str] = ["id", "_id", "index", "key", "uuid", "guid"]
    datetime_pattern_cols:       list[str] = ["date", "time", "timestamp", "_at", "_dt"]
    target_correlation_threshold: float = 0.95
    near_zero_variance_threshold: float = 0.01


class LeakageStatSettings(BaseModel):
    enabled:                         bool = True
    mutual_info_threshold:           float = 0.85
    permutation_importance_threshold: float = 0.90
    auc_threshold:                   float = 0.98


class LeakageLLMSettings(BaseModel):
    enabled:        bool = True
    only_on_flagged: bool = True


class LeakageSettings(BaseModel):
    rule_based:    LeakageRuleSettings   = LeakageRuleSettings()
    statistical:   LeakageStatSettings   = LeakageStatSettings()
    llm_reasoning: LeakageLLMSettings    = LeakageLLMSettings()


class ExperimentationSettings(BaseModel):
    cv_folds:               int = 5
    test_size:              float = 0.2
    random_state:           int = 42
    n_trials:               int = 20
    early_stopping_rounds:  int = 50
    classification_candidates: list[str] = [
        "logistic_regression", "random_forest", "xgboost"
    ]
    regression_candidates: list[str] = [
        "linear_regression", "random_forest_regressor", "xgboost_regressor"
    ]


class MemorySettings(BaseModel):
    episodic_collection:   str   = "adst_episodes"
    semantic_collection:   str   = "adst_knowledge"
    top_k_retrieval:       int   = 5
    fingerprint_weight:    float = 0.6
    min_experience_score:  float = 0.3


class ExperienceScoringWeights(BaseModel):
    task_completion:   float = 0.25
    best_model_metric: float = 0.30
    leakage_clean:     float = 0.20
    reviewer_accept:   float = 0.15
    latency_penalty:   float = -0.10


class EvaluationThresholds(BaseModel):
    classification_f1: float = 0.55
    regression_r2:     float = 0.40


class EvaluationSettings(BaseModel):
    underperformance_threshold: EvaluationThresholds = EvaluationThresholds()
    rca_enabled:                bool = True


class LangSmithSettings(BaseModel):
    enabled: bool = True
    project: str = "adst"


class OTelSettings(BaseModel):
    enabled:       bool = True
    exporter:      str = "console"
    otlp_endpoint: str = "http://localhost:4317"
    service_name:  str = "adst"


class ObservabilitySettings(BaseModel):
    langsmith:       LangSmithSettings = LangSmithSettings()
    opentelemetry:   OTelSettings      = OTelSettings()


class LoggingSettings(BaseModel):
    level:  str = "INFO"
    format: str = "json"


class Settings(BaseModel):
    ollama:           OllamaSettings         = OllamaSettings()
    models:           ModelSettings           = ModelSettings()
    paths:            PathSettings            = PathSettings()
    workflow:         WorkflowSettings        = WorkflowSettings()
    leakage:          LeakageSettings         = LeakageSettings()
    experimentation:  ExperimentationSettings = ExperimentationSettings()
    memory:           MemorySettings          = MemorySettings()
    experience_scoring: ExperienceScoringWeights = ExperienceScoringWeights()
    evaluation:       EvaluationSettings      = EvaluationSettings()
    observability:    ObservabilitySettings   = ObservabilitySettings()
    logging:          LoggingSettings         = LoggingSettings()


@lru_cache(maxsize=1)
def get_settings(config_path: str = "config.yaml") -> Settings:
    """Load and cache settings from YAML file."""
    raw: dict[str, Any] = {}
    path = Path(config_path)
    if path.exists():
        with path.open() as f:
            raw = yaml.safe_load(f) or {}
    return Settings(**raw)
