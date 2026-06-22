"""Unit tests: config loading."""

import pytest
from src.core.config import Settings, get_settings


def test_settings_defaults():
    s = Settings()
    assert s.models.manager_agent == "qwen3:14b"
    assert s.models.leakage_agent == "deepseek-r1:14b"
    assert s.models.reviewer_agent == "deepseek-r1:14b"
    assert s.workflow.determinism_first is True
    assert len(s.workflow.phases) == 4


def test_settings_model_names_no_hardcoding():
    s = Settings()
    # Verify all agent model keys are present
    agent_keys = [
        "manager_agent", "profiling_agent", "eda_agent",
        "feature_agent", "leakage_agent", "experimentation_agent",
        "evaluation_agent", "reviewer_agent", "architect_agent",
        "memory_agent", "learning_agent", "self_eval_agent", "rca_agent",
    ]
    for key in agent_keys:
        assert hasattr(s.models, key), f"Missing model config key: {key}"
