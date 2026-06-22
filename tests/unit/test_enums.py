"""Unit tests: enumerations."""

from src.core.enums import TaskType, WorkflowPhase, LeakageRiskLevel


def test_task_type_values():
    assert TaskType.CLASSIFICATION == "classification"
    assert TaskType.REGRESSION == "regression"


def test_workflow_phases_ordered():
    phases = [p.value for p in WorkflowPhase]
    assert phases == ["planning", "execution", "reflection", "learning"]


def test_leakage_levels():
    levels = [l.value for l in LeakageRiskLevel]
    assert "critical" in levels
    assert "none" in levels
