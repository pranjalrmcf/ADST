"""Shared enumerations used across the entire codebase."""

from enum import Enum


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION     = "regression"
    UNKNOWN        = "unknown"


class WorkflowPhase(str, Enum):
    PLANNING    = "planning"
    EXECUTION   = "execution"
    REFLECTION  = "reflection"
    LEARNING    = "learning"


class AgentStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    SUCCESS   = "success"
    FAILED    = "failed"
    SKIPPED   = "skipped"
    AWAITING  = "awaiting_approval"


class MessageType(str, Enum):
    TASK_ASSIGN   = "task_assign"
    TASK_RESULT   = "task_result"
    TOOL_REQUEST  = "tool_request"
    TOOL_RESPONSE = "tool_response"
    MEMORY_QUERY  = "memory_query"
    MEMORY_RESULT = "memory_result"
    APPROVAL_REQ  = "approval_request"
    APPROVAL_RESP = "approval_response"
    ERROR         = "error"
    SELF_EVAL     = "self_eval"


class LeakageRiskLevel(str, Enum):
    NONE     = "none"
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"


class ApprovalDecision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    MODIFIED = "modified"


class ReportType(str, Enum):
    DATA_QUALITY  = "data_quality"
    EDA           = "eda"
    LEAKAGE       = "leakage"
    MODEL_COMPARE = "model_comparison"
    EVALUATION    = "evaluation"
    EXECUTIVE     = "executive_summary"
    DEPLOYMENT    = "deployment_architecture"
    MONITORING    = "monitoring_plan"
    RCA           = "root_cause_analysis"
    LEARNING      = "learning_report"


class ModelType(str, Enum):
    LOGISTIC_REGRESSION       = "logistic_regression"
    RANDOM_FOREST             = "random_forest"
    XGBOOST                   = "xgboost"
    LINEAR_REGRESSION         = "linear_regression"
    RANDOM_FOREST_REGRESSOR   = "random_forest_regressor"
    XGBOOST_REGRESSOR         = "xgboost_regressor"
