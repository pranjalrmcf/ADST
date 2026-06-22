"""
src/observability/metrics.py
------------------------------
OTel metric instruments for ADST.

All instruments are module-level singletons initialised lazily.
Calls to increment/record are no-ops if OTel is not configured.
"""

from __future__ import annotations

from src.observability.otel_setup import get_meter

_meter = None


def _get_meter():
    global _meter
    if _meter is None:
        _meter = get_meter("adst")
    return _meter


def record_agent_latency(agent_name: str, latency_ms: float) -> None:
    try:
        hist = _get_meter().create_histogram(
            "adst.agent.latency_ms",
            description="Agent execution latency in milliseconds",
            unit="ms",
        )
        hist.record(latency_ms, attributes={"agent.name": agent_name})
    except Exception:
        pass


def increment_agent_runs(agent_name: str, success: bool) -> None:
    try:
        counter = _get_meter().create_counter(
            "adst.agent.runs",
            description="Total agent run count by outcome",
        )
        counter.add(1, attributes={
            "agent.name": agent_name,
            "success": str(success),
        })
    except Exception:
        pass


def record_model_score(model_type: str, task_type: str, score: float) -> None:
    try:
        hist = _get_meter().create_histogram(
            "adst.model.primary_score",
            description="Best model primary metric per run",
        )
        hist.record(score, attributes={
            "model.type": model_type,
            "task.type":  task_type,
        })
    except Exception:
        pass


def increment_leakage_flags(n_flagged: int) -> None:
    try:
        counter = _get_meter().create_counter(
            "adst.leakage.flagged_features",
            description="Total features flagged as leakage across runs",
        )
        counter.add(n_flagged)
    except Exception:
        pass
