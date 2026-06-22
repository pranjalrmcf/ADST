"""
src/observability/langsmith_tracer.py
--------------------------------------
LangSmith tracing integration.

Wraps LangChain's LangSmithCallbackHandler.
Enabled/disabled via config.observability.langsmith.enabled.
Falls back gracefully when LANGCHAIN_API_KEY is not set.
"""

from __future__ import annotations

import os
from typing import Any

from src.core.logging import get_logger

log = get_logger("langsmith_tracer")


def get_langsmith_callbacks(settings: Any) -> list:
    """
    Return a list of LangSmith callbacks if enabled + key is present.
    Returns empty list if disabled or key missing — no crash.
    """
    if not settings.observability.langsmith.enabled:
        return []

    api_key = os.environ.get("LANGCHAIN_API_KEY", "")
    if not api_key:
        log.debug("langsmith.no_api_key")
        return []

    try:
        # Set required env vars
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_PROJECT",
                              settings.observability.langsmith.project)

        from langchain_core.tracers import LangChainTracer
        tracer = LangChainTracer(
            project_name=settings.observability.langsmith.project
        )
        log.info("langsmith.enabled",
                 project=settings.observability.langsmith.project)
        return [tracer]
    except Exception as exc:
        log.warning("langsmith.init_failed", error=str(exc)[:120])
        return []


def configure_langsmith(settings: Any) -> None:
    """Set LangSmith environment variables from settings."""
    if not settings.observability.langsmith.enabled:
        return
    api_key = os.environ.get("LANGCHAIN_API_KEY", "")
    if api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = settings.observability.langsmith.project
        log.info("langsmith.configured",
                 project=settings.observability.langsmith.project)
