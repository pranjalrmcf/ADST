"""
src/observability/otel_setup.py
---------------------------------
OpenTelemetry SDK initialisation.

Configures traces + metrics export.
Exporter: "console" (default) | "otlp" (requires running collector)
           | "none" (no export — used in tests and CI).

Falls back gracefully if OTLP endpoint is unavailable.

Notes on console exporter in tests
-----------------------------------
The ConsoleSpanExporter / ConsoleMetricExporter write to sys.stdout.
In pytest, stdout is replaced by a capture proxy that is closed after the
test session ends.  Background OTel export threads can then fire and produce:
  ValueError: I/O operation on closed file.

To avoid this set OTEL_EXPORTER=none (or otel.exporter: none in config.yaml)
when running tests.  The conftest.py does this automatically.
"""

from __future__ import annotations

import io
import os
import sys
from typing import Any

from src.core.logging import get_logger

log = get_logger("otel_setup")

_tracer_provider = None
_meter_provider  = None


def setup_otel(settings: Any) -> None:
    """Initialise OpenTelemetry SDK.  Call once at application startup."""
    global _tracer_provider, _meter_provider

    if not settings.observability.opentelemetry.enabled:
        log.debug("otel.disabled")
        return

    cfg = settings.observability.opentelemetry

    # Auto-disable in test/CI environments
    effective_exporter = cfg.exporter
    if _is_test_env():
        effective_exporter = "none"
        log.debug("otel.test_env_detected_using_none_exporter")

    if effective_exporter == "none":
        log.debug("otel.exporter_none_skipping_setup")
        return

    try:
        from opentelemetry import trace, metrics
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import (
            BatchSpanProcessor,
            ConsoleSpanExporter,
        )
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import (
            ConsoleMetricExporter,
            PeriodicExportingMetricReader,
        )
        from opentelemetry.sdk.resources import Resource

        resource = Resource.create({
            "service.name":    cfg.service_name,
            "service.version": "0.1.0",
        })

        # ── Tracer Provider ────────────────────────────────────────────────────
        if effective_exporter == "otlp":
            try:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                    OTLPSpanExporter,
                )
                span_exporter = OTLPSpanExporter(endpoint=cfg.otlp_endpoint)
            except Exception:
                span_exporter = _SafeConsoleSpanExporter()
        else:
            span_exporter = _SafeConsoleSpanExporter()

        tp = TracerProvider(resource=resource)
        tp.add_span_processor(BatchSpanProcessor(span_exporter))
        trace.set_tracer_provider(tp)
        _tracer_provider = tp

        # ── Meter Provider ─────────────────────────────────────────────────────
        if effective_exporter == "otlp":
            try:
                from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
                    OTLPMetricExporter,
                )
                metric_reader = PeriodicExportingMetricReader(
                    OTLPMetricExporter(endpoint=cfg.otlp_endpoint),
                    export_interval_millis=30_000,
                )
            except Exception:
                metric_reader = PeriodicExportingMetricReader(
                    _SafeConsoleMetricExporter(), export_interval_millis=60_000
                )
        else:
            metric_reader = PeriodicExportingMetricReader(
                _SafeConsoleMetricExporter(), export_interval_millis=60_000
            )

        mp = MeterProvider(resource=resource, metric_readers=[metric_reader])
        metrics.set_meter_provider(mp)
        _meter_provider = mp

        log.info("otel.initialised",
                 exporter=effective_exporter,
                 service=cfg.service_name)

    except Exception as exc:
        log.warning("otel.init_failed", error=str(exc)[:120])


def get_tracer(name: str = "adst"):
    """Return an OTel tracer. Returns a no-op tracer if OTel not initialised."""
    try:
        from opentelemetry import trace
        return trace.get_tracer(name)
    except Exception:
        return _NoOpTracer()


def get_meter(name: str = "adst"):
    """Return an OTel meter. Returns a no-op meter if OTel not initialised."""
    try:
        from opentelemetry import metrics
        return metrics.get_meter(name)
    except Exception:
        return _NoOpMeter()


def _is_test_env() -> bool:
    """Detect pytest / CI environment."""
    return (
        "pytest" in sys.modules
        or os.environ.get("PYTEST_CURRENT_TEST") is not None
        or os.environ.get("CI") is not None
        or os.environ.get("GITHUB_ACTIONS") is not None
    )


# ---------------------------------------------------------------------------
# Safe exporters — write to sys.__stdout__ (real stdout, not pytest's proxy)
# and swallow ValueError on closed file gracefully
# ---------------------------------------------------------------------------

class _SafeConsoleSpanExporter:
    """ConsoleSpanExporter that writes to the real stdout and never crashes."""

    def export(self, spans):
        try:
            out = sys.__stdout__
            if out is None or out.closed:
                return 0   # SUCCESS
            for span in spans:
                out.write(str(span) + "\n")
            out.flush()
        except Exception:
            pass
        return 0   # SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


class _SafeConsoleMetricExporter:
    """ConsoleMetricExporter that writes to real stdout and never crashes."""

    def export(self, metrics_data, **kwargs):
        try:
            out = sys.__stdout__
            if out is None or out.closed:
                return 0
            out.write(str(metrics_data) + "\n")
            out.flush()
        except Exception:
            pass
        return 0   # MetricExportResult.SUCCESS

    def shutdown(self, timeout_millis: int = 30_000, **kwargs):
        pass

    def force_flush(self, timeout_millis: int = 10_000) -> bool:
        return True


# ---------------------------------------------------------------------------
# No-op fallbacks
# ---------------------------------------------------------------------------

class _NoOpTracer:
    def start_as_current_span(self, name, **kw):
        from contextlib import nullcontext
        return nullcontext()


class _NoOpMeter:
    def create_counter(self, *a, **kw):
        return _NoOpCounter()

    def create_histogram(self, *a, **kw):
        return _NoOpCounter()


class _NoOpCounter:
    def add(self, *a, **kw):    pass
    def record(self, *a, **kw): pass
