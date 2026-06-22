"""
conftest.py — project-level pytest fixtures and configuration.

Key responsibilities:
  1. Disable OTel before any test runs (prevents "I/O operation on closed
     file" errors from background export threads on pytest teardown).
  2. Set OTEL_EXPORTER=none so setup_otel() short-circuits.
  3. Provide shared async event-loop policy for Windows compatibility.
"""

from __future__ import annotations

import os
import sys
import warnings

# ── 1. Disable OTel console exporters before any import ─────────────────────
os.environ.setdefault("OTEL_EXPORTER", "none")
os.environ.setdefault("OTEL_PYTHON_LOG_LEVEL", "CRITICAL")
os.environ.setdefault("OTEL_TRACES_EXPORTER", "none")
os.environ.setdefault("OTEL_METRICS_EXPORTER", "none")
os.environ.setdefault("OTEL_LOGS_EXPORTER", "none")

# ── 2. Suppress the OTel traceback noise as a pytest warning filter ──────────
#    Even if an OTel background thread fires during teardown, the error is
#    caught in _SafeConsoleSpanExporter.  This filter is a belt-and-suspenders
#    fallback for any other OTel internals.
warnings.filterwarnings("ignore", message=".*I/O operation on closed file.*")
warnings.filterwarnings("ignore", category=DeprecationWarning,
                         module="opentelemetry")
warnings.filterwarnings("ignore", category=UserWarning,
                         module="opentelemetry")

# ── 3. Silence the Background-thread exception print that goes to stderr ─────
_original_excepthook = sys.excepthook

def _quiet_excepthook(exc_type, exc_value, exc_tb):
    if exc_type is ValueError and "I/O operation on closed file" in str(exc_value):
        return   # suppress silently
    _original_excepthook(exc_type, exc_value, exc_tb)

sys.excepthook = _quiet_excepthook

# ── 4. Thread exception handler (Python 3.8+) ────────────────────────────────
def _quiet_thread_excepthook(args):
    if (args.exc_type is ValueError
            and "I/O operation on closed file" in str(args.exc_value)):
        return   # suppress silently
    # Default: print
    import traceback
    traceback.print_exception(args.exc_type, args.exc_value, args.exc_tb)

import threading
threading.excepthook = _quiet_thread_excepthook
