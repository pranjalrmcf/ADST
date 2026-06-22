"""Deployment Architecture Report builder."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timezone

_FALLBACK_DEPLOY  = "flowchart TD\n    A[No diagram] --> B[Run full pipeline]"
_FALLBACK_SERVING = "flowchart LR\n    A[No diagram] --> B[Run full pipeline]"

def build_deployment_arch_report(data: dict[str, Any]) -> str:
    deploy_d  = data.get("deployment_diagram", "") or _FALLBACK_DEPLOY
    serving_d = data.get("serving_diagram", "")    or _FALLBACK_SERVING
    best      = data.get("best_model", "unknown")
    notes     = data.get("serving_notes", "")
    n_feat    = data.get("n_features", "?")
    risks     = data.get("risks", [])
    risk_html = "".join(f"<li>{r}</li>" for r in risks) or "<li>No risks identified.</li>"
    ts        = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    best_disp = best.replace("_", " ").title()

    return (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"UTF-8\">"
        "<title>Deployment Architecture</title>"
        "<script src=\"https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js\"></script>"
        "<style>body{font-family:system-ui;max-width:960px;margin:40px auto;padding:0 20px}"
        "h1{color:#2c3e50}.mermaid{background:#f8f9fa;padding:20px;border-radius:8px;margin:16px 0}"
        "</style></head><body>"
        "<h1>Deployment Architecture Report</h1>"
        f"<p style=\"color:#6c757d\">Generated: {ts}</p>"
        f"<p><strong>Best model:</strong> {best_disp} &nbsp;|&nbsp; "
        f"<strong>Features in production:</strong> {n_feat}</p>"
        f"<p>{notes}</p>"
        "<h2>Deployment Pipeline</h2>"
        f"<div class=\"mermaid\">{deploy_d}</div>"
        "<h2>Serving Architecture</h2>"
        f"<div class=\"mermaid\">{serving_d}</div>"
        "<h2>Production Risks</h2>"
        f"<ul>{risk_html}</ul>"
        "<script>mermaid.initialize({startOnLoad:true,theme:'default'});</script>"
        "</body></html>"
    )
