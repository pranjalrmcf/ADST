"""Evaluation Report builder."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timezone

def build_evaluation_report(data: dict[str, Any]) -> str:
    summary   = data.get("evaluation_summary", {})
    task_type = data.get("task_type", "classification")
    best      = summary.get("best_model", "?")
    metrics   = summary.get("best_metrics", {})
    underperf = summary.get("underperforming", False)
    primary   = summary.get("primary_metric", "score")

    metric_rows = ""
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and v is not None:
            metric_rows += f"<tr><td>{k}</td><td><strong>{v:.4f}</strong></td></tr>"

    status_color = "#dc3545" if underperf else "#28a745"
    status_text  = "UNDERPERFORMING — RCA triggered" if underperf else "Performance acceptable"

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Evaluation Report</title>
<style>body{{font-family:system-ui;max-width:960px;margin:40px auto;padding:0 20px}}
h1{{color:#2c3e50}}table{{width:100%;border-collapse:collapse;margin:16px 0;max-width:400px}}
th,td{{border:1px solid #dee2e6;padding:8px 12px}}th{{background:#f8f9fa}}
.status{{padding:12px 20px;border-radius:6px;color:#fff;font-weight:700;display:inline-block}}
</style></head><body>
<h1>Model Evaluation Report</h1>
<p style="color:#6c757d">Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp; Task: {task_type}</p>
<p>Best model: <strong>{best}</strong> &nbsp;|&nbsp; Primary metric: <strong>{primary}</strong></p>
<div class="status" style="background:{status_color}">{status_text}</div>
<h2>Best Model Metrics</h2>
<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{metric_rows or '<tr><td colspan=2>No metrics</td></tr>'}</tbody></table>
</body></html>"""
