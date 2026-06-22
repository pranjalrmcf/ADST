"""Monitoring Plan Report builder."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timezone

def build_monitoring_plan_report(data: dict[str, Any]) -> str:
    mon  = data.get("monitoring_strategy", {})
    drift = data.get("drift_detection", {})
    retrain = data.get("retraining_strategy", {})

    metric_html = "".join(f"<li>{m}</li>" for m in mon.get("key_metrics", []))
    panel_html  = "".join(f"<li>{p}</li>" for p in mon.get("dashboard_panels", []))

    alert_rows = ""
    for metric, threshold in mon.get("alerting_thresholds", {}).items():
        alert_rows += f"<tr><td>{metric}</td><td>{threshold}</td></tr>"

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Monitoring Plan</title>
<style>body{{font-family:system-ui;max-width:960px;margin:40px auto;padding:0 20px}}
h1{{color:#2c3e50}}table{{width:100%;border-collapse:collapse;margin:16px 0;max-width:500px}}
th,td{{border:1px solid #dee2e6;padding:8px 12px}}th{{background:#f8f9fa}}
.section{{background:#f8f9fa;border-radius:8px;padding:20px;margin:16px 0}}
</style></head><body>
<h1>Monitoring &amp; Retraining Plan</h1>
<p style="color:#6c757d">Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</p>
<div class="section">
<h2>Monitoring Strategy</h2>
<p><strong>Latency budget:</strong> {mon.get('latency_budget_ms','?')} ms</p>
<h3>Key Metrics</h3><ul>{metric_html or '<li>TBD</li>'}</ul>
<h3>Dashboard Panels</h3><ul>{panel_html or '<li>TBD</li>'}</ul>
<h3>Alerting Thresholds</h3>
<table><thead><tr><th>Metric</th><th>Threshold</th></tr></thead><tbody>{alert_rows or '<tr><td colspan=2>TBD</td></tr>'}</tbody></table>
</div>
<div class="section">
<h2>Drift Detection</h2>
<p><strong>Method:</strong> {drift.get('method','PSI')}</p>
<p><strong>Check frequency:</strong> {drift.get('check_frequency','daily')}</p>
<p><strong>Drift threshold:</strong> {drift.get('drift_threshold',0.2)}</p>
<p><strong>Action on drift:</strong> {drift.get('action_on_drift','Alert and retrain')}</p>
<p><strong>Features monitored:</strong> {', '.join(drift.get('features_to_monitor',[])[:10]) or 'All features'}</p>
</div>
<div class="section">
<h2>Retraining Strategy</h2>
<p><strong>Trigger:</strong> {retrain.get('trigger','drift')}</p>
<p><strong>Frequency:</strong> {retrain.get('frequency','Monthly')}</p>
<p><strong>Min new samples:</strong> {retrain.get('min_new_samples',500)}</p>
<p><strong>Validation approach:</strong> {retrain.get('validation_approach','champion-challenger')}</p>
</div>
</body></html>"""
