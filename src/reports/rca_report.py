"""RCA Report builder."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timezone

_SEV_COLOR = {"high":"#dc3545","medium":"#fd7e14","low":"#ffc107"}

def build_rca_report(data: dict[str, Any]) -> str:
    if not data:
        return "<html><body><h1>RCA Report</h1><p>RCA was not triggered (model performance acceptable).</p></body></html>"

    causes    = data.get("root_causes", [])
    severity  = data.get("severity", "low")
    plan      = data.get("action_plan", [])
    estimate  = data.get("estimated_improvement", "?")
    narrative = data.get("rca_narrative", "")

    cause_rows = ""
    for c in causes:
        col = _SEV_COLOR.get(c.get("severity","low"),"#6c757d")
        cause_rows += f"<tr><td style='color:{col};font-weight:600'>{c.get('severity','').upper()}</td><td><strong>{c.get('cause','')}</strong></td><td>{c.get('evidence','')}</td></tr>"

    plan_html = "".join(f"<li>{p}</li>" for p in plan)
    sev_color = _SEV_COLOR.get(severity,"#6c757d")

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Root Cause Analysis</title>
<style>body{{font-family:system-ui;max-width:960px;margin:40px auto;padding:0 20px}}
h1{{color:#2c3e50}}table{{width:100%;border-collapse:collapse;margin:16px 0}}
th,td{{border:1px solid #dee2e6;padding:8px 12px}}th{{background:#f8f9fa}}
.badge{{display:inline-block;padding:6px 18px;border-radius:20px;color:#fff;font-weight:700}}
.narrative{{background:#fff3cd;border-left:4px solid #ffc107;padding:16px;margin:16px 0}}
</style></head><body>
<h1>Root Cause Analysis Report</h1>
<p style="color:#6c757d">Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</p>
<p><span class="badge" style="background:{sev_color}">Severity: {severity.upper()}</span> &nbsp; Estimated improvement: <strong>{estimate}</strong></p>
<h2>Root Causes ({len(causes)})</h2>
<table><thead><tr><th>Severity</th><th>Cause</th><th>Evidence</th></tr></thead><tbody>{cause_rows or '<tr><td colspan=3>No root causes identified</td></tr>'}</tbody></table>
<h2>Action Plan</h2>
<ol>{plan_html or '<li>No specific actions identified</li>'}</ol>
<h2>Analysis Narrative</h2>
<div class="narrative">{narrative or 'No narrative generated.'}</div>
</body></html>"""
