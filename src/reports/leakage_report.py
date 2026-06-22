"""Leakage Report builder."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timezone

_LEVEL_COLOR = {"none":"#28a745","low":"#17a2b8","medium":"#ffc107","high":"#fd7e14","critical":"#dc3545"}

def build_leakage_report(data: dict[str, Any]) -> str:
    score     = data.get("risk_score", 0.0)
    level     = data.get("risk_level", "unknown")
    rule_fl   = data.get("rule_flagged", [])
    stat_fl   = data.get("stat_flagged", [])
    llm_fl    = data.get("llm_flagged", [])
    combined  = data.get("combined_flagged", [])
    explanations = data.get("explanations", {})
    rec       = data.get("recommendation", "")
    color     = _LEVEL_COLOR.get(level, "#6c757d")

    exp_rows = ""
    for col in combined:
        exp = explanations.get(col, "No explanation available.")
        exp_rows += f"<tr><td><strong>{col}</strong></td><td>{exp}</td></tr>"

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Leakage Report</title>
<style>body{{font-family:system-ui;max-width:960px;margin:40px auto;padding:0 20px}}
h1{{color:#2c3e50}}table{{width:100%;border-collapse:collapse;margin:16px 0}}
th,td{{border:1px solid #dee2e6;padding:8px 12px}}th{{background:#f8f9fa}}
.badge{{display:inline-block;padding:6px 18px;border-radius:20px;color:#fff;font-weight:700}}
.rec-box{{background:#f8f9fa;border-left:4px solid {color};padding:16px;white-space:pre-wrap}}
</style></head><body>
<h1>Data Leakage Detection Report</h1>
<p style="color:#6c757d">Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</p>
<p><span class="badge" style="background:{color}">{level.upper()}</span> &nbsp; Risk Score: <strong>{score:.3f}</strong></p>
<h2>Detection Summary</h2>
<table><tbody>
<tr><th>Layer</th><th>Flagged Features</th></tr>
<tr><td>Rule-based (Layer 1)</td><td>{', '.join(rule_fl) or 'None'}</td></tr>
<tr><td>Statistical (Layer 2)</td><td>{', '.join(stat_fl) or 'None'}</td></tr>
<tr><td>LLM-confirmed (Layer 3)</td><td>{', '.join(llm_fl) or 'None'}</td></tr>
<tr><td><strong>Final Flagged</strong></td><td><strong>{', '.join(combined) or 'None'}</strong></td></tr>
</tbody></table>
<h2>Explanations ({len(combined)} features)</h2>
<table><thead><tr><th>Feature</th><th>Explanation</th></tr></thead><tbody>{exp_rows or '<tr><td colspan=2>No features flagged</td></tr>'}</tbody></table>
<h2>Recommendation</h2>
<div class="rec-box">{rec or 'All features are safe to use.'}</div>
</body></html>"""
