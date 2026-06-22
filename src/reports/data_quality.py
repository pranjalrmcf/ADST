"""Data Quality Report builder."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timezone

def build_data_quality_report(data: dict[str, Any]) -> str:
    score  = data.get("quality_score", 0)
    grade  = data.get("quality_grade", "?")
    issues = data.get("issues", [])
    col_reports = data.get("column_reports", [])
    n_rows = data.get("n_rows", "?")
    n_cols = data.get("n_cols", "?")
    n_dupes = data.get("n_duplicate_rows", 0)
    miss   = data.get("overall_missing_ratio", 0)

    severity_color = {"CRITICAL":"#dc3545","ERROR":"#fd7e14","WARNING":"#ffc107","INFO":"#17a2b8"}

    issue_rows = ""
    for i in issues:
        col = severity_color.get(i.get("severity","INFO"), "#6c757d")
        issue_rows += f"<tr><td style='color:{col};font-weight:600'>{i.get('severity','')}</td><td>{i.get('column','')}</td><td>{i.get('message','')}</td></tr>"

    col_rows = ""
    for c in col_reports[:30]:
        miss_pct = f"{c.get('missing_ratio',0):.1%}"
        col_rows += f"<tr><td>{c.get('name','')}</td><td>{c.get('dtype_inferred','')}</td><td>{c.get('unique_count','')}</td><td>{miss_pct}</td><td>{'Yes' if c.get('is_constant') else 'No'}</td></tr>"

    grade_color = {"A":"#28a745","B":"#17a2b8","C":"#ffc107","D":"#fd7e14","F":"#dc3545"}.get(grade,"#6c757d")

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Data Quality Report</title>
<style>body{{font-family:system-ui;max-width:960px;margin:40px auto;padding:0 20px;color:#333}}
h1{{color:#2c3e50}}table{{width:100%;border-collapse:collapse;margin:16px 0}}
th,td{{border:1px solid #dee2e6;padding:8px 12px;text-align:left}}th{{background:#f8f9fa}}
.badge{{display:inline-block;padding:4px 12px;border-radius:20px;color:#fff;font-size:1.1em}}
.score-card{{display:inline-block;padding:20px 32px;border-radius:8px;margin:8px;text-align:center;background:#f8f9fa}}
</style></head><body>
<h1>Data Quality Report</h1>
<p style="color:#6c757d">Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</p>
<div class="score-card"><div style="font-size:2.5em;color:{grade_color};font-weight:700">{grade}</div><div>Quality Grade</div></div>
<div class="score-card"><div style="font-size:2.5em;font-weight:700">{score:.0f}</div><div>Quality Score / 100</div></div>
<div class="score-card"><div style="font-size:2em;font-weight:700">{n_rows}</div><div>Rows</div></div>
<div class="score-card"><div style="font-size:2em;font-weight:700">{n_cols}</div><div>Columns</div></div>
<div class="score-card"><div style="font-size:2em;font-weight:700">{n_dupes}</div><div>Duplicate Rows</div></div>
<div class="score-card"><div style="font-size:2em;font-weight:700">{miss:.1%}</div><div>Overall Missing</div></div>
<h2>Issues ({len(issues)})</h2>
<table><thead><tr><th>Severity</th><th>Column</th><th>Message</th></tr></thead><tbody>{issue_rows or '<tr><td colspan=3>No issues found</td></tr>'}</tbody></table>
<h2>Column Summary (top 30)</h2>
<table><thead><tr><th>Column</th><th>Type</th><th>Unique</th><th>Missing %</th><th>Constant</th></tr></thead><tbody>{col_rows or '<tr><td colspan=5>No columns</td></tr>'}</tbody></table>
</body></html>"""
