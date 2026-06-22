"""Model Comparison Report builder."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timezone

def build_model_comparison_report(data: dict[str, Any]) -> str:
    table     = data.get("evaluation", {}).get("comparison_table", [])
    task_type = data.get("task_type", "classification")
    best      = data.get("evaluation", {}).get("best_model", "")

    header_cols = list(table[0].keys()) if table else ["rank","model"]
    header_html = "".join(f"<th>{h}</th>" for h in header_cols)

    rows_html = ""
    for row in table:
        is_best = row.get("model","") == best
        style   = "background:#d4edda;font-weight:600" if is_best else ""
        cells   = "".join(f"<td>{row.get(h,'')}</td>" for h in header_cols)
        rows_html += f"<tr style='{style}'>{cells}</tr>"

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Model Comparison</title>
<style>body{{font-family:system-ui;max-width:960px;margin:40px auto;padding:0 20px}}
h1{{color:#2c3e50}}table{{width:100%;border-collapse:collapse;margin:16px 0}}
th,td{{border:1px solid #dee2e6;padding:8px 12px;text-align:right}}th{{background:#f8f9fa;text-align:left}}td:first-child,td:nth-child(2){{text-align:left}}
</style></head><body>
<h1>Model Comparison Report</h1>
<p style="color:#6c757d">Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp; Task: {task_type}</p>
<p>Best model: <strong>{best}</strong></p>
<h2>Ranked Results</h2>
<table><thead><tr>{header_html}</tr></thead><tbody>{rows_html or '<tr><td colspan=10>No results</td></tr>'}</tbody></table>
<p style="font-style:italic;color:#6c757d">Green row = best model</p>
</body></html>"""
