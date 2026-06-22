"""EDA Report builder."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timezone

def build_eda_report(data: dict[str, Any]) -> str:
    n_rows = data.get("n_rows", "?")
    n_cols = data.get("n_cols", "?")
    summary = data.get("summary_stats", {})
    outliers = data.get("outlier_report", {})
    balance  = data.get("class_balance", {})
    high_corr = data.get("high_corr_pairs", [])
    plot_ids  = data.get("plot_ids", [])

    stat_rows = ""
    for col, stats in list(summary.items())[:20]:
        if isinstance(stats, dict) and "mean" in stats:
            stat_rows += f"<tr><td>{col}</td><td>{stats.get('mean',''):.4g}</td><td>{stats.get('std',''):.4g}</td><td>{stats.get('min',''):.4g}</td><td>{stats.get('max',''):.4g}</td><td>{stats.get('missing',0)}</td></tr>"

    outlier_rows = ""
    for col, rep in list(outliers.items())[:20]:
        n_out = rep.get("n_outliers",0)
        if n_out > 0:
            outlier_rows += f"<tr><td>{col}</td><td>{n_out}</td><td>{rep.get('pct_outliers',0):.1%}</td><td>{rep.get('lower_fence',''):.3g}</td><td>{rep.get('upper_fence',''):.3g}</td></tr>"

    corr_rows = "".join(
        f"<tr><td>{a}</td><td>{b}</td><td style='font-weight:600;color:{'#dc3545' if abs(v)>0.95 else '#fd7e14'}'>{v:.3f}</td></tr>"
        for a,b,v in high_corr[:10]
    )

    balance_html = ""
    if balance.get("type") == "classification":
        for cls, cnt in balance.get("counts",{}).items():
            pct = balance.get("ratios",{}).get(cls, 0)
            balance_html += f"<tr><td>{cls}</td><td>{cnt}</td><td>{pct:.1%}</td></tr>"

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>EDA Report</title>
<style>body{{font-family:system-ui;max-width:960px;margin:40px auto;padding:0 20px}}
h1{{color:#2c3e50}}table{{width:100%;border-collapse:collapse;margin:16px 0}}
th,td{{border:1px solid #dee2e6;padding:8px 12px}}th{{background:#f8f9fa}}
</style></head><body>
<h1>Exploratory Data Analysis Report</h1>
<p style="color:#6c757d">Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</p>
<p><strong>Dataset:</strong> {n_rows} rows x {n_cols} columns. <strong>Plots generated:</strong> {len(plot_ids)}</p>
<h2>Numeric Summary Statistics</h2>
<table><thead><tr><th>Column</th><th>Mean</th><th>Std</th><th>Min</th><th>Max</th><th>Missing</th></tr></thead><tbody>{stat_rows or '<tr><td colspan=6>No numeric columns</td></tr>'}</tbody></table>
<h2>Outlier Report (IQR method)</h2>
<table><thead><tr><th>Column</th><th>N Outliers</th><th>% Outliers</th><th>Lower Fence</th><th>Upper Fence</th></tr></thead><tbody>{outlier_rows or '<tr><td colspan=5>No outliers detected</td></tr>'}</tbody></table>
<h2>High Correlation Pairs (|r| &ge; 0.85)</h2>
<table><thead><tr><th>Feature A</th><th>Feature B</th><th>Pearson r</th></tr></thead><tbody>{corr_rows or '<tr><td colspan=3>No high-correlation pairs</td></tr>'}</tbody></table>
{'<h2>Class Balance</h2><table><thead><tr><th>Class</th><th>Count</th><th>Frequency</th></tr></thead><tbody>' + balance_html + '</tbody></table>' if balance_html else ''}
</body></html>"""
