"""Learning Report builder."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timezone

def build_learning_report_html(data: dict[str, Any]) -> str:
    lr       = data.get("learning_report", {})
    scores   = data.get("agent_scorecards", [])

    if not lr:
        return "<html><body><h1>Learning Report</h1><p>No learning data available.</p></body></html>"

    exp_score = lr.get("experience_score", 0.0)
    breakdown = lr.get("score_breakdown", {})
    succeeded = lr.get("what_succeeded", [])
    failed    = lr.get("what_failed", [])
    reuse     = lr.get("what_to_reuse", [])
    avoid     = lr.get("what_to_avoid", [])
    templates = lr.get("templates_created", [])
    episode   = lr.get("episode_stored", False)

    score_color = "#28a745" if exp_score >= 0.7 else ("#ffc107" if exp_score >= 0.4 else "#dc3545")

    bd_rows = "".join(
        f"<tr><td>{k.replace('_contrib','').replace('_',' ').title()}</td><td>{v:+.4f}</td></tr>"
        for k, v in breakdown.items()
    )

    sc_rows = ""
    for sc in scores:
        quality = sc.get("output_quality", 0)
        qcolor  = "#28a745" if quality >= 0.7 else ("#ffc107" if quality >= 0.4 else "#dc3545")
        sc_rows += f"<tr><td>{sc.get('agent_name','')}</td><td>{'Yes' if sc.get('task_success') else 'No'}</td><td style='color:{qcolor};font-weight:600'>{quality:.3f}</td><td>{sc.get('tool_usage_accuracy',0):.3f}</td><td>{', '.join(sc.get('failure_modes',[]) or ['none'])}</td></tr>"

    suc_html  = "".join(f"<li style='color:#28a745'>{s}</li>" for s in succeeded)
    fail_html = "".join(f"<li style='color:#dc3545'>{f}</li>" for f in failed)
    reuse_html = "".join(f"<li>{r}</li>" for r in reuse)
    avoid_html = "".join(f"<li>{a}</li>" for a in avoid)
    tmpl_html  = "".join(f"<li><code>{t}</code></li>" for t in templates)

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Learning Report</title>
<style>body{{font-family:system-ui;max-width:960px;margin:40px auto;padding:0 20px}}
h1{{color:#2c3e50}}table{{width:100%;border-collapse:collapse;margin:16px 0}}
th,td{{border:1px solid #dee2e6;padding:8px 12px}}th{{background:#f8f9fa}}
.score-box{{display:inline-block;background:#f8f9fa;border-radius:8px;padding:20px 32px;text-align:center;margin-bottom:16px}}
</style></head><body>
<h1>Learning Report</h1>
<p style="color:#6c757d">Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</p>
<div class="score-box">
<div style="font-size:2.5em;color:{score_color};font-weight:700">{exp_score:.3f}</div>
<div>Experience Score (0–1)</div>
</div>
<p><strong>Episode stored in memory:</strong> {'Yes' if episode else 'No'}</p>
<h2>Score Breakdown</h2>
<table><thead><tr><th>Component</th><th>Contribution</th></tr></thead><tbody>{bd_rows}</tbody></table>
<h2>What Succeeded</h2><ul>{suc_html or '<li>Nothing notable</li>'}</ul>
<h2>What Failed</h2><ul>{fail_html or '<li>No failures</li>'}</ul>
<h2>What to Reuse</h2><ul>{reuse_html or '<li>No reuse patterns identified</li>'}</ul>
<h2>What to Avoid</h2><ul>{avoid_html or '<li>Nothing to flag</li>'}</ul>
{'<h2>Strategy Templates Created</h2><ul>' + tmpl_html + '</ul>' if templates else ''}
<h2>Agent Scorecards</h2>
<table><thead><tr><th>Agent</th><th>Succeeded</th><th>Output Quality</th><th>Tool Accuracy</th><th>Failure Modes</th></tr></thead><tbody>{sc_rows or '<tr><td colspan=5>No scorecards</td></tr>'}</tbody></table>
</body></html>"""
