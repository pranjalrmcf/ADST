"""Executive Summary Report builder."""
from __future__ import annotations
from typing import Any
from datetime import datetime, timezone

def build_executive_summary(data: dict[str, Any]) -> str:
    ao        = data.get("agent_outputs", {})
    task_type = data.get("task_type", "classification")
    question  = data.get("user_question", "")
    eval_s    = data.get("evaluation_summary", {})
    leakage   = data.get("leakage_report", {})
    exp_score = data.get("experience_score", 0.0)

    best_model   = eval_s.get("best_model", "unknown")
    primary      = eval_s.get("primary_metric", "score")
    best_metrics = eval_s.get("best_metrics", {})
    best_score   = best_metrics.get(primary, 0.0) or 0.0
    underperf    = eval_s.get("underperforming", False)
    reviewer_vd  = ao.get("reviewer", {}).get("overall_verdict", "N/A")
    leakage_lvl  = leakage.get("risk_level", "unknown")
    n_flagged    = len(leakage.get("combined_flagged", []))
    quality_g    = ao.get("data_validation", {}).get("quality_grade", "?")

    score_color  = "#28a745" if best_score >= 0.75 else ("#ffc107" if best_score >= 0.55 else "#dc3545")
    verdict_color= {"approve":"#28a745","approve_with_conditions":"#ffc107","reject":"#dc3545"}.get(reviewer_vd,"#6c757d")
    leakage_color= {"none":"#28a745","low":"#17a2b8","medium":"#ffc107","high":"#fd7e14","critical":"#dc3545"}.get(leakage_lvl,"#6c757d")
    exp_color    = "#28a745" if exp_score >= 0.7 else ("#ffc107" if exp_score >= 0.4 else "#dc3545")

    recs = ao.get("reviewer", {}).get("recommendations", [])
    rec_html = "".join(f"<li>{r}</li>" for r in recs[:5])

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Executive Summary</title>
<style>body{{font-family:system-ui;max-width:960px;margin:40px auto;padding:0 20px;color:#333}}
h1{{color:#2c3e50}}.kpi-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:24px 0}}
.kpi{{background:#f8f9fa;border-radius:8px;padding:20px;text-align:center}}
.kpi .val{{font-size:2em;font-weight:700}}.kpi .lbl{{color:#6c757d;margin-top:4px}}
</style></head><body>
<h1>Executive Summary</h1>
<p style="color:#6c757d">Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</p>
<p><strong>Objective:</strong> {question or 'N/A'} &nbsp;|&nbsp; <strong>Task:</strong> {task_type}</p>
<div class="kpi-grid">
<div class="kpi"><div class="val" style="color:{score_color}">{best_score:.3f}</div><div class="lbl">Best {primary}</div></div>
<div class="kpi"><div class="val">{best_model.replace('_',' ').title()}</div><div class="lbl">Best Model</div></div>
<div class="kpi"><div class="val" style="color:{verdict_color}">{reviewer_vd.replace('_',' ').title()}</div><div class="lbl">Reviewer Verdict</div></div>
<div class="kpi"><div class="val" style="color:{leakage_color}">{leakage_lvl.title()}</div><div class="lbl">Leakage Risk ({n_flagged} flagged)</div></div>
<div class="kpi"><div class="val">{quality_g}</div><div class="lbl">Data Quality</div></div>
<div class="kpi"><div class="val" style="color:{exp_color}">{exp_score:.3f}</div><div class="lbl">Experience Score</div></div>
</div>
<h2>Key Recommendations</h2>
<ul>{rec_html or '<li>No recommendations generated.</li>'}</ul>
<p style="color:{'#dc3545' if underperf else '#28a745'};font-weight:600">
{'Model is underperforming — see RCA report for root cause analysis.' if underperf else 'Model performance meets acceptable threshold.'}
</p>
</body></html>"""
