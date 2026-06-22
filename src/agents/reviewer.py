"""
src/agents/reviewer.py
-----------------------
ReviewerAgent -- Reflection Phase, Step 1.
Model: deepseek-r1:14b (reasoning model — handles nuanced critique well).

Acts as a senior data scientist reviewing the entire pipeline.
Reviews six dimensions and produces structured output:

  1. Data quality     — validation findings, missing values, class imbalance
  2. Feature engineering — encoding choices, dropped features, pipeline decisions
  3. Leakage risk     — confirms or challenges the leakage report
  4. Model selection  — appropriateness of chosen candidates for this task
  5. Evaluation       — metric choices, CV reliability, test set concerns
  6. Deployment risk  — what could go wrong in production

Output:
  - Structured dict with per-dimension critique + severity
  - Top 3 issues and recommendations
  - Overall verdict: "approve" | "approve_with_conditions" | "reject"
  - acceptance_flag (bool) — used by Learning Agent for scoring

LLM is called ONCE with a comprehensive context prompt.
<think> tags from deepseek-r1 are stripped before parsing.
Falls back to deterministic heuristic review if LLM unavailable.

State keys consumed:
  agent_outputs (all prior agents), task_type, dataset_profile,
  leakage_report, evaluation_summary, analysis_id, user_question

State keys produced:
  reviewer_output (dict)
  agent_outputs["reviewer"]
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger

log = get_logger("reviewer")

_REVIEWER_SYSTEM_PROMPT = """You are a Senior Data Scientist conducting a rigorous
pipeline review. You are direct, specific, and evidence-based — no vague feedback.

Review the ML pipeline described and produce a JSON response in this EXACT format:

{
  "dimensions": {
    "data_quality":        {"score": <0-10>, "findings": "<2-3 sentences>", "severity": "ok|warn|critical"},
    "feature_engineering": {"score": <0-10>, "findings": "<2-3 sentences>", "severity": "ok|warn|critical"},
    "leakage_risk":        {"score": <0-10>, "findings": "<2-3 sentences>", "severity": "ok|warn|critical"},
    "model_selection":     {"score": <0-10>, "findings": "<2-3 sentences>", "severity": "ok|warn|critical"},
    "evaluation":          {"score": <0-10>, "findings": "<2-3 sentences>", "severity": "ok|warn|critical"},
    "deployment_risk":     {"score": <0-10>, "findings": "<2-3 sentences>", "severity": "ok|warn|critical"}
  },
  "top_issues": [
    "<most critical issue>",
    "<second issue>",
    "<third issue>"
  ],
  "recommendations": [
    "<actionable recommendation 1>",
    "<actionable recommendation 2>",
    "<actionable recommendation 3>"
  ],
  "overall_verdict": "approve" | "approve_with_conditions" | "reject",
  "verdict_reasoning": "<one paragraph justifying the verdict>"
}

Score 10 = excellent, 0 = catastrophic failure.
Respond ONLY with the JSON object. No preamble, no markdown.
Do not include any text outside the JSON."""


class ReviewerAgent(BaseAgent):
    name = "reviewer"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        analysis_id    = context.get("analysis_id", str(uuid.uuid4()))
        task_type      = context.get("task_type", "classification")
        user_question  = context.get("user_question", "")
        agent_outputs  = context.get("agent_outputs", {})
        leakage_report = context.get("leakage_report", {})
        eval_summary   = context.get("evaluation_summary", {})
        profile        = context.get("dataset_profile", {})

        self.log.info("reviewer.start", task=task_type, model=self.model)

        # ── Build structured context for LLM ─────────────────────────────────
        review_context = _build_review_context(
            task_type=task_type,
            user_question=user_question,
            profile=profile,
            agent_outputs=agent_outputs,
            leakage_report=leakage_report,
            eval_summary=eval_summary,
        )

        # ── Call LLM (deepseek-r1:14b) ────────────────────────────────────────
        try:
            review = await self._llm_review(review_context)
        except Exception as exc:
            self.log.warning("reviewer.llm_failed",
                             error=str(exc)[:120], fallback="heuristic")
            review = _heuristic_review(
                agent_outputs, leakage_report, eval_summary, task_type
            )

        # ── Derive acceptance flag ────────────────────────────────────────────
        verdict         = review.get("overall_verdict", "approve_with_conditions")
        acceptance_flag = verdict in ("approve", "approve_with_conditions")

        # ── Compute composite reviewer score (0–1) ────────────────────────────
        dimensions = review.get("dimensions", {})
        scores     = [
            v.get("score", 5) for v in dimensions.values()
            if isinstance(v, dict) and isinstance(v.get("score"), (int, float))
        ]
        reviewer_score = round(sum(scores) / (len(scores) * 10), 3) if scores else 0.5

        # ── Persist recommendations to SQLite ─────────────────────────────────
        for i, rec in enumerate(review.get("recommendations", [])[:5]):
            await self.call_tool("sqlite", "upsert",
                table="recommendations",
                record={
                    "id":           str(uuid.uuid4()),
                    "analysis_id":  analysis_id,
                    "agent_source": self.name,
                    "category":     "reviewer_recommendation",
                    "content":      rec,
                    "priority":     "high" if i == 0 else "medium",
                },
            )

        # ── Emit A2A result ───────────────────────────────────────────────────
        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "reviewer",
                "success":   True,
                "artifacts": {
                    "overall_verdict":   verdict,
                    "acceptance_flag":   acceptance_flag,
                    "reviewer_score":    reviewer_score,
                    "n_recommendations": len(review.get("recommendations", [])),
                    "n_critical_dims":   sum(
                        1 for v in dimensions.values()
                        if isinstance(v, dict) and v.get("severity") == "critical"
                    ),
                },
                "reasoning": review.get("verdict_reasoning", "")[:500],
                "warnings": review.get("top_issues", [])[:3],
            },
        )

        self.log.info(
            "reviewer.done",
            verdict=verdict,
            score=reviewer_score,
            acceptance=acceptance_flag,
        )

        reviewer_output = {
            **review,
            "reviewer_score":   reviewer_score,
            "acceptance_flag":  acceptance_flag,
            "overall_verdict":  verdict,
            "top_issues":       review.get("top_issues", []),
            "recommendations":  review.get("recommendations", []),
        }

        return {
            "reviewer_output": reviewer_output,
            "agent_outputs": {
                **agent_outputs,
                "reviewer": reviewer_output,
            },
        }

    async def _llm_review(self, review_context: str) -> dict[str, Any]:
        from langchain_ollama import ChatOllama
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = ChatOllama(
            model=self.model,
            base_url=self.settings.ollama.base_url,
            temperature=0.1,   # slight temp for more nuanced critique
            timeout=self.settings.ollama.request_timeout,
        )

        response = await llm.ainvoke([
            SystemMessage(content=_REVIEWER_SYSTEM_PROMPT),
            HumanMessage(content=review_context),
        ])

        raw = _strip_think_tags(response.content.strip())
        return json.loads(raw)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _strip_think_tags(text: str) -> str:
    """Strip think blocks, markdown fences, and extract first JSON object."""
    import re
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0).strip()
    return text.strip()
def _build_review_context(
    task_type:      str,
    user_question:  str,
    profile:        dict,
    agent_outputs:  dict,
    leakage_report: dict,
    eval_summary:   dict,
) -> str:
    val_out  = agent_outputs.get("data_validation", {})
    fe_out   = agent_outputs.get("feature_engineering", {})
    exp_out  = agent_outputs.get("experimentation", {})
    eval_out = agent_outputs.get("evaluation", {})

    lines = [
        f"## Pipeline Review Request",
        f"Business objective: {user_question or 'predict target variable'}",
        f"Task type: {task_type}",
        "",
        "## Data Quality",
        f"- Rows: {profile.get('fingerprint', {}).get('n_rows', 'unknown')}",
        f"- Columns: {profile.get('fingerprint', {}).get('n_cols', 'unknown')}",
        f"- Missing ratio: {profile.get('fingerprint', {}).get('missing_ratio', 0):.1%}",
        f"- Class imbalance: {profile.get('fingerprint', {}).get('class_imbalance', 0):.2f}",
        f"- Quality score: {val_out.get('quality_score', 'N/A')}",
        f"- Quality grade: {val_out.get('quality_grade', 'N/A')}",
        f"- Issues found: {len(val_out.get('issues', []))}",
        "",
        "## Feature Engineering",
        f"- Features in: {fe_out.get('n_features_in', 'N/A')}",
        f"- Features out: {fe_out.get('n_features_out', 'N/A')}",
        f"- Features dropped: {len(fe_out.get('dropped_features', {}))}",
        f"- Pipeline success: {fe_out.get('pipeline_success', 'N/A')}",
        f"- High cardinality cols: {profile.get('high_cardinality', [])}",
    ]

    # Leakage
    lines += [
        "",
        "## Leakage Report",
        f"- Risk level: {leakage_report.get('risk_level', 'unknown').upper()}",
        f"- Risk score: {leakage_report.get('risk_score', 0):.2f}",
        f"- Rule-flagged: {leakage_report.get('rule_flagged', [])}",
        f"- Stat-flagged: {leakage_report.get('stat_flagged', [])}",
        f"- LLM-flagged: {leakage_report.get('llm_flagged', [])}",
        f"- Final flagged: {leakage_report.get('combined_flagged', [])}",
        f"- Recommendation: {leakage_report.get('recommendation', '')[:300]}",
    ]

    # Evaluation
    ranked = eval_out.get("ranked_models", [])
    lines += [
        "",
        "## Model Evaluation",
        f"- Primary metric: {eval_out.get('primary_metric', 'N/A')}",
        f"- Best model: {eval_out.get('best_model', 'N/A')}",
        f"- Best score: {eval_out.get('best_score', 0):.4f}",
        f"- Underperforming: {eval_out.get('underperforming', False)}",
        f"- Models trained: {exp_out.get('n_models_trained', 0)}",
        f"- CV folds used: 5",
    ]
    if ranked:
        lines.append("- Model ranking:")
        for r in ranked[:3]:
            score = r.get("f1_weighted", r.get("r2", "?"))
            lines.append(f"  {r['rank']}. {r['model_type']}: {score}")

    return "\n".join(lines)


def _heuristic_review(
    agent_outputs:  dict,
    leakage_report: dict,
    eval_summary:   dict,
    task_type:      str,
) -> dict[str, Any]:
    """
    Deterministic fallback review when LLM is unavailable.
    Scores based on concrete metrics rather than LLM reasoning.
    """
    val_out  = agent_outputs.get("data_validation",   {})
    fe_out   = agent_outputs.get("feature_engineering", {})
    eval_out = agent_outputs.get("evaluation",         {})

    # Score each dimension
    quality_score  = min(10, round(val_out.get("quality_score", 70) / 10, 1))
    leakage_risk   = leakage_report.get("risk_score", 0.0)
    leakage_score  = round(10 * (1 - leakage_risk), 1)
    pipeline_ok    = fe_out.get("pipeline_success", True)
    fe_score       = 8 if pipeline_ok else 4
    best_score     = eval_out.get("best_score", 0.5)
    eval_score     = round(best_score * 10, 1)
    underperform   = eval_out.get("underperforming", False)
    model_score    = 5 if underperform else 8
    deploy_score   = 6 if leakage_risk > 0.3 else 8

    issues: list[str] = []
    recs:   list[str] = []

    if leakage_risk > 0.5:
        issues.append(f"High leakage risk ({leakage_risk:.2f}) — validate flagged features before deployment.")
        recs.append("Review and remove all leakage-flagged features.")

    if underperform:
        issues.append(f"Best model is underperforming (score={best_score:.3f}).")
        recs.append("Consider feature engineering improvements and larger training set.")

    quality_g = val_out.get("quality_grade", "B")
    if quality_g in ("D", "F"):
        issues.append(f"Data quality is {quality_g} — reliability concerns.")
        recs.append("Improve data collection and cleaning before retraining.")

    if not issues:
        issues.append("No critical issues detected.")
    if not recs:
        recs.append("Continue to deployment with standard monitoring.")

    verdict = "reject" if (leakage_risk > 0.7 or (underperform and best_score < 0.4)) \
        else "approve_with_conditions" if (underperform or leakage_risk > 0.3) \
        else "approve"

    return {
        "dimensions": {
            "data_quality":        {"score": quality_score, "findings": f"Grade: {quality_g}.", "severity": "ok" if quality_g in ("A","B") else "warn"},
            "feature_engineering": {"score": fe_score,      "findings": "Pipeline executed successfully." if pipeline_ok else "Pipeline failed.", "severity": "ok" if pipeline_ok else "critical"},
            "leakage_risk":        {"score": leakage_score, "findings": f"Risk score: {leakage_risk:.2f}.", "severity": "ok" if leakage_risk < 0.25 else ("warn" if leakage_risk < 0.5 else "critical")},
            "model_selection":     {"score": model_score,   "findings": f"Best score: {best_score:.3f}.", "severity": "ok" if not underperform else "warn"},
            "evaluation":          {"score": eval_score,    "findings": f"Primary metric: {best_score:.3f}.", "severity": "ok" if not underperform else "warn"},
            "deployment_risk":     {"score": deploy_score,  "findings": "Standard deployment concerns.", "severity": "ok"},
        },
        "top_issues":        issues[:3],
        "recommendations":   recs[:3],
        "overall_verdict":   verdict,
        "verdict_reasoning": f"Heuristic review: leakage={leakage_risk:.2f}, best_score={best_score:.3f}, quality={quality_g}.",
    }
