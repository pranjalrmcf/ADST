"""
src/agents/rca.py
------------------
RCAAgent -- Reflection Phase, Step 3 (conditional).
Model: qwen3:8b.

Triggered ONLY when EvaluationAgent sets underperforming=True.
Performs root cause analysis by tracing the failure through the pipeline.

Investigation checklist (deterministic first, LLM for narrative):
  1. Data quality signal   — quality score, grade, n_issues
  2. Class imbalance       — majority ratio vs threshold
  3. Feature quality       — n_features_out, dropped ratio
  4. Leakage contamination — was the pipeline run with leaked features?
  5. CV reliability        — cv_std high relative to cv_mean?
  6. Training size         — is n_train too small for this n_features?
  7. Hyperparameter space  — did Optuna converge? n_trials vs best_score jump

Output:
  - root_causes: list of identified causes with evidence
  - severity: "low" | "medium" | "high"
  - action_plan: prioritised list of fixes
  - estimated_improvement: "X-Y%" (LLM estimate)
  - rca_narrative: free-text explanation (LLM-generated or heuristic)

Falls back to deterministic heuristic analysis if LLM unavailable.

State keys consumed:
  agent_outputs, evaluation_summary, leakage_report,
  dataset_profile, task_type, analysis_id

State keys produced:
  rca_output (dict)
  agent_outputs["rca"]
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

log = get_logger("rca")

# Thresholds used in deterministic checks
_HIGH_CV_STD_RATIO    = 0.15   # cv_std / cv_mean > this = unstable
_MIN_TRAIN_RATIO      = 10     # n_train / n_features < this = underpowered
_IMBALANCE_WARN       = 0.80   # majority class > 80%
_LEAKAGE_RISK_WARN    = 0.30   # risk_score > this at training time is suspicious
_QUALITY_WARN         = 60.0   # quality_score < this

_RCA_SYSTEM_PROMPT = """You are a Senior ML Engineer performing root cause analysis
on an underperforming ML model. Based on the evidence provided, generate a concise
RCA report.

Respond ONLY with a valid JSON object:
{
  "root_causes": [
    {"cause": "<name>", "evidence": "<specific evidence>", "severity": "low|medium|high"}
  ],
  "action_plan": [
    "<specific fix 1>",
    "<specific fix 2>",
    "<specific fix 3>"
  ],
  "estimated_improvement": "<e.g. 5-15% improvement in F1>",
  "rca_narrative": "<one paragraph summary of the failure and recommended path forward>"
}

Be specific and actionable. Reference the actual numbers provided.
No preamble, no markdown, no text outside the JSON."""


class RCAAgent(BaseAgent):
    name = "rca"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))
        task_type     = context.get("task_type", "classification")
        agent_outputs = context.get("agent_outputs", {})
        eval_summary  = context.get("evaluation_summary", {})
        leakage       = context.get("leakage_report", {})
        profile       = context.get("dataset_profile", {})

        self.log.info("rca.start", task=task_type, model=self.model)

        # ── 1. Deterministic investigation ────────────────────────────────────
        deterministic_causes = _investigate(
            agent_outputs=agent_outputs,
            eval_summary=eval_summary,
            leakage=leakage,
            profile=profile,
            task_type=task_type,
        )

        # ── 2. LLM narrative (or heuristic fallback) ──────────────────────────
        rca_context = _build_rca_context(
            task_type, agent_outputs, eval_summary, leakage, profile,
            deterministic_causes
        )

        try:
            llm_result = await self._llm_rca(rca_context)
        except Exception as exc:
            self.log.warning("rca.llm_failed",
                             error=str(exc)[:120], fallback="heuristic")
            llm_result = _heuristic_rca(deterministic_causes, task_type)

        # Merge: deterministic causes take precedence; LLM adds narrative
        all_causes = deterministic_causes + [
            c for c in llm_result.get("root_causes", [])
            if c.get("cause") not in {d["cause"] for d in deterministic_causes}
        ]

        severity = _overall_severity(all_causes)
        action_plan = llm_result.get("action_plan", _default_action_plan(deterministic_causes))
        narrative   = llm_result.get("rca_narrative", _default_narrative(deterministic_causes, task_type))
        improvement = llm_result.get("estimated_improvement", "unclear without further investigation")

        # ── 3. Persist RCA as recommendations ────────────────────────────────
        for fix in action_plan[:5]:
            await self.call_tool("sqlite", "upsert",
                table="recommendations",
                record={
                    "id":           str(uuid.uuid4()),
                    "analysis_id":  analysis_id,
                    "agent_source": self.name,
                    "category":     "rca_action_plan",
                    "content":      fix,
                    "priority":     "high",
                },
            )

        # ── 4. Emit A2A result ────────────────────────────────────────────────
        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "rca",
                "success":   True,
                "artifacts": {
                    "n_root_causes":  len(all_causes),
                    "severity":       severity,
                    "n_action_items": len(action_plan),
                    "improvement":    improvement,
                },
                "reasoning": narrative[:500],
                "warnings":  [c["cause"] for c in all_causes if c.get("severity") == "high"],
            },
        )

        rca_output = {
            "root_causes":            all_causes,
            "severity":               severity,
            "action_plan":            action_plan,
            "estimated_improvement":  improvement,
            "rca_narrative":          narrative,
            "n_deterministic_causes": len(deterministic_causes),
        }

        self.log.info("rca.done",
                      n_causes=len(all_causes), severity=severity)

        return {
            "rca_output": rca_output,
            "agent_outputs": {**agent_outputs, "rca": rca_output},
        }

    async def _llm_rca(self, rca_context: str) -> dict[str, Any]:
        from langchain_ollama import ChatOllama
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = ChatOllama(
            model=self.model,
            base_url=self.settings.ollama.base_url,
            temperature=0,
            timeout=self.settings.ollama.request_timeout,
        )

        response = await llm.ainvoke([
            SystemMessage(content=_RCA_SYSTEM_PROMPT),
            HumanMessage(content=rca_context),
        ])

        raw = re.sub(r"<think>.*?</think>", "", response.content.strip(), flags=re.DOTALL).strip()
        raw = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
        import re as _re
        match = _re.search(r"\{.*\}", raw, _re.DOTALL)
        if match:
            raw = match.group(0).strip()
        return json.loads(raw)


# ---------------------------------------------------------------------------
# Deterministic investigation
# ---------------------------------------------------------------------------

def _investigate(
    agent_outputs: dict,
    eval_summary:  dict,
    leakage:       dict,
    profile:       dict,
    task_type:     str,
) -> list[dict[str, Any]]:
    """Pure function: returns list of identified causes with evidence."""
    causes: list[dict] = []

    val_out  = agent_outputs.get("data_validation", {})
    fe_out   = agent_outputs.get("feature_engineering", {})
    eval_out = agent_outputs.get("evaluation", {})
    exp_out  = agent_outputs.get("experimentation", {})

    # 1. Data quality
    quality_score = val_out.get("quality_score", 100.0)
    if quality_score < _QUALITY_WARN:
        causes.append({
            "cause":    "poor_data_quality",
            "evidence": f"Quality score {quality_score:.0f}/100 (grade {val_out.get('quality_grade','?')}). "
                        f"{len(val_out.get('issues', []))} issues detected.",
            "severity": "high" if quality_score < 40 else "medium",
        })

    # 2. Class imbalance
    fp = profile.get("fingerprint", {})
    imbalance = fp.get("class_imbalance", 0.0)
    if task_type == "classification" and imbalance > _IMBALANCE_WARN:
        causes.append({
            "cause":    "class_imbalance",
            "evidence": f"Majority class = {imbalance:.1%}. "
                        "Model may be biased toward majority class. "
                        "Consider class_weight='balanced' or SMOTE.",
            "severity": "high" if imbalance > 0.90 else "medium",
        })

    # 3. Feature scarcity
    n_features_out = fe_out.get("n_features_out", 0)
    n_features_in  = fe_out.get("n_features_in", 1)
    n_rows         = fp.get("n_rows", 1000)
    n_train        = round(n_rows * 0.8)
    if n_features_out > 0 and n_train / max(n_features_out, 1) < _MIN_TRAIN_RATIO:
        causes.append({
            "cause":    "insufficient_training_samples",
            "evidence": f"Training rows (~{n_train}) / features ({n_features_out}) = "
                        f"{n_train/max(n_features_out,1):.1f} < threshold {_MIN_TRAIN_RATIO}. "
                        "Model may be underpowered. Reduce dimensionality or gather more data.",
            "severity": "high",
        })

    dropped_ratio = (n_features_in - n_features_out) / max(n_features_in, 1)
    if dropped_ratio > 0.5:
        causes.append({
            "cause":    "excessive_feature_dropping",
            "evidence": f"{dropped_ratio:.0%} of features dropped during leakage/FE. "
                        "Too few informative features remaining.",
            "severity": "medium",
        })

    # 4. Leakage contamination
    leakage_risk = leakage.get("risk_score", 0.0)
    if leakage_risk > _LEAKAGE_RISK_WARN:
        causes.append({
            "cause":    "residual_leakage_risk",
            "evidence": f"Leakage risk score {leakage_risk:.2f} at training time. "
                        f"Flagged: {leakage.get('combined_flagged', [])}. "
                        "Remaining leakage may inflate training metrics.",
            "severity": "high" if leakage_risk > 0.5 else "medium",
        })

    # 5. CV instability
    ranked = eval_out.get("ranked_models", [])
    if ranked:
        best = ranked[0]
        cv_mean = best.get("cv_mean", 0.0)
        cv_std  = best.get("cv_std", 0.0)
        if cv_mean > 0 and cv_std / cv_mean > _HIGH_CV_STD_RATIO:
            causes.append({
                "cause":    "high_cv_variance",
                "evidence": f"Best model CV: mean={cv_mean:.3f}, std={cv_std:.3f} "
                            f"(ratio={cv_std/cv_mean:.2f} > {_HIGH_CV_STD_RATIO}). "
                            "High variance suggests unstable generalisation.",
                "severity": "medium",
            })

    return causes


def _overall_severity(causes: list[dict]) -> str:
    if any(c.get("severity") == "high" for c in causes):
        return "high"
    if any(c.get("severity") == "medium" for c in causes):
        return "medium"
    if causes:
        return "low"
    return "low"


def _build_rca_context(
    task_type:     str,
    agent_outputs: dict,
    eval_summary:  dict,
    leakage:       dict,
    profile:       dict,
    det_causes:    list[dict],
) -> str:
    eval_out = agent_outputs.get("evaluation", {})
    fp       = profile.get("fingerprint", {})
    ranked   = eval_out.get("ranked_models", [])
    best     = ranked[0] if ranked else {}

    lines = [
        f"Task: {task_type}",
        f"Best model: {eval_out.get('best_model','?')}",
        f"Best CV score: {best.get('cv_mean',0):.4f} +/- {best.get('cv_std',0):.4f}",
        f"Test metrics: {dict(list(eval_summary.get('best_metrics', {}).items())[:5])}",
        f"Underperforming: True",
        f"Dataset rows: {fp.get('n_rows', '?')}",
        f"Features after FE: {agent_outputs.get('feature_engineering',{}).get('n_features_out','?')}",
        f"Class imbalance: {fp.get('class_imbalance', 0):.2f}",
        f"Data quality score: {agent_outputs.get('data_validation',{}).get('quality_score','?')}",
        f"Leakage risk: {leakage.get('risk_score',0):.2f}",
        "",
        "Deterministically identified causes:",
    ]
    for c in det_causes:
        lines.append(f"  [{c['severity'].upper()}] {c['cause']}: {c['evidence'][:200]}")

    return "\n".join(lines)


def _heuristic_rca(
    det_causes: list[dict],
    task_type: str,
) -> dict[str, Any]:
    if not det_causes:
        return {
            "root_causes": [{
                "cause": "unknown", "evidence": "No clear deterministic cause found.",
                "severity": "low"
            }],
            "action_plan": [
                "Gather more training data.",
                "Experiment with additional feature engineering.",
                "Try ensemble methods.",
            ],
            "estimated_improvement": "5-15% improvement possible",
            "rca_narrative": "No clear root cause identified. Recommend data and feature quality review.",
        }

    top = det_causes[0]
    plans = {
        "poor_data_quality": [
            "Improve data collection pipeline.",
            "Fix missing value imputation strategy.",
            "Remove or correct invalid records.",
        ],
        "class_imbalance": [
            "Apply class_weight='balanced' to model.",
            "Use stratified k-fold with SMOTE on training folds.",
            "Optimise recall/F2 instead of accuracy.",
        ],
        "insufficient_training_samples": [
            "Collect more labelled samples.",
            "Apply dimensionality reduction (PCA/feature selection).",
            "Use regularisation to reduce overfitting.",
        ],
        "residual_leakage_risk": [
            "Remove all leakage-flagged features completely.",
            "Re-run pipeline with stricter leakage thresholds.",
            "Validate feature availability at prediction time.",
        ],
        "high_cv_variance": [
            "Increase number of CV folds to 10.",
            "Use nested cross-validation for HPO.",
            "Add regularisation to reduce model variance.",
        ],
    }.get(top["cause"], ["Investigate data and feature quality.", "Gather more data."])

    return {
        "root_causes":           det_causes,
        "action_plan":           plans,
        "estimated_improvement": "5-20% improvement expected if primary cause addressed",
        "rca_narrative":         f"Primary cause: {top['cause']}. {top['evidence']}",
    }


def _default_action_plan(causes: list[dict]) -> list[str]:
    if not causes:
        return ["Review data quality and collect more samples."]
    return [f"Address {c['cause']}: {c['evidence'][:80]}" for c in causes[:3]]


def _default_narrative(causes: list[dict], task_type: str) -> str:
    if not causes:
        return "No specific root cause identified via deterministic analysis."
    return (
        f"Identified {len(causes)} root cause(s). "
        f"Primary: {causes[0]['cause']} ({causes[0]['severity']} severity). "
        f"Action: {causes[0]['evidence'][:200]}"
    )
