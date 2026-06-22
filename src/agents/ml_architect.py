"""
src/agents/ml_architect.py
---------------------------
MLArchitectAgent -- Reflection Phase, Step 2.
Model: qwen3:14b.

Generates deployment and monitoring strategy for the best model.

Outputs:
  1. Deployment architecture diagram  (Mermaid flowchart)
  2. Serving architecture diagram     (Mermaid flowchart)
  3. Monitoring strategy              (structured dict)
  4. Drift detection strategy         (structured dict)
  5. Retraining strategy              (structured dict)

All diagrams are valid Mermaid syntax renderable in the Streamlit UI.
The narrative text is LLM-generated; the diagram skeletons are
deterministically constructed from pipeline metadata and enriched by LLM.

Falls back to template diagrams if LLM is unavailable.

State keys consumed:
  evaluation_summary, task_type, dataset_profile,
  preprocessing_artifact, leakage_report, analysis_id, user_question

State keys produced:
  architect_output (dict)
  agent_outputs["ml_architect"]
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

log = get_logger("ml_architect")

_ARCHITECT_SYSTEM_PROMPT = """You are a Senior ML Architect designing production deployment
for a trained ML model. Based on the pipeline context provided, generate a comprehensive
architecture specification.

Respond ONLY with a valid JSON object in this EXACT format:
{
  "serving_notes": "<2-3 sentences about serving strategy>",
  "monitoring_strategy": {
    "latency_budget_ms": <integer>,
    "key_metrics": ["<metric1>", "<metric2>", "<metric3>"],
    "alerting_thresholds": {"<metric>": "<threshold>"},
    "dashboard_panels": ["<panel1>", "<panel2>", "<panel3>"]
  },
  "drift_detection": {
    "method": "<PSI | KS-test | ADWIN | custom>",
    "features_to_monitor": ["<col1>", "<col2>"],
    "check_frequency": "<daily | weekly | per-batch>",
    "drift_threshold": <float 0.0-1.0>,
    "action_on_drift": "<what to do when drift detected>"
  },
  "retraining_strategy": {
    "trigger": "<schedule | drift | performance>",
    "frequency": "<description>",
    "min_new_samples": <integer>,
    "validation_approach": "<A/B test | shadow mode | champion-challenger>"
  },
  "risks": ["<risk1>", "<risk2>", "<risk3>"]
}

No preamble, no markdown, no text outside the JSON."""


class MLArchitectAgent(BaseAgent):
    name = "architect"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))
        task_type     = context.get("task_type", "classification")
        user_question = context.get("user_question", "")
        eval_summary  = context.get("evaluation_summary", {})
        profile       = context.get("dataset_profile", {})
        artifact      = context.get("preprocessing_artifact", {})
        leakage       = context.get("leakage_report", {})
        agent_outputs = context.get("agent_outputs", {})

        self.log.info("architect.start", task=task_type, model=self.model)

        best_model   = eval_summary.get("best_model", "unknown")
        best_metrics = eval_summary.get("best_metrics", {})
        n_features   = len(artifact.get("feature_names", []))
        safe_cols    = context.get("safe_features", [])

        # ── 1. Always generate deterministic Mermaid diagrams ─────────────────
        deploy_diagram  = _build_deployment_diagram(
            best_model, task_type, n_features
        )
        serving_diagram = _build_serving_diagram(
            best_model, task_type
        )

        # ── 2. LLM-enriched strategy (or deterministic fallback) ──────────────
        arch_context = _build_arch_context(
            task_type, user_question, best_model,
            best_metrics, n_features, safe_cols, profile, leakage
        )

        try:
            strategy = await self._llm_strategy(arch_context)
        except Exception as exc:
            self.log.warning("architect.llm_failed",
                             error=str(exc)[:100], fallback="template")
            strategy = _template_strategy(task_type, best_model, n_features)

        # ── 3. Persist recommendation ─────────────────────────────────────────
        await self.call_tool("sqlite", "upsert",
            table="recommendations",
            record={
                "id":           str(uuid.uuid4()),
                "analysis_id":  analysis_id,
                "agent_source": self.name,
                "category":     "deployment_architecture",
                "content":      (
                    f"Best model: {best_model}. "
                    f"Serving: {strategy.get('serving_notes', '')[:200]} "
                    f"Retraining trigger: {strategy.get('retraining_strategy', {}).get('trigger', 'N/A')}."
                ),
                "priority": "high",
            },
        )

        # ── 4. Emit A2A result ────────────────────────────────────────────────
        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "ml_architect",
                "success":   True,
                "artifacts": {
                    "best_model":         best_model,
                    "n_features":         n_features,
                    "retraining_trigger": strategy.get("retraining_strategy", {}).get("trigger", "N/A"),
                    "drift_method":       strategy.get("drift_detection", {}).get("method", "N/A"),
                },
                "reasoning": strategy.get("serving_notes", "")[:300],
                "warnings":  strategy.get("risks", [])[:3],
            },
        )

        architect_output = {
            "best_model":         best_model,
            "deployment_diagram": deploy_diagram,
            "serving_diagram":    serving_diagram,
            "serving_notes":      strategy.get("serving_notes", ""),
            "monitoring_strategy": strategy.get("monitoring_strategy", {}),
            "drift_detection":    strategy.get("drift_detection", {}),
            "retraining_strategy": strategy.get("retraining_strategy", {}),
            "risks":              strategy.get("risks", []),
            "n_features":         n_features,
            "task_type":          task_type,
        }

        self.log.info("architect.done", best_model=best_model,
                      drift=strategy.get("drift_detection", {}).get("method", "N/A"))

        return {
            "architect_output": architect_output,
            "agent_outputs": {
                **agent_outputs,
                "ml_architect": architect_output,
            },
        }

    async def _llm_strategy(self, arch_context: str) -> dict[str, Any]:
        from langchain_ollama import ChatOllama
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = ChatOllama(
            model=self.model,
            base_url=self.settings.ollama.base_url,
            temperature=0,
            timeout=self.settings.ollama.request_timeout,
        )

        response = await llm.ainvoke([
            SystemMessage(content=_ARCHITECT_SYSTEM_PROMPT),
            HumanMessage(content=arch_context),
        ])

        raw = re.sub(r"<think>.*?</think>", "", response.content.strip(), flags=re.DOTALL).strip()
        raw = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
        import re as _re
        match = _re.search(r"\{.*\}", raw, _re.DOTALL)
        if match:
            raw = match.group(0).strip()
        return json.loads(raw)


# ---------------------------------------------------------------------------
# Deterministic diagram builders
# ---------------------------------------------------------------------------

def _build_deployment_diagram(
    best_model: str,
    task_type: str,
    n_features: int,
) -> str:
    """Build a Mermaid flowchart for the deployment pipeline."""
    model_label = best_model.replace("_", " ").title()
    return f"""flowchart TD
    A[Raw Data Input] --> B[Data Validation]
    B --> C[Feature Engineering Pipeline]
    C --> D[{model_label} Model]
    D --> E{{Prediction}}
    E --> F[Response: {'Class + Probability' if task_type == 'classification' else 'Regression Value'}]

    subgraph Preprocessing [{n_features} features]
      C
    end

    subgraph Monitoring
      G[Prediction Logger] --> H[Drift Detector]
      H -->|Drift Detected| I[Retraining Trigger]
      I --> J[Model Registry]
    end

    D --> G
    J -->|New Model| D"""


def _build_serving_diagram(best_model: str, task_type: str) -> str:
    """Build a Mermaid flowchart for the serving architecture."""
    model_label = best_model.replace("_", " ").title()
    return f"""flowchart LR
    Client -->|HTTP POST /predict| API[REST API\nFastAPI / Flask]
    API --> Val[Input Validator]
    Val --> FE[Feature Transform\nSaved Pipeline]
    FE --> Mdl[{model_label}]
    Mdl --> Out[Prediction Output]
    Out --> API
    API --> Client

    API --> Log[Prediction Store\nSQLite / Postgres]
    Log --> Mon[Monitoring\nDashboard]

    subgraph Offline
      Retrain[Retraining Job] --> Reg[Model Registry]
      Reg -->|Champion Model| Mdl
    end"""


def _build_arch_context(
    task_type: str,
    user_question: str,
    best_model: str,
    best_metrics: dict,
    n_features: int,
    safe_cols: list,
    profile: dict,
    leakage: dict,
) -> str:
    metric_str = ", ".join(
        f"{k}={v:.4f}" for k, v in best_metrics.items()
        if isinstance(v, (int, float)) and v is not None
    )
    return (
        f"Task: {task_type}\n"
        f"Business objective: {user_question or 'predict target variable'}\n"
        f"Best model: {best_model}\n"
        f"Performance: {metric_str or 'N/A'}\n"
        f"Features in production pipeline: {n_features}\n"
        f"Dataset size: {profile.get('fingerprint', {}).get('n_rows', 'unknown')} rows\n"
        f"Class imbalance: {profile.get('fingerprint', {}).get('class_imbalance', 0):.2f}\n"
        f"Leakage risk level: {leakage.get('risk_level', 'unknown')}\n"
        f"Leakage risk score: {leakage.get('risk_score', 0):.2f}\n"
        f"Feature sample: {safe_cols[:8]}\n"
    )


def _template_strategy(
    task_type: str,
    best_model: str,
    n_features: int,
) -> dict[str, Any]:
    """Deterministic fallback strategy when LLM is unavailable."""
    is_clf = task_type == "classification"
    return {
        "serving_notes": (
            f"Deploy {best_model} as a REST API endpoint. "
            f"Serve predictions with {n_features}-feature input vector. "
            f"Use the saved sklearn pipeline for preprocessing."
        ),
        "monitoring_strategy": {
            "latency_budget_ms": 200,
            "key_metrics": (
                ["prediction_rate", "positive_rate", "null_rate"]
                if is_clf else
                ["prediction_rate", "mean_prediction", "prediction_std"]
            ),
            "alerting_thresholds": {
                "null_rate": "> 5%",
                "latency_p99_ms": "> 500ms",
                "error_rate": "> 1%",
            },
            "dashboard_panels": [
                "Prediction volume over time",
                "Feature drift by column",
                "Model performance on labelled samples",
            ],
        },
        "drift_detection": {
            "method": "PSI",
            "features_to_monitor": [],
            "check_frequency": "daily",
            "drift_threshold": 0.2,
            "action_on_drift": "Alert on-call engineer and schedule retraining.",
        },
        "retraining_strategy": {
            "trigger": "drift",
            "frequency": "Monthly or on significant drift detection",
            "min_new_samples": 500,
            "validation_approach": "champion-challenger",
        },
        "risks": [
            "Feature distribution shift in production data.",
            "Class imbalance may worsen over time for rare events.",
            "Pipeline version mismatch between training and serving.",
        ],
    }
