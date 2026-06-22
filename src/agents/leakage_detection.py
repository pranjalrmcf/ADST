"""
src/agents/leakage_detection.py
--------------------------------
LeakageDetectionAgent -- Execution Phase, Step 1.

Three-layer detection pipeline (determinism-first):

  Layer 1: Rule-based  (src/ml/leakage.RuleBasedDetector)
           - 7 deterministic rules: id pattern, datetime pattern,
             high target correlation, near-zero variance, unique identifier,
             post-event name, future variable.
           - Zero ML cost. Always runs first.

  Layer 2: Statistical (src/ml/leakage.StatisticalDetector)
           - Normalised mutual information threshold
           - Single-feature AUC threshold (classification only)
           - Applied only to columns NOT already flagged by Layer 1
             (when config.leakage.llm_reasoning.only_on_flagged = true)

  Layer 3: LLM reasoning (deepseek-r1:14b via ChatOllama)
           - Called ONLY for columns flagged by Layer 1 or 2 (not all cols)
           - Asks: "Is this column a genuine data leakage risk given the
             business context?"
           - Structured output: {column, verdict, confidence, reasoning}
           - LLM can CLEAR a flag (false positive) or CONFIRM it
           - Results merged into final LeakageScanResult

Outputs:
  - LeakageReport persisted to SQLite (leakage_reports table)
  - Recommendation record persisted (recommendations table)
  - safe_features updated: all feature cols minus combined_flagged
  - leakage_report surfaced into WorkflowState

State keys consumed:  dataset_path, target_column, task_type,
                      dataset_profile, safe_features, analysis_id
State keys produced:  leakage_report (dict),
                      safe_features (list[str] — filtered),
                      agent_outputs["leakage_detection"]
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger
from src.core.types import LeakageReport
from src.ml.leakage import (
    RuleBasedDetector,
    StatisticalDetector,
    combine_results,
    risk_level_from_score,
)

log = get_logger("leakage_detection")

# LLM confidence below this means we treat the LLM as "unsure" — flag remains
_LLM_CONFIDENCE_THRESHOLD = 0.70

# System prompt for deepseek-r1:14b reasoning layer
_LEAKAGE_SYSTEM_PROMPT = """You are a senior data scientist specializing in
detecting data leakage in machine learning datasets.

Given a feature column name, some sample values, its statistics, and the
business context, determine whether this column represents a genuine data
leakage risk.

Leakage means the column contains information that would not be available
at the time a prediction must be made in production — either because it
is derived from the target, recorded after the event, or is a proxy for
the target.

Respond ONLY with a valid JSON object in this exact format:
{
  "verdict": "leak" | "safe" | "uncertain",
  "confidence": <float 0.0-1.0>,
  "reasoning": "<one concise sentence>"
}

Do not include any other text, markdown, or explanation outside the JSON."""


class LeakageDetectionAgent(BaseAgent):
    name = "leakage_detection"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        dataset_path  = context["dataset_path"]
        target_col    = context["target_column"]
        task_type     = context.get("task_type", "classification")
        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))
        profile       = context.get("dataset_profile", {})
        # safe_features from FE agent (all feature cols minus dropped ones)
        incoming_safe = context.get("safe_features", [])

        self.log.info("leakage.start", target=target_col, task=task_type,
                      n_candidates=len(incoming_safe))

        # ── Load dataset ───────────────────────────────────────────────────────
        raw = await self.call_tool("file", "read_dataset", path=dataset_path)
        df  = pd.DataFrame(raw["records"])
        df  = _restore_dtypes(df)
        df  = df.dropna(subset=[target_col]).reset_index(drop=True)

        # Work only on safe_features (already cleaned by FE)
        feature_cols = [c for c in incoming_safe if c in df.columns]

        # ── Layer 1: Rule-based ────────────────────────────────────────────────
        rule_result = None
        if self.settings.leakage.rule_based.enabled:
            detector    = RuleBasedDetector(self.settings.leakage.rule_based)
            rule_result = detector.run(df[feature_cols + [target_col]], target_col)
            self.log.info("leakage.layer1_done",
                          flagged=len({f.column for f in rule_result.flagged}))

        # ── Layer 2: Statistical ───────────────────────────────────────────────
        stat_result = None
        if self.settings.leakage.statistical.enabled:
            # Only analyse rule-clean cols to save compute
            candidates = (
                rule_result.clean
                if (rule_result and self.settings.leakage.llm_reasoning.only_on_flagged)
                else feature_cols
            )
            stat_detector = StatisticalDetector(self.settings.leakage.statistical)
            stat_result   = stat_detector.run(
                df[candidates + [target_col]], target_col, task_type,
                candidate_cols=candidates,
            )
            self.log.info("leakage.layer2_done",
                          flagged=len({f.column for f in stat_result.flagged}))

        # Combine layers 1 + 2
        from src.ml.leakage import RuleBasedResult, StatisticalResult
        combined = combine_results(
            rule_result  or RuleBasedResult(flagged=[], clean=feature_cols),
            stat_result  or StatisticalResult(flagged=[], clean=feature_cols,
                                              mutual_info={}, auc_scores={}),
        )

        # ── Layer 3: LLM reasoning (deepseek-r1:14b) ───────────────────────────
        llm_flagged:   list[str] = []
        llm_cleared:   list[str] = []
        llm_reasoning: dict[str, str] = {}

        if self.settings.leakage.llm_reasoning.enabled and combined.combined_flagged:
            llm_flagged, llm_cleared, llm_reasoning = await self._llm_layer(
                df=df,
                flagged_cols=combined.combined_flagged,
                target_col=target_col,
                task_type=task_type,
                user_question=context.get("user_question", ""),
                explanations=combined.explanations,
            )
            self.log.info("leakage.layer3_done",
                          confirmed=len(llm_flagged),
                          cleared=len(llm_cleared))

        # ── Merge LLM results ──────────────────────────────────────────────────
        # LLM-cleared cols are removed from combined_flagged
        final_flagged = [
            c for c in combined.combined_flagged
            if c not in llm_cleared
        ]

        # Merge explanations — LLM reasoning takes priority
        final_explanations = {**combined.explanations}
        for col, reason in llm_reasoning.items():
            final_explanations[col] = reason

        # Recompute risk score after LLM clearing
        n_remaining = len(final_flagged)
        n_original  = max(len(combined.combined_flagged), 1)
        final_risk  = combined.risk_score * (n_remaining / n_original)
        if final_risk > 0 and any(
            combined.explanations.get(c, "").lower().__contains__("definite")
            or "critical" in combined.explanations.get(c, "").lower()
            for c in final_flagged
        ):
            final_risk = min(final_risk + 0.10, 1.0)

        risk_level = risk_level_from_score(final_risk)

        # ── Build recommendation text ──────────────────────────────────────────
        recommendation = _build_recommendation(
            final_flagged, final_explanations, risk_level, llm_cleared
        )

        # ── Build LeakageReport ────────────────────────────────────────────────
        report = LeakageReport(
            risk_score=round(final_risk, 3),
            risk_level=risk_level,
            rule_flagged=combined.rule_flagged,
            stat_flagged=combined.stat_flagged,
            llm_flagged=llm_flagged,
            combined_flagged=final_flagged,
            explanations=final_explanations,
            recommendation=recommendation,
        )

        # ── Update safe_features (remove leakage-flagged cols) ─────────────────
        new_safe_features = [c for c in incoming_safe if c not in final_flagged]

        # ── Persist leakage report to SQLite ───────────────────────────────────
        leakage_id = str(uuid.uuid4())
        await self.call_tool("sqlite", "upsert",
            table="leakage_reports",
            record={
                "id":               leakage_id,
                "analysis_id":      analysis_id,
                "risk_score":       report.risk_score,
                "risk_level":       report.risk_level,
                "flagged_features": final_flagged,
                "explanations":     final_explanations,
                "verdict":          recommendation,
            },
        )

        # Also persist as a recommendation
        await self.call_tool("sqlite", "upsert",
            table="recommendations",
            record={
                "id":           str(uuid.uuid4()),
                "analysis_id":  analysis_id,
                "agent_source": self.name,
                "category":     "leakage",
                "content":      recommendation,
                "priority":     "high" if risk_level in ("high", "critical") else "medium",
            },
        )

        # ── Emit A2A result ────────────────────────────────────────────────────
        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "leakage_detection",
                "success":   True,
                "artifacts": {
                    "risk_score":      report.risk_score,
                    "risk_level":      report.risk_level,
                    "n_flagged":       len(final_flagged),
                    "n_rule_flagged":  len(combined.rule_flagged),
                    "n_stat_flagged":  len(combined.stat_flagged),
                    "n_llm_flagged":   len(llm_flagged),
                    "n_llm_cleared":   len(llm_cleared),
                    "n_safe":          len(new_safe_features),
                },
                "reasoning": (
                    f"Leakage scan: {len(final_flagged)} features flagged "
                    f"(rule={len(combined.rule_flagged)}, "
                    f"stat={len(combined.stat_flagged)}, "
                    f"llm_confirmed={len(llm_flagged)}, "
                    f"llm_cleared={len(llm_cleared)}). "
                    f"Risk: {risk_level} ({report.risk_score:.2f}). "
                    f"{len(new_safe_features)} safe features remain."
                ),
                "warnings": (
                    [f"HIGH leakage risk ({report.risk_score:.2f}): {', '.join(final_flagged[:5])}"]
                    if risk_level in ("high", "critical") else []
                ),
            },
        )

        self.log.info(
            "leakage.done",
            risk=report.risk_level,
            score=report.risk_score,
            flagged=len(final_flagged),
            safe=len(new_safe_features),
        )

        leakage_dict = asdict(report)

        return {
            "leakage_report":   leakage_dict,
            "safe_features":    new_safe_features,
            "agent_outputs": {
                **context.get("agent_outputs", {}),
                "leakage_detection": {
                    "leakage_report_id": leakage_id,
                    "risk_score":        report.risk_score,
                    "risk_level":        report.risk_level,
                    "rule_flagged":      combined.rule_flagged,
                    "stat_flagged":      combined.stat_flagged,
                    "llm_flagged":       llm_flagged,
                    "llm_cleared":       llm_cleared,
                    "final_flagged":     final_flagged,
                    "safe_features":     new_safe_features,
                    "recommendation":    recommendation,
                },
            },
        }

    # ── Layer 3: LLM reasoning ────────────────────────────────────────────────

    async def _llm_layer(
        self,
        df: pd.DataFrame,
        flagged_cols: list[str],
        target_col: str,
        task_type: str,
        user_question: str,
        explanations: dict[str, str],
    ) -> tuple[list[str], list[str], dict[str, str]]:
        """
        Ask deepseek-r1:14b to reason about each flagged column.

        Returns:
          llm_confirmed : cols the LLM agreed are leakage
          llm_cleared   : cols the LLM determined are NOT leakage
          llm_reasoning : col -> one-sentence explanation from LLM
        """
        from langchain_ollama import ChatOllama
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = ChatOllama(
            model=self.model,
            base_url=self.settings.ollama.base_url,
            temperature=0,
            timeout=self.settings.ollama.request_timeout,
            # Note: format="json" omitted — deepseek-r1 ignores it and returns
            # empty content when forced. We extract JSON from free text instead.
        )

        confirmed: list[str] = []
        cleared:   list[str] = []
        reasoning: dict[str, str] = {}

        for col in flagged_cols:
            if col not in df.columns:
                continue

            # Build per-column context for the LLM
            series = df[col].dropna()
            sample = series.head(5).tolist()
            n_uniq = int(series.nunique())
            prior_rule_reason = explanations.get(col, "flagged by automated detector")

            user_msg = (
                f"Business context: {user_question or 'predict target variable'}\n"
                f"Task type: {task_type}\n"
                f"Target column: {target_col}\n\n"
                f"Column under review: '{col}'\n"
                f"Sample values: {sample}\n"
                f"Unique values: {n_uniq}\n"
                f"Automated detector flagged it because: {prior_rule_reason}\n\n"
                f"Is '{col}' a genuine data leakage risk?"
            )

            try:
                response = await llm.ainvoke([
                    SystemMessage(content=_LEAKAGE_SYSTEM_PROMPT),
                    HumanMessage(content=user_msg),
                ])
                raw_text = response.content.strip()

                # Strip any <think>...</think> blocks from deepseek-r1
                raw_text = _strip_think_tags(raw_text)

                # DEBUG — remove after fixing
                import sys
                print(f"\nDEBUG col={col} raw_text={repr(raw_text[:300])}", file=sys.stderr, flush=True)

                parsed   = json.loads(raw_text)
                verdict     = parsed.get("verdict", "uncertain").lower()
                confidence  = float(parsed.get("confidence", 0.5))
                llm_reason  = parsed.get("reasoning", "LLM assessment.")

                reasoning[col] = f"[LLM] {llm_reason}"

                if verdict == "leak" and confidence >= _LLM_CONFIDENCE_THRESHOLD:
                    confirmed.append(col)
                elif verdict == "safe" and confidence >= _LLM_CONFIDENCE_THRESHOLD:
                    cleared.append(col)
                # else: "uncertain" or low confidence → keep the automated flag

                self.log.debug("leakage.llm_verdict",
                               col=col, verdict=verdict,
                               confidence=confidence)

            except Exception as exc:
                self.log.warning("leakage.llm_failed",
                                 col=col, error=str(exc)[:120])
                # On failure: keep automated flag, record failure
                reasoning[col] = f"[LLM unavailable] {explanations.get(col, '')}"

        return confirmed, cleared, reasoning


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
def _build_recommendation(
    flagged: list[str],
    explanations: dict[str, str],
    risk_level: str,
    cleared: list[str],
) -> str:
    if not flagged:
        cleared_note = (
            f" (LLM cleared {len(cleared)} automated flags as false positives)"
            if cleared else ""
        )
        return f"No leakage detected. All features are safe to use.{cleared_note}"

    parts = [
        f"Leakage risk level: {risk_level.upper()}.",
        f"Drop or investigate these {len(flagged)} feature(s) before training:",
    ]
    for col in flagged[:10]:
        reason = explanations.get(col, "see leakage report")
        parts.append(f"  - {col}: {reason[:120]}")
    if len(flagged) > 10:
        parts.append(f"  ... and {len(flagged) - 10} more (see full report).")
    if cleared:
        parts.append(
            f"\nNote: {len(cleared)} automated flag(s) were cleared by LLM review "
            f"as likely false positives: {', '.join(cleared[:5])}"
        )
    return "\n".join(parts)


def _restore_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() / max(len(df), 1) > 0.95:
            df[col] = converted
    return df
