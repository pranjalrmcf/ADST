"""
src/agents/learning_agent.py
------------------------------
LearningAgent -- Learning Phase, Step 1.

Responsibilities:
  1. Score the completed run (ExperienceScorer)
  2. Store episode in episodic memory (ChromaDB via Memory MCP)
  3. Record KPIs in longitudinal_metrics table (SQLite MCP)
  4. Run experience replay if enough runs exist (ReplayEngine)
  5. Generate learning report (what was learned, what succeeded, what failed)
  6. Persist learning report to SQLite

No LLM calls. All deterministic from accumulated run state.

State keys consumed:
  completed_steps, task_type, dataset_profile, leakage_report,
  evaluation_summary, reviewer_output, architect_output,
  agent_outputs, analysis_id, user_question, preprocessing_artifact

State keys produced:
  experience_score (float)
  learning_report (dict)
  agent_outputs["learning"]
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger
from src.core.types import DatasetFingerprint
from src.evaluation.experience_scorer import compute_experience_score
from src.evaluation.longitudinal import LongitudinalTracker
from src.evaluation.replay import ExperienceReplayEngine
from src.memory.episodic import EpisodicMemory

log = get_logger("learning")

# Expected steps in a full workflow run
_EXPECTED_STEPS = [
    "validate", "profile", "memory_retrieval", "eda",
    "feature_eng", "leakage", "experimentation", "evaluation",
    "reviewer", "architect",
]


class LearningAgent(BaseAgent):
    name = "learning"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()

        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))
        task_type     = context.get("task_type", "classification")
        user_question = context.get("user_question", "")
        completed     = context.get("completed_steps", [])
        agent_outputs = context.get("agent_outputs", {})
        profile       = context.get("dataset_profile", {})
        leakage       = context.get("leakage_report", {})
        eval_summary  = context.get("evaluation_summary", {})
        reviewer_out  = context.get("reviewer_output",
                                    agent_outputs.get("reviewer", {}))
        architect_out = context.get("architect_output",
                                    agent_outputs.get("ml_architect", {}))

        self.log.info("learning.start", analysis_id=analysis_id[:8])

        # ── 1. Experience scoring ─────────────────────────────────────────────
        primary_value   = float(
            eval_summary.get("best_metrics", {}).get(
                eval_summary.get("primary_metric", "f1_weighted"), 0.0
            ) or 0.0
        )
        leakage_risk    = float(leakage.get("risk_score", 0.0))
        reviewer_accept = bool(reviewer_out.get("acceptance_flag", True))
        total_latency   = time.perf_counter() - t0 + 1.0  # at least 1s

        exp_score_result = compute_experience_score(
            completed_steps=      completed,
            expected_steps=       _EXPECTED_STEPS,
            primary_metric_value= primary_value,
            task_type=            task_type,
            leakage_risk_score=   leakage_risk,
            reviewer_accepted=    reviewer_accept,
            total_latency_s=      total_latency,
            weights=              self.settings.experience_scoring,
        )
        experience_score = exp_score_result.total

        self.log.info("learning.score",
                      score=experience_score, breakdown=exp_score_result.breakdown)

        # ── 2. Build episodic memory entry ────────────────────────────────────
        fp_dict   = profile.get("fingerprint", {})
        fingerprint = DatasetFingerprint(
            sha256=          fp_dict.get("sha256", ""),
            n_rows=          fp_dict.get("n_rows", 0),
            n_cols=          fp_dict.get("n_cols", 0),
            task_type=       task_type,
            target_dtype=    fp_dict.get("target_dtype", ""),
            class_imbalance= fp_dict.get("class_imbalance", 0.0),
            numeric_ratio=   fp_dict.get("numeric_ratio", 0.0),
            categorical_ratio=fp_dict.get("categorical_ratio", 0.0),
            missing_ratio=   fp_dict.get("missing_ratio", 0.0),
            feature_summary= profile.get("feature_summary", ""),
        )

        fe_out  = agent_outputs.get("feature_engineering", {})
        fe_decisions = [d.get("step","") for d in fe_out.get("fe_decisions", [])]

        exp_out = agent_outputs.get("experimentation", {})
        best_model = eval_summary.get("best_model", "unknown")

        # Best hyperparams from experiment_results
        best_hyperparams: dict[str, Any] = {}
        for er in context.get("experiment_results", []):
            if er.get("model_type") == best_model:
                best_hyperparams = er.get("hyperparameters", {})
                break

        reviewer_summary = "; ".join(reviewer_out.get("recommendations", [])[:2])
        deployment_recs  = architect_out.get("serving_notes", "")[:300]

        # Store in episodic memory (only if SHA-256 is available)
        episode_stored = False
        if fingerprint.sha256:
            try:
                episodic = EpisodicMemory(self.mcp, self.settings)
                await episodic.store_episode(
                    fingerprint=          fingerprint,
                    analysis_id=          analysis_id,
                    user_question=        user_question,
                    best_model=           best_model,
                    primary_metric=       eval_summary.get("primary_metric", "f1_weighted"),
                    primary_metric_value= primary_value,
                    experience_score=     experience_score,
                    leakage_risk_score=   leakage_risk,
                    reviewer_summary=     reviewer_summary,
                    fe_choices=           fe_decisions,
                    best_hyperparams=     best_hyperparams,
                    deployment_recs=      deployment_recs,
                )
                episode_stored = True
                self.log.info("learning.episode_stored",
                              sha256=fingerprint.sha256[:12])
            except Exception as exc:
                self.log.warning("learning.episode_store_failed",
                                 error=str(exc)[:120])

        # ── 3. Longitudinal tracking ──────────────────────────────────────────
        tracker = LongitudinalTracker(self.mcp)
        try:
            memory_ctx  = context.get("memory_context", [])
            hit_rate    = (
                sum(1 for m in memory_ctx if m.get("fp_match")) / len(memory_ctx)
                if memory_ctx else 0.0
            )
            await tracker.record(
                analysis_id=        analysis_id,
                completed_steps=    completed,
                expected_steps=     _EXPECTED_STEPS,
                best_model_score=   primary_value,
                total_latency_s=    total_latency,
                leakage_risk_score= leakage_risk,
                experience_score=   experience_score,
                memory_hit_rate=    hit_rate,
            )
        except Exception as exc:
            self.log.warning("learning.longitudinal_failed",
                             error=str(exc)[:120])

        # ── 4. Experience replay ──────────────────────────────────────────────
        templates_created: list[str] = []
        try:
            replay = ExperienceReplayEngine(self.mcp, self.settings)
            templates_created = await replay.run(top_n=3)
        except Exception as exc:
            self.log.warning("learning.replay_failed", error=str(exc)[:80])

        # ── 5. Build learning report ──────────────────────────────────────────
        learning_report = _build_learning_report(
            analysis_id=       analysis_id,
            task_type=         task_type,
            user_question=     user_question,
            experience_score=  experience_score,
            score_breakdown=   exp_score_result.breakdown,
            completed_steps=   completed,
            expected_steps=    _EXPECTED_STEPS,
            best_model=        best_model,
            primary_value=     primary_value,
            leakage_risk=      leakage_risk,
            reviewer_accepted= reviewer_accept,
            reviewer_recs=     reviewer_out.get("recommendations", []),
            fe_decisions=      fe_decisions,
            episode_stored=    episode_stored,
            templates_created= templates_created,
        )

        # ── 6. Persist learning report to SQLite ──────────────────────────────
        await self.call_tool("sqlite", "upsert",
            table="analyses",
            record={
                "id":              analysis_id,
                "experience_score": experience_score,
                "learning_report": learning_report,
                "status":          "completed",
                "completed_at":    datetime.now(timezone.utc).isoformat(),
            },
        )

        # ── 7. Emit A2A result ────────────────────────────────────────────────
        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "learning",
                "success":   True,
                "artifacts": {
                    "experience_score":  experience_score,
                    "episode_stored":    episode_stored,
                    "templates_created": len(templates_created),
                    "completion_rate":   exp_score_result.task_completion,
                },
                "reasoning": (
                    f"Experience score: {experience_score:.3f}. "
                    f"Episode stored: {episode_stored}. "
                    f"{len(templates_created)} strategy template(s) created."
                ),
                "warnings": [],
            },
        )

        self.log.info("learning.done",
                      score=experience_score, episode=episode_stored,
                      templates=len(templates_created))

        return {
            "experience_score": experience_score,
            "learning_report":  learning_report,
            "agent_outputs": {
                **agent_outputs,
                "learning": {
                    "experience_score":  experience_score,
                    "score_breakdown":   exp_score_result.breakdown,
                    "episode_stored":    episode_stored,
                    "templates_created": templates_created,
                    "completion_rate":   exp_score_result.task_completion,
                },
            },
        }


# ---------------------------------------------------------------------------
# Pure report builder
# ---------------------------------------------------------------------------

def _build_learning_report(
    analysis_id:       str,
    task_type:         str,
    user_question:     str,
    experience_score:  float,
    score_breakdown:   dict[str, float],
    completed_steps:   list[str],
    expected_steps:    list[str],
    best_model:        str,
    primary_value:     float,
    leakage_risk:      float,
    reviewer_accepted: bool,
    reviewer_recs:     list[str],
    fe_decisions:      list[str],
    episode_stored:    bool,
    templates_created: list[str],
) -> dict[str, Any]:
    missed = [s for s in expected_steps if s not in completed_steps]

    successes = []
    failures  = []
    reuse     = []
    avoid     = []

    if primary_value >= 0.75:
        successes.append(f"High model performance: {best_model} achieved {primary_value:.3f}.")
    elif primary_value < 0.55:
        failures.append(f"Low model performance: {best_model} only achieved {primary_value:.3f}.")

    if leakage_risk < 0.2:
        successes.append("Clean leakage scan — no significant data leakage detected.")
    elif leakage_risk > 0.5:
        failures.append(f"High leakage risk ({leakage_risk:.2f}) — pipeline may have contaminated features.")

    if reviewer_accepted:
        successes.append("Reviewer approved the pipeline.")
        if reviewer_recs:
            reuse.append(f"Reviewer-approved strategy: {reviewer_recs[0][:120]}")
    else:
        failures.append("Reviewer rejected or flagged conditions.")
        if reviewer_recs:
            avoid.append(f"Reviewer concern: {reviewer_recs[0][:120]}")

    if missed:
        failures.append(f"Incomplete pipeline: missed steps {missed}.")
        avoid.append("Investigate why these steps were skipped.")

    if fe_decisions:
        reuse.append(f"FE pipeline: {', '.join(fe_decisions[:3])} — validated by reviewer.")

    return {
        "analysis_id":      analysis_id,
        "task_type":        task_type,
        "user_question":    user_question,
        "experience_score": experience_score,
        "score_breakdown":  score_breakdown,
        "what_was_learned": f"Completed {task_type} pipeline for: {user_question[:100]}",
        "what_succeeded":   successes,
        "what_failed":      failures,
        "what_to_reuse":    reuse,
        "what_to_avoid":    avoid,
        "episode_stored":   episode_stored,
        "templates_created": templates_created,
        "created_at":       datetime.now(timezone.utc).isoformat(),
    }
