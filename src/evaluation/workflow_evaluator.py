"""
src/evaluation/workflow_evaluator.py
--------------------------------------
WorkflowEvaluator — pipeline-level pass/fail assertions.

Validates the complete WorkflowState after a run finishes.
Returns a structured report of what passed, failed, and was skipped.

Use cases:
  - CI/CD gate: fail the build if critical assertions fail
  - Quality baseline: track pipeline health across releases
  - Debug aid: pinpoint exactly which phase degraded

All checks are deterministic — no LLM, no randomness.

Public API
----------
  evaluate_workflow(state, settings) -> WorkflowEvalReport
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class WorkflowCheck:
    name:        str
    passed:      bool
    severity:    str      # "critical" | "warning" | "info"
    message:     str
    actual:      Any = None
    expected:    Any = None


@dataclass
class WorkflowEvalReport:
    passed:           bool
    n_checks:         int
    n_passed:         int
    n_failed:         int
    n_critical_failed: int
    checks:           list[WorkflowCheck] = field(default_factory=list)
    summary:          str = ""

    @property
    def failed_checks(self) -> list[WorkflowCheck]:
        return [c for c in self.checks if not c.passed]

    @property
    def critical_failures(self) -> list[WorkflowCheck]:
        return [c for c in self.checks if not c.passed and c.severity == "critical"]


def evaluate_workflow(
    state:    dict[str, Any],
    settings: Any,
) -> WorkflowEvalReport:
    """
    Run all pipeline assertions against a completed WorkflowState.
    Returns a WorkflowEvalReport with per-check results.
    """
    checks: list[WorkflowCheck] = []

    completed = state.get("completed_steps", [])

    # ── Phase completeness checks ─────────────────────────────────────────────
    checks.append(_check_step("validate",        completed, "critical"))
    checks.append(_check_step("profile",         completed, "critical"))
    checks.append(_check_step("eda",             completed, "warning"))
    checks.append(_check_step("feature_eng",     completed, "critical"))
    checks.append(_check_step("leakage",         completed, "critical"))
    checks.append(_check_step("experimentation", completed, "critical"))
    checks.append(_check_step("evaluation",      completed, "critical"))
    checks.append(_check_step("reviewer",        completed, "warning"))
    checks.append(_check_step("architect",       completed, "warning"))
    checks.append(_check_step("learning",        completed, "warning"))
    checks.append(_check_step("report_gen",      completed, "info"))

    # ── Experiment results ────────────────────────────────────────────────────
    exp_results = state.get("experiment_results", [])
    checks.append(WorkflowCheck(
        name="experiment_results_non_empty",
        passed=len(exp_results) >= 1,
        severity="critical",
        message=(
            f"At least 1 model must be trained. Got: {len(exp_results)}"
            if len(exp_results) < 1 else
            f"{len(exp_results)} model(s) trained."
        ),
        actual=len(exp_results), expected=">=1",
    ))

    # ── Evaluation summary ────────────────────────────────────────────────────
    eval_s = state.get("evaluation_summary", {})
    best   = eval_s.get("best_model", "")
    checks.append(WorkflowCheck(
        name="best_model_identified",
        passed=bool(best) and best != "none",
        severity="critical",
        message=f"Best model: '{best}'" if best else "No best model identified.",
        actual=best, expected="non-empty string",
    ))

    primary_metric = eval_s.get("primary_metric", "")
    best_metrics   = eval_s.get("best_metrics", {})
    best_score     = float(best_metrics.get(primary_metric, 0.0) or 0.0)
    min_score      = (
        settings.evaluation.underperformance_threshold.classification_f1
        if state.get("task_type") == "classification"
        else settings.evaluation.underperformance_threshold.regression_r2
    )
    checks.append(WorkflowCheck(
        name="model_performance_above_random",
        passed=best_score > 0.0,
        severity="warning",
        message=(
            f"{primary_metric} = {best_score:.4f} (threshold: {min_score})"
            if best_score > 0 else "Primary metric is 0 — model may not have trained."
        ),
        actual=best_score, expected=f">{min_score}",
    ))

    # ── Leakage report ────────────────────────────────────────────────────────
    leakage = state.get("leakage_report", {})
    leak_score = float(leakage.get("risk_score", 0.0))
    checks.append(WorkflowCheck(
        name="leakage_risk_acceptable",
        passed=leak_score < 0.75,
        severity="warning",
        message=(
            f"Leakage risk: {leak_score:.2f} — flagged features: "
            f"{leakage.get('combined_flagged', [])}"
            if leak_score >= 0.75 else
            f"Leakage risk acceptable: {leak_score:.2f}"
        ),
        actual=leak_score, expected="<0.75",
    ))

    # ── Reviewer output ───────────────────────────────────────────────────────
    rev_out = state.get("reviewer_output", {})
    verdict = rev_out.get("overall_verdict", "")
    checks.append(WorkflowCheck(
        name="reviewer_not_rejected",
        passed=verdict != "reject",
        severity="warning",
        message=f"Reviewer verdict: '{verdict}'",
        actual=verdict, expected="approve or approve_with_conditions",
    ))

    # ── Experience score ──────────────────────────────────────────────────────
    exp_score = float(state.get("experience_score", 0.0) or 0.0)
    min_exp   = float(settings.memory.min_experience_score)
    checks.append(WorkflowCheck(
        name="experience_score_above_minimum",
        passed=exp_score >= min_exp,
        severity="info",
        message=f"Experience score: {exp_score:.3f} (min: {min_exp})",
        actual=exp_score, expected=f">={min_exp}",
    ))

    # ── Reports generated ─────────────────────────────────────────────────────
    report_out = (state.get("agent_outputs") or {}).get("report_generation", {})
    n_reports  = report_out.get("n_reports", 0)
    checks.append(WorkflowCheck(
        name="reports_generated",
        passed=n_reports >= 5,
        severity="warning",
        message=f"{n_reports} report(s) generated.",
        actual=n_reports, expected=">=5",
    ))

    # ── No critical errors in state ───────────────────────────────────────────
    errors = state.get("errors", [])
    checks.append(WorkflowCheck(
        name="no_critical_errors",
        passed=len(errors) == 0,
        severity="critical",
        message=(
            f"Critical errors: {errors[:3]}" if errors
            else "No critical errors."
        ),
        actual=len(errors), expected="0",
    ))

    # ── Aggregate ─────────────────────────────────────────────────────────────
    n_passed          = sum(1 for c in checks if c.passed)
    n_failed          = len(checks) - n_passed
    n_crit_failed     = sum(1 for c in checks if not c.passed and c.severity == "critical")
    overall_passed    = n_crit_failed == 0

    summary = (
        f"{'PASS' if overall_passed else 'FAIL'}: "
        f"{n_passed}/{len(checks)} checks passed. "
        f"{n_crit_failed} critical failure(s)."
    )

    return WorkflowEvalReport(
        passed=overall_passed,
        n_checks=len(checks),
        n_passed=n_passed,
        n_failed=n_failed,
        n_critical_failed=n_crit_failed,
        checks=checks,
        summary=summary,
    )


def _check_step(step: str, completed: list[str], severity: str) -> WorkflowCheck:
    present = step in completed
    return WorkflowCheck(
        name=f"step_{step}_completed",
        passed=present,
        severity=severity,
        message=f"Step '{step}' completed." if present else f"Step '{step}' did not complete.",
        actual=present, expected=True,
    )
