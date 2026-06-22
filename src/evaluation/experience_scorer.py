"""
src/evaluation/experience_scorer.py
-------------------------------------
ExperienceScorer — deterministic 0.0-1.0 quality score for a completed run.

Formula (all weights from config.experience_scoring):
  score = (
      task_completion   * completion_rate +
      best_model_metric * normalised_primary_score +
      leakage_clean     * (1 - leakage_risk_score) +
      reviewer_accept   * reviewer_acceptance +
      latency_penalty   * latency_factor          # negative weight
  )
  score = clamp(score, 0.0, 1.0)

No LLM. No randomness. Given the same inputs always returns the same score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ExperienceScore:
    total:              float   # 0.0 – 1.0
    task_completion:    float
    model_metric:       float
    leakage_clean:      float
    reviewer_accept:    float
    latency_factor:     float
    breakdown:          dict[str, float]


def compute_experience_score(
    completed_steps:      list[str],
    expected_steps:       list[str],
    primary_metric_value: float,
    task_type:            str,
    leakage_risk_score:   float,
    reviewer_accepted:    bool,
    total_latency_s:      float,
    weights:              Any,        # ExperienceScoringWeights from config
    max_acceptable_latency_s: float = 600.0,
) -> ExperienceScore:
    """
    Compute a deterministic experience quality score.

    Parameters
    ----------
    completed_steps          Steps that ran successfully.
    expected_steps           Steps that were planned.
    primary_metric_value     Best model's primary metric (f1_weighted or r2).
    task_type                'classification' | 'regression'.
    leakage_risk_score       0.0 (clean) – 1.0 (critical leakage).
    reviewer_accepted        True if reviewer verdict was approve/approve_with_conditions.
    total_latency_s          Wall-clock seconds for the entire workflow.
    weights                  ExperienceScoringWeights Pydantic model.
    max_acceptable_latency_s Latency above this = full latency penalty.
    """
    # 1. Task completion rate
    n_expected  = len(expected_steps) or 1
    n_completed = sum(1 for s in expected_steps if s in completed_steps)
    completion  = n_completed / n_expected

    # 2. Normalised primary metric
    #    Classification: f1_weighted in [0,1] — use directly
    #    Regression: r2 can be negative — clamp to [0,1]
    model_metric = max(0.0, min(float(primary_metric_value or 0.0), 1.0))

    # 3. Leakage cleanliness (inverted risk)
    leakage_clean = max(0.0, 1.0 - float(leakage_risk_score or 0.0))

    # 4. Reviewer acceptance (binary)
    reviewer = 1.0 if reviewer_accepted else 0.0

    # 5. Latency factor (lower latency = less penalty)
    latency_ratio  = min(total_latency_s / max_acceptable_latency_s, 1.0)
    latency_factor = latency_ratio   # 0.0 = fast, 1.0 = too slow

    # 6. Weighted sum
    w = weights
    raw = (
        w.task_completion   * completion   +
        w.best_model_metric * model_metric +
        w.leakage_clean     * leakage_clean +
        w.reviewer_accept   * reviewer +
        abs(w.latency_penalty) * latency_factor * (-1)   # always subtract
    )

    total = round(max(0.0, min(raw, 1.0)), 4)

    return ExperienceScore(
        total=total,
        task_completion=round(completion,    4),
        model_metric=   round(model_metric,  4),
        leakage_clean=  round(leakage_clean, 4),
        reviewer_accept=round(reviewer,      4),
        latency_factor= round(latency_factor,4),
        breakdown={
            "task_completion_contrib":  round(w.task_completion   * completion,    4),
            "model_metric_contrib":     round(w.best_model_metric * model_metric,  4),
            "leakage_clean_contrib":    round(w.leakage_clean     * leakage_clean, 4),
            "reviewer_accept_contrib":  round(w.reviewer_accept   * reviewer,      4),
            "latency_penalty_contrib":  round(abs(w.latency_penalty) * latency_factor * -1, 4),
        },
    )
