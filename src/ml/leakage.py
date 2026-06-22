"""
src/ml/leakage.py
-----------------
Rule-based and statistical leakage detectors.
(Layer 3 — LLM reasoning — lives in the LeakageDetectionAgent, Phase 4.)

Architecture: determinism-first.
  Layer 1 (Rule-based)  : O(n_cols) pure pandas/regex — zero ML cost.
  Layer 2 (Statistical) : sklearn mutual_info + single-feature AUC.
    Applied ONLY to columns that survived Layer 1 (not already flagged),
    or configured to run on all columns.
  Layer 3 (LLM)         : called by the agent, not this module.

Public API
----------
  run_rule_based(df, target, config)   -> RuleBasedResult
  run_statistical(df, target, config, task_type) -> StatisticalResult
  combine_results(rule, stat)          -> LeakageScanResult
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import LabelEncoder

from src.core.logging import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ColumnFlag:
    column:      str
    detector:    str          # "rule" | "statistical"
    rule_name:   str          # e.g. "id_pattern", "near_zero_variance"
    score:       float        # severity 0.0–1.0 (1.0 = definite leak)
    explanation: str


@dataclass
class RuleBasedResult:
    flagged:      list[ColumnFlag]
    clean:        list[str]    # columns that passed all rules
    metadata:     dict[str, Any] = field(default_factory=dict)


@dataclass
class StatisticalResult:
    flagged:      list[ColumnFlag]
    clean:        list[str]
    mutual_info:  dict[str, float]   # col -> MI score
    auc_scores:   dict[str, float]   # col -> single-feature AUC (classification only)
    metadata:     dict[str, Any] = field(default_factory=dict)


@dataclass
class LeakageScanResult:
    """Combined output of rule + statistical layers."""
    risk_score:        float          # 0.0–1.0 weighted aggregate
    rule_flagged:      list[str]
    stat_flagged:      list[str]
    combined_flagged:  list[str]      # union, deduplicated
    explanations:      dict[str, str] # col -> best explanation
    all_flags:         list[ColumnFlag]


# ---------------------------------------------------------------------------
# Layer 1: Rule-based detectors
# ---------------------------------------------------------------------------

class RuleBasedDetector:
    """
    Pure pandas/regex checks — no ML, no randomness.

    Rules implemented:
      1. id_pattern          : column name looks like an ID column
      2. datetime_pattern    : column name looks like a datetime column
      3. high_target_corr    : |pearson correlation| with target > threshold
      4. near_zero_variance  : std / mean < threshold (or constant)
      5. perfect_predictor   : single-feature accuracy = 1.0
      6. post_event_name     : name contains words implying post-event data
      7. future_variable     : name suggests future-dated information
    """

    _POST_EVENT_PATTERNS = re.compile(
        r"(result|outcome|final|actual|realized|post_|_after|status_final)",
        re.IGNORECASE,
    )
    _FUTURE_PATTERNS = re.compile(
        r"(next_|future_|forecast|predicted|projected|upcoming)",
        re.IGNORECASE,
    )

    def __init__(self, config: Any) -> None:
        self.cfg = config   # LeakageRuleSettings

    def run(self, df: pd.DataFrame, target_col: str) -> RuleBasedResult:
        flags: list[ColumnFlag] = []
        feature_cols = [c for c in df.columns if c != target_col]
        target = df[target_col].copy()

        for col in feature_cols:
            col_flags = self._check_column(df[col], col, target, df)
            flags.extend(col_flags)

        flagged_names = list({f.column for f in flags})
        clean = [c for c in feature_cols if c not in flagged_names]

        log.info(
            "leakage.rule_based.done",
            flagged=len(flagged_names),
            clean=len(clean),
        )
        return RuleBasedResult(flagged=flags, clean=clean)

    def _check_column(
        self,
        series: pd.Series,
        col: str,
        target: pd.Series,
        df: pd.DataFrame,
    ) -> list[ColumnFlag]:
        found: list[ColumnFlag] = []
        col_lower = col.lower()

        # Rule 1 — ID pattern
        for pat in self.cfg.id_pattern_cols:
            if pat.lower() in col_lower:
                found.append(ColumnFlag(
                    column=col, detector="rule", rule_name="id_pattern", score=0.9,
                    explanation=f"Column name '{col}' matches ID pattern '{pat}' — likely a row identifier with no predictive value.",
                ))
                break

        # Rule 2 — Datetime pattern
        for pat in self.cfg.datetime_pattern_cols:
            if pat.lower() in col_lower:
                found.append(ColumnFlag(
                    column=col, detector="rule", rule_name="datetime_pattern", score=0.7,
                    explanation=f"Column name '{col}' matches datetime pattern '{pat}' — may introduce temporal leakage.",
                ))
                break

        # Rule 3 — High target correlation (numeric only)
        if pd.api.types.is_numeric_dtype(series) and pd.api.types.is_numeric_dtype(target):
            clean_s = series.fillna(series.median())
            clean_t = target.fillna(target.median())
            if clean_s.std() > 0 and clean_t.std() > 0:
                corr = abs(float(clean_s.corr(clean_t)))
                if corr >= self.cfg.target_correlation_threshold:
                    found.append(ColumnFlag(
                        column=col, detector="rule", rule_name="high_target_correlation",
                        score=min(corr, 1.0),
                        explanation=(
                            f"Column '{col}' has |Pearson correlation| = {corr:.3f} with target "
                            f"(threshold {self.cfg.target_correlation_threshold}) — "
                            "suspiciously high, likely direct target leakage."
                        ),
                    ))

        # Rule 4 — Near-zero variance
        if pd.api.types.is_numeric_dtype(series):
            std  = float(series.std())
            mean = abs(float(series.mean()))
            if std == 0:
                found.append(ColumnFlag(
                    column=col, detector="rule", rule_name="constant_column", score=0.6,
                    explanation=f"Column '{col}' has zero variance (constant) — no predictive value.",
                ))
            elif mean > 0 and (std / mean) < self.cfg.near_zero_variance_threshold:
                found.append(ColumnFlag(
                    column=col, detector="rule", rule_name="near_zero_variance", score=0.4,
                    explanation=(
                        f"Column '{col}' has very low variance (std/mean = {std/mean:.4f}) "
                        "— possible near-constant or quasi-identifier."
                    ),
                ))

        # Rule 5 — Perfect predictor (categorical: single feature gives 100% accuracy)
        if series.dtype == object or pd.api.types.is_bool_dtype(series):
            n_unique = series.nunique()
            n_rows   = len(series)
            if n_unique == n_rows:
                found.append(ColumnFlag(
                    column=col, detector="rule", rule_name="unique_identifier", score=0.95,
                    explanation=(
                        f"Column '{col}' has {n_unique} unique values for {n_rows} rows "
                        "(each row is unique) — this is an identifier, not a feature."
                    ),
                ))

        # Rule 6 — Post-event naming
        if self._POST_EVENT_PATTERNS.search(col):
            found.append(ColumnFlag(
                column=col, detector="rule", rule_name="post_event_name", score=0.75,
                explanation=(
                    f"Column name '{col}' suggests it records a post-event outcome "
                    "— may only be available after the event being predicted."
                ),
            ))

        # Rule 7 — Future variable naming
        if self._FUTURE_PATTERNS.search(col):
            found.append(ColumnFlag(
                column=col, detector="rule", rule_name="future_variable", score=0.80,
                explanation=(
                    f"Column name '{col}' suggests forward-looking data "
                    "— would not be available at prediction time."
                ),
            ))

        return found


# ---------------------------------------------------------------------------
# Layer 2: Statistical detectors
# ---------------------------------------------------------------------------

class StatisticalDetector:
    """
    Mutual information + single-feature AUC detectors.

    Applied to all feature columns (or only rule-clean ones based on config).
    All operations are deterministic given random_state=42.
    """

    def __init__(self, config: Any) -> None:
        self.cfg = config   # LeakageStatSettings

    def run(
        self,
        df: pd.DataFrame,
        target_col: str,
        task_type: str,
        candidate_cols: list[str] | None = None,
    ) -> StatisticalResult:
        """
        Parameters
        ----------
        candidate_cols  If provided, only analyse these columns.
                        Pass rule_result.clean to avoid re-flagging known leaks.
        """
        feature_cols = candidate_cols or [c for c in df.columns if c != target_col]
        target       = df[target_col].copy()

        # Encode target for sklearn
        if task_type == "classification":
            le = LabelEncoder()
            y  = le.fit_transform(target.astype(str))
        else:
            y = target.fillna(target.median()).to_numpy(dtype=float)

        # Build feature matrix (numeric only for MI; fill NaN with median)
        num_cols = [
            c for c in feature_cols
            if pd.api.types.is_numeric_dtype(df[c])
        ]
        if not num_cols:
            log.warning("leakage.stat.no_numeric_features")
            return StatisticalResult(flagged=[], clean=feature_cols,
                                     mutual_info={}, auc_scores={})

        X = df[num_cols].copy()
        for col in num_cols:
            X[col] = X[col].fillna(X[col].median())
        X_arr = X.to_numpy(dtype=float)

        # ── Mutual information ─────────────────────────────────────────────
        mi_func  = (mutual_info_classif if task_type == "classification"
                    else mutual_info_regression)
        mi_scores = mi_func(X_arr, y, random_state=42)
        mi_dict   = {col: float(score) for col, score in zip(num_cols, mi_scores)}

        # ── Single-feature AUC (classification only) ───────────────────────
        auc_dict: dict[str, float] = {}
        if task_type == "classification" and len(set(y)) == 2:
            for i, col in enumerate(num_cols):
                col_vals = X_arr[:, i]
                try:
                    auc = roc_auc_score(y, col_vals)
                    auc = max(auc, 1 - auc)   # reflect below-chance AUC
                    auc_dict[col] = float(auc)
                except Exception:
                    auc_dict[col] = 0.5

        # ── Flag columns that breach thresholds ───────────────────────────
        flags: list[ColumnFlag] = []

        # Normalise MI to 0–1 by dividing by max MI observed
        max_mi = max(mi_scores) if mi_scores.max() > 0 else 1.0

        for col in num_cols:
            mi_norm = mi_dict[col] / max_mi

            if mi_norm >= self.cfg.mutual_info_threshold:
                flags.append(ColumnFlag(
                    column=col, detector="statistical", rule_name="high_mutual_info",
                    score=mi_norm,
                    explanation=(
                        f"Column '{col}' has normalised mutual information {mi_norm:.3f} "
                        f"with target (threshold {self.cfg.mutual_info_threshold}) — "
                        "unusually high predictive power, check for leakage."
                    ),
                ))

            if col in auc_dict and auc_dict[col] >= self.cfg.auc_threshold:
                flags.append(ColumnFlag(
                    column=col, detector="statistical", rule_name="high_single_feature_auc",
                    score=auc_dict[col],
                    explanation=(
                        f"Column '{col}' alone achieves AUC = {auc_dict[col]:.3f} "
                        f"(threshold {self.cfg.auc_threshold}) — a single feature this "
                        "predictive strongly suggests target leakage."
                    ),
                ))

        flagged_names = list({f.column for f in flags})
        clean = [c for c in feature_cols if c not in flagged_names]

        log.info(
            "leakage.statistical.done",
            analysed=len(num_cols),
            flagged=len(flagged_names),
        )
        return StatisticalResult(
            flagged=flags,
            clean=clean,
            mutual_info=mi_dict,
            auc_scores=auc_dict,
        )


# ---------------------------------------------------------------------------
# Combiner
# ---------------------------------------------------------------------------

def combine_results(
    rule_result: RuleBasedResult,
    stat_result: StatisticalResult,
) -> LeakageScanResult:
    """
    Merge Layer 1 and Layer 2 results into a single LeakageScanResult.

    Risk score formula (deterministic weighted sum):
      base  = (n_rule_flagged * 0.5 + n_stat_flagged * 0.5) / n_total_flagged_possible
      Then clamped to [0.0, 1.0].

    The per-column risk score is the max score across all flags for that column.
    """
    rule_flagged = list({f.column for f in rule_result.flagged})
    stat_flagged = list({f.column for f in stat_result.flagged})
    combined     = list(set(rule_flagged) | set(stat_flagged))

    all_flags: list[ColumnFlag] = rule_result.flagged + stat_result.flagged

    # Best explanation per column = flag with highest score
    explanations: dict[str, str] = {}
    for col in combined:
        col_flags = [f for f in all_flags if f.column == col]
        best      = max(col_flags, key=lambda f: f.score)
        explanations[col] = best.explanation

    # Risk score
    n_rule = len(rule_flagged)
    n_stat = len(stat_flagged)
    n_total = len(combined) or 1
    # Weight: rule detections are 60% of score, statistical 40%
    risk_score = min(
        (n_rule * 0.60 + n_stat * 0.40) / max(n_total, 1),
        1.0
    )
    # Boost if any flag has score > 0.9
    if any(f.score >= 0.90 for f in all_flags):
        risk_score = min(risk_score + 0.15, 1.0)

    log.info(
        "leakage.combined",
        rule_flagged=n_rule,
        stat_flagged=n_stat,
        combined=len(combined),
        risk_score=round(risk_score, 3),
    )

    return LeakageScanResult(
        risk_score=risk_score,
        rule_flagged=rule_flagged,
        stat_flagged=stat_flagged,
        combined_flagged=combined,
        explanations=explanations,
        all_flags=all_flags,
    )


def risk_level_from_score(score: float) -> str:
    """Map float risk score to human-readable level."""
    if score >= 0.75:
        return "critical"
    if score >= 0.50:
        return "high"
    if score >= 0.25:
        return "medium"
    if score > 0.0:
        return "low"
    return "none"
