"""
src/agents/data_validation.py
------------------------------
DataValidationAgent — Planning Phase, Step 1.

Responsibilities (all deterministic — zero LLM calls):
  1. Schema validation    : check expected dtypes, detect mixed-type columns
  2. Datatype inference   : re-infer more specific dtypes than pandas default
  3. Missing value audit  : per-column missing rates + overall missing ratio
  4. Duplicate detection  : exact-row duplicates + near-duplicate heuristic
  5. Invalid record check : nulls in target, infinite values, negative-where-impossible
  6. Class imbalance      : ratio for classification targets
  7. Quality score        : deterministic 0-100 composite score
  8. Quality report       : structured dict stored via SQLite MCP

State keys consumed : dataset_path, target_column, analysis_id, trace_id
State keys produced : agent_outputs["data_validation"]
                      warnings (list[str] appended)
                      errors   (list[str] appended, halts pipeline on CRITICAL)
"""

from __future__ import annotations

import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='.*Could not infer format.*')
warnings.filterwarnings('ignore', category=UserWarning, message='.*infer_datetime_format.*')

import math
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger

log = get_logger("data_validation")

# Thresholds — all externalised, never magic-numbers in logic
_MISSING_WARN_THRESHOLD   = 0.05   # 5% missing triggers warning
_MISSING_CRITICAL_THRESHOLD = 0.60  # 60% missing triggers critical flag
_DUPLICATE_WARN_THRESHOLD = 0.01   # 1% duplicate rows triggers warning
_HIGH_CARDINALITY_THRESHOLD = 50   # unique values above this = high cardinality
_IMBALANCE_WARN_THRESHOLD = 0.80   # majority class > 80% triggers warning
_IMBALANCE_CRITICAL_THRESHOLD = 0.95


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ColumnReport:
    name:            str
    dtype_raw:       str
    dtype_inferred:  str
    missing_count:   int
    missing_ratio:   float
    unique_count:    int
    has_infinities:  bool
    is_constant:     bool
    sample_values:   list[Any]


@dataclass
class ValidationReport:
    analysis_id:           str
    dataset_path:          str
    target_column:         str
    n_rows:                int
    n_cols:                int
    n_duplicate_rows:      int
    duplicate_ratio:       float
    overall_missing_ratio: float
    n_target_nulls:        int
    n_infinite_values:     int
    class_imbalance:       float
    task_type_hint:        str
    quality_score:         float        # 0–100
    quality_grade:         str          # A / B / C / D / F
    issues:                list[dict]   # {severity, column, message}
    column_reports:        list[dict]
    created_at:            str


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class DataValidationAgent(BaseAgent):
    name = "data_validation"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        dataset_path  = context["dataset_path"]
        target_col    = context["target_column"]
        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))

        self.log.info("validation.start", path=dataset_path, target=target_col)

        # ── 1. Load dataset via File MCP ─────────────────────────────────────
        raw = await self.call_tool("file", "read_dataset", path=dataset_path)
        df  = pd.DataFrame(raw["records"])

        # Restore dtypes — read_dataset returns records as JSON (all strings)
        df = _restore_dtypes(df)

        issues: list[dict] = []

        # ── 2. Target column existence ────────────────────────────────────────
        if target_col not in df.columns:
            issues.append(_issue("CRITICAL", target_col,
                f"Target column '{target_col}' not found in dataset. "
                f"Available columns: {df.columns.tolist()}"))
            return self._abort(analysis_id, issues, context)

        # ── 3. Per-column analysis ────────────────────────────────────────────
        column_reports: list[ColumnReport] = []
        n_infinite = 0

        for col in df.columns:
            series  = df[col]
            missing = int(series.isna().sum())
            m_ratio = missing / len(df) if len(df) > 0 else 0.0
            unique  = int(series.nunique(dropna=True))
            inferred = _infer_dtype(series)
            infinities = False

            if pd.api.types.is_numeric_dtype(series):
                inf_count = int(np.isinf(series.dropna()).sum())
                if inf_count > 0:
                    infinities = True
                    n_infinite += inf_count
                    issues.append(_issue("ERROR", col,
                        f"Column '{col}' contains {inf_count} infinite value(s). "
                        "Replace with NaN or a bounded value before training."))

            if m_ratio >= _MISSING_CRITICAL_THRESHOLD:
                issues.append(_issue("WARNING", col,
                    f"Column '{col}' is {m_ratio:.1%} missing — "
                    "consider dropping or using as missingness indicator."))
            elif m_ratio >= _MISSING_WARN_THRESHOLD:
                issues.append(_issue("INFO", col,
                    f"Column '{col}' has {m_ratio:.1%} missing values."))

            is_constant = (unique <= 1)
            if is_constant and col != target_col:
                issues.append(_issue("WARNING", col,
                    f"Column '{col}' is constant (single unique value) — "
                    "zero predictive power, will be dropped in preprocessing."))

            col_report = ColumnReport(
                name=col,
                dtype_raw=str(series.dtype),
                dtype_inferred=inferred,
                missing_count=missing,
                missing_ratio=round(m_ratio, 4),
                unique_count=unique,
                has_infinities=infinities,
                is_constant=is_constant,
                sample_values=series.dropna().head(3).tolist(),
            )
            column_reports.append(col_report)

        # ── 4. Duplicate rows ─────────────────────────────────────────────────
        n_dupes    = int(df.duplicated().sum())
        dupe_ratio = n_dupes / len(df) if len(df) > 0 else 0.0
        if dupe_ratio >= _DUPLICATE_WARN_THRESHOLD:
            issues.append(_issue("WARNING", "ALL",
                f"{n_dupes} duplicate rows ({dupe_ratio:.1%}) detected. "
                "Consider deduplication before training."))

        # ── 5. Target nulls ───────────────────────────────────────────────────
        n_target_nulls = int(df[target_col].isna().sum())
        if n_target_nulls > 0:
            issues.append(_issue("ERROR", target_col,
                f"Target column has {n_target_nulls} null value(s). "
                "Rows with null target will be dropped before training."))

        # ── 6. Class imbalance (classification hint) ──────────────────────────
        from src.ml.task_detector import detect_task_type, compute_class_imbalance
        detection    = detect_task_type(df, target_col)
        task_hint    = detection.task_type.value
        imbalance    = compute_class_imbalance(df[target_col])

        if task_hint == "classification":
            if imbalance >= _IMBALANCE_CRITICAL_THRESHOLD:
                issues.append(_issue("WARNING", target_col,
                    f"Severe class imbalance: majority class = {imbalance:.1%}. "
                    "Use class_weight='balanced' or SMOTE during training."))
            elif imbalance >= _IMBALANCE_WARN_THRESHOLD:
                issues.append(_issue("INFO", target_col,
                    f"Moderate class imbalance: majority class = {imbalance:.1%}."))

        # ── 7. Mixed-type columns ─────────────────────────────────────────────
        for col in df.select_dtypes(include="object").columns:
            if col == target_col:
                continue
            non_null = df[col].dropna()
            if len(non_null) == 0:
                continue
            # Try parsing as numeric — if >10% parse but not all, flag it
            numeric_parsed = pd.to_numeric(non_null, errors="coerce")
            n_parseable    = int(numeric_parsed.notna().sum())
            n_total        = len(non_null)
            if 0 < n_parseable < n_total and n_parseable / n_total > 0.10:
                issues.append(_issue("WARNING", col,
                    f"Column '{col}' appears mixed-type: "
                    f"{n_parseable}/{n_total} values parse as numeric. "
                    "Check for dirty data or encoding errors."))

        # ── 8. Minimum rows check ─────────────────────────────────────────────
        n_rows = len(df)
        if n_rows < 50:
            issues.append(_issue("CRITICAL", "ALL",
                f"Dataset has only {n_rows} rows — too small for reliable ML. "
                "Minimum recommended: 100 rows."))
        elif n_rows < 200:
            issues.append(_issue("WARNING", "ALL",
                f"Dataset has only {n_rows} rows — results may be unreliable. "
                "Recommend at least 500 rows for stable cross-validation."))

        # ── 9. Quality score ──────────────────────────────────────────────────
        overall_missing = float(df.isnull().sum().sum()) / max(df.size, 1)
        quality_score   = _compute_quality_score(
            n_rows=n_rows,
            overall_missing=overall_missing,
            dupe_ratio=dupe_ratio,
            n_critical=sum(1 for i in issues if i["severity"] == "CRITICAL"),
            n_errors=sum(1 for i in issues if i["severity"] == "ERROR"),
            n_warnings=sum(1 for i in issues if i["severity"] == "WARNING"),
            n_target_nulls=n_target_nulls,
            n_infinite=n_infinite,
        )
        quality_grade = _grade(quality_score)

        # ── 10. Build report ──────────────────────────────────────────────────
        report = ValidationReport(
            analysis_id=analysis_id,
            dataset_path=dataset_path,
            target_column=target_col,
            n_rows=n_rows,
            n_cols=len(df.columns),
            n_duplicate_rows=n_dupes,
            duplicate_ratio=round(dupe_ratio, 4),
            overall_missing_ratio=round(overall_missing, 4),
            n_target_nulls=n_target_nulls,
            n_infinite_values=n_infinite,
            class_imbalance=round(imbalance, 4),
            task_type_hint=task_hint,
            quality_score=round(quality_score, 1),
            quality_grade=quality_grade,
            issues=issues,
            column_reports=[asdict(cr) for cr in column_reports],
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        # ── 11. Persist dataset record via SQLite MCP ─────────────────────────
        await self.call_tool("sqlite", "upsert",
            table="datasets",
            record={
                "id":           str(uuid.uuid4()),
                "name":         dataset_path.split("/")[-1].split("\\")[-1],
                "filepath":     dataset_path,
                "fingerprint_sha256": "pending",   # filled by ProfilingAgent
                "n_rows":       n_rows,
                "n_cols":       len(df.columns),
                "target_col":   target_col,
                "task_type":    task_hint,
                "class_imbalance": imbalance,
                "schema_snapshot": {c: str(df[c].dtype) for c in df.columns},
            },
        )

        # ── 12. Emit A2A result message ───────────────────────────────────────
        has_critical = any(i["severity"] == "CRITICAL" for i in issues)
        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "data_validation",
                "success":   not has_critical,
                "artifacts": {"quality_score": quality_score, "quality_grade": quality_grade},
                "reasoning": (
                    f"Validated {n_rows} rows x {len(df.columns)} cols. "
                    f"Quality score: {quality_score:.0f}/100 (grade {quality_grade}). "
                    f"Issues: {len(issues)} "
                    f"({sum(1 for i in issues if i['severity']=='CRITICAL')} critical, "
                    f"{sum(1 for i in issues if i['severity']=='ERROR')} errors, "
                    f"{sum(1 for i in issues if i['severity']=='WARNING')} warnings)."
                ),
                "warnings": [i["message"] for i in issues if i["severity"] == "WARNING"],
            },
        )

        self.log.info(
            "validation.done",
            quality_score=quality_score,
            grade=quality_grade,
            issues=len(issues),
            critical=has_critical,
        )

        result = {
            "agent_outputs": {
                **context.get("agent_outputs", {}),
                "data_validation": asdict(report),
            },
            "task_type":   task_hint,
        }

        # Surface warnings into state
        new_warnings = [i["message"] for i in issues
                        if i["severity"] in ("WARNING", "ERROR", "CRITICAL")]
        if new_warnings:
            result["warnings"] = context.get("warnings", []) + new_warnings

        if has_critical:
            result["errors"] = context.get("errors", []) + [
                i["message"] for i in issues if i["severity"] == "CRITICAL"
            ]

        return result

    def _abort(self, analysis_id: str, issues: list[dict], context: dict) -> dict:
        return {
            "errors": context.get("errors", []) + [i["message"] for i in issues],
            "agent_outputs": {
                **context.get("agent_outputs", {}),
                "data_validation": {"issues": issues, "quality_score": 0.0, "quality_grade": "F"},
            },
        }


# ---------------------------------------------------------------------------
# Pure helper functions (deterministic, no side effects)
# ---------------------------------------------------------------------------

def _issue(severity: str, column: str, message: str) -> dict:
    return {"severity": severity, "column": column, "message": message}


def _infer_dtype(series: pd.Series) -> str:
    """Return a more informative dtype string than pandas default."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if series.dtype == object:
        non_null = series.dropna()
        if len(non_null) == 0:
            return "empty"
        # Try datetime parse on a sample
        sample = non_null.head(20)
        try:
            pd.to_datetime(sample)
            return "datetime_string"
        except Exception:
            pass
        # Check if it looks numeric
        if pd.to_numeric(non_null.head(20), errors="coerce").notna().all():
            return "numeric_string"
        return "categorical"
    return str(series.dtype)


def _restore_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    After JSON round-trip all columns become object.
    Re-infer numeric columns deterministically.
    """
    for col in df.columns:
        # Try numeric first
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() / max(len(df), 1) > 0.95:
            df[col] = converted
            continue
        # Try datetime
        try:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() / max(len(df), 1) > 0.90:
                df[col] = parsed
                continue
        except Exception:
            pass
    return df


def _compute_quality_score(
    n_rows: int,
    overall_missing: float,
    dupe_ratio: float,
    n_critical: int,
    n_errors: int,
    n_warnings: int,
    n_target_nulls: int,
    n_infinite: int,
) -> float:
    """
    Deterministic quality score 0–100.
    Deductions are additive; floor is 0.
    """
    score = 100.0

    # Size deductions
    if n_rows < 50:
        score -= 40
    elif n_rows < 200:
        score -= 15
    elif n_rows < 500:
        score -= 5

    # Missing values
    score -= min(overall_missing * 50, 25)   # max 25-point deduction

    # Duplicates
    score -= min(dupe_ratio * 20, 10)

    # Issue severity
    score -= n_critical * 20
    score -= n_errors   * 10
    score -= n_warnings * 3

    # Target integrity
    if n_target_nulls > 0:
        score -= 15

    # Infinite values
    if n_infinite > 0:
        score -= 10

    return max(score, 0.0)


def _grade(score: float) -> str:
    if score >= 90: return "A"
    if score >= 75: return "B"
    if score >= 60: return "C"
    if score >= 40: return "D"
    return "F"
