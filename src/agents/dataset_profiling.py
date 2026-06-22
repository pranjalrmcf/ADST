"""
src/agents/dataset_profiling.py
--------------------------------
DatasetProfilingAgent — Planning Phase, Step 2.

Responsibilities (fully deterministic — zero LLM calls):
  1. Compute DatasetFingerprint  (SHA-256 for memory retrieval)
  2. Build DatasetProfile        (column taxonomy + summary stats)
  3. Persist fingerprint to DB   (updates dataset record)
  4. Persist profile to SQLite   (for downstream agents)
  5. Seed semantic memory        (ensure knowledge base is ready)
  6. Surface profile into state  (all downstream agents read from state)

This agent intentionally does no analysis — it is a pure data-preparation
step.  EDA does the analysis.  Splitting these prevents re-computing
statistics multiple times.

State keys consumed : dataset_path, target_column, task_type, analysis_id
State keys produced : dataset_profile (dict)
                      agent_outputs["dataset_profiling"]
"""

from __future__ import annotations

import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='.*Could not infer format.*')
warnings.filterwarnings('ignore', category=UserWarning, message='.*infer_datetime_format.*')

import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger
from src.core.types import DatasetFingerprint, DatasetProfile
from src.ml.fingerprint import compute_fingerprint, fingerprint_to_metadata
from src.ml.task_detector import detect_task_type

log = get_logger("dataset_profiling")

_HIGH_CARDINALITY_THRESHOLD = 50   # unique values above this in a categorical col


class DatasetProfilingAgent(BaseAgent):
    name = "dataset_profiling"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        dataset_path = context["dataset_path"]
        target_col   = context["target_column"]
        analysis_id  = context.get("analysis_id", str(uuid.uuid4()))
        # task_type may already be set by ValidationAgent; re-detect if not
        task_type    = context.get("task_type", "unknown")

        self.log.info("profiling.start", path=dataset_path, target=target_col)

        # ── 1. Load dataset ───────────────────────────────────────────────────
        raw = await self.call_tool("file", "read_dataset", path=dataset_path)
        df  = pd.DataFrame(raw["records"])
        df  = _restore_dtypes(df)

        # Drop rows where target is null (can't train on them)
        n_before = len(df)
        df = df.dropna(subset=[target_col]).reset_index(drop=True)
        n_dropped = n_before - len(df)
        if n_dropped > 0:
            self.log.warning("profiling.target_nulls_dropped", n=n_dropped)

        # ── 2. Re-detect task type if needed ──────────────────────────────────
        if task_type == "unknown":
            detection = detect_task_type(df, target_col)
            task_type = detection.task_type.value

        # ── 3. Column taxonomy ────────────────────────────────────────────────
        feature_cols      = [c for c in df.columns if c != target_col]
        numeric_cols      = df[feature_cols].select_dtypes(
            include=["number"]
        ).columns.tolist()
        categorical_cols  = df[feature_cols].select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()
        datetime_cols     = df[feature_cols].select_dtypes(
            include=["datetime", "datetimetz"]
        ).columns.tolist()

        # Also capture string cols that look like datetimes
        for col in df[feature_cols].select_dtypes(include="object").columns:
            if col in categorical_cols:
                try:
                    sample = df[col].dropna().head(20)
                    pd.to_datetime(sample)
                    datetime_cols.append(col)
                    categorical_cols.remove(col)
                except Exception:
                    pass

        high_cardinality = [
            c for c in categorical_cols
            if df[c].nunique() > _HIGH_CARDINALITY_THRESHOLD
        ]
        constant_cols = [
            c for c in feature_cols
            if df[c].nunique(dropna=False) <= 1
        ]

        # ── 4. Missing by column ──────────────────────────────────────────────
        missing_by_col = {
            col: round(float(df[col].isna().mean()), 4)
            for col in df.columns
        }

        # ── 5. Summary statistics ─────────────────────────────────────────────
        summary_stats: dict[str, Any] = {}
        if numeric_cols:
            desc = df[numeric_cols].describe().to_dict()
            summary_stats = {
                col: {k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                      for k, v in stats.items()}
                for col, stats in desc.items()
            }

        # ── 6. Target stats ───────────────────────────────────────────────────
        target_series = df[target_col]
        if task_type == "classification":
            counts      = target_series.value_counts()
            target_stats: dict[str, Any] = {
                "type":        "classification",
                "n_classes":   int(target_series.nunique()),
                "class_counts": {str(k): int(v) for k, v in counts.items()},
                "class_freq":  {str(k): round(float(v / len(df)), 4)
                                for k, v in counts.items()},
            }
        else:
            desc = target_series.describe()
            target_stats = {
                "type":   "regression",
                "mean":   float(desc["mean"]),
                "std":    float(desc["std"]),
                "min":    float(desc["min"]),
                "max":    float(desc["max"]),
                "median": float(target_series.median()),
                "skew":   float(target_series.skew()),
            }

        # ── 7. Compute fingerprint ────────────────────────────────────────────
        fingerprint = compute_fingerprint(df, target_col, task_type)

        # ── 8. Build DatasetProfile ───────────────────────────────────────────
        profile = DatasetProfile(
            fingerprint=fingerprint,
            column_dtypes={col: str(df[col].dtype) for col in df.columns},
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            datetime_cols=datetime_cols,
            high_cardinality=high_cardinality,
            constant_cols=constant_cols,
            duplicate_rows=int(df.duplicated().sum()),
            missing_by_col=missing_by_col,
            summary_stats=summary_stats,
            target_stats=target_stats,
        )

        # ── 9. Update dataset record with fingerprint ─────────────────────────
        await self.call_tool("sqlite", "upsert",
            table="datasets",
            record={
                "id":                str(uuid.uuid4()),
                "name":              dataset_path.split("/")[-1].split("\\")[-1],
                "filepath":          dataset_path,
                "fingerprint_sha256": fingerprint.sha256,
                "n_rows":            fingerprint.n_rows,
                "n_cols":            fingerprint.n_cols,
                "target_col":        target_col,
                "task_type":         task_type,
                "class_imbalance":   fingerprint.class_imbalance,
                "schema_snapshot":   {c: str(df[c].dtype) for c in df.columns},
            },
        )

        # ── 10. Seed semantic memory ──────────────────────────────────────────
        # Ensure the knowledge base is ready for downstream agents
        from src.memory.semantic import SemanticMemory
        sem_mem = SemanticMemory(self.mcp, self.settings)
        await sem_mem.ensure_seeded()

        # ── 11. Emit result ───────────────────────────────────────────────────
        profile_dict = _profile_to_dict(profile)

        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "dataset_profiling",
                "success":   True,
                "artifacts": {
                    "fingerprint_sha256": fingerprint.sha256,
                    "n_numeric":     len(numeric_cols),
                    "n_categorical": len(categorical_cols),
                    "n_datetime":    len(datetime_cols),
                    "n_constant":    len(constant_cols),
                    "n_high_card":   len(high_cardinality),
                    "task_type":     task_type,
                },
                "reasoning": (
                    f"Profiled {fingerprint.n_rows} rows x {fingerprint.n_cols} cols. "
                    f"Task: {task_type}. "
                    f"Features: {len(numeric_cols)} numeric, "
                    f"{len(categorical_cols)} categorical, "
                    f"{len(datetime_cols)} datetime. "
                    f"Fingerprint: {fingerprint.sha256[:12]}..."
                ),
                "warnings": [],
            },
        )

        self.log.info(
            "profiling.done",
            sha256=fingerprint.sha256[:12],
            task_type=task_type,
            n_numeric=len(numeric_cols),
            n_categorical=len(categorical_cols),
        )

        return {
            "dataset_profile": profile_dict,
            "task_type":       task_type,
            "agent_outputs": {
                **context.get("agent_outputs", {}),
                "dataset_profiling": {
                    "fingerprint": fingerprint_to_metadata(fingerprint),
                    "column_taxonomy": {
                        "numeric":        numeric_cols,
                        "categorical":    categorical_cols,
                        "datetime":       datetime_cols,
                        "high_cardinality": high_cardinality,
                        "constant":       constant_cols,
                    },
                    "target_stats": target_stats,
                    "n_rows_after_null_drop": len(df),
                    "n_target_nulls_dropped": n_dropped,
                },
            },
        }


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _restore_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Re-infer dtypes after JSON round-trip."""
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() / max(len(df), 1) > 0.95:
            df[col] = converted
            continue
        try:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() / max(len(df), 1) > 0.90:
                df[col] = parsed
                continue
        except Exception:
            pass
    return df


def _profile_to_dict(profile: DatasetProfile) -> dict[str, Any]:
    """
    Convert DatasetProfile to a JSON-serialisable dict for WorkflowState.
    DatasetFingerprint is nested — flatten it under 'fingerprint'.
    """
    return {
        "fingerprint":      fingerprint_to_metadata(profile.fingerprint),
        "feature_summary":  profile.fingerprint.feature_summary,
        "column_dtypes":    profile.column_dtypes,
        "numeric_cols":     profile.numeric_cols,
        "categorical_cols": profile.categorical_cols,
        "datetime_cols":    profile.datetime_cols,
        "high_cardinality": profile.high_cardinality,
        "constant_cols":    profile.constant_cols,
        "duplicate_rows":   profile.duplicate_rows,
        "missing_by_col":   profile.missing_by_col,
        "summary_stats":    profile.summary_stats,
        "target_stats":     profile.target_stats,
    }
