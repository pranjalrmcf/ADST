"""
src/agents/feature_engineering.py
----------------------------------
FeatureEngineeringAgent -- Planning Phase, Step 4.

Responsibilities:
  1. Decide encoding / scaling / imputation strategy    (deterministic from profile)
  2. Retrieve semantic memory for best-practice hints   (memory-augmented)
  3. Build and fit sklearn ColumnTransformer pipeline   (via preprocessor.py)
  4. Persist fitted pipeline as PreprocessingArtifact   (to disk + DB)
  5. Surface safe_features list into state              (all feature cols pass by default;
     leakage agent in Phase 4 will reduce this)
  6. Generate feature engineering report                (decisions + reasoning)

Determinism-first:
  - All encoding/scaling decisions come from DatasetProfile metadata.
  - Memory context provides HINTS, not commands. The agent logs the hint
    and applies it only when it agrees with the profile-based decision.
  - LLM is NOT called in this agent.

State keys consumed:  dataset_path, target_column, task_type,
                      dataset_profile, analysis_id, memory_context
State keys produced:  preprocessing_artifact (dict),
                      safe_features (list[str]),
                      agent_outputs["feature_engineering"]
"""

from __future__ import annotations

import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger
from src.core.types import DatasetProfile, DatasetFingerprint, PreprocessingArtifact
from src.ml.preprocessor import fit_and_persist

log = get_logger("feature_engineering")

_HIGH_MISSING_THRESHOLD   = 0.40   # drop col if > 40% missing (configurable future)
_LOW_VARIANCE_STD_RATIO   = 0.001  # drop numeric col if std/mean < this
_HIGH_CARDINALITY_LIMIT   = 50     # OrdinalEncoder above this


class FeatureEngineeringAgent(BaseAgent):
    name = "feature_engineering"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        dataset_path  = context["dataset_path"]
        target_col    = context["target_column"]
        task_type     = context.get("task_type", "classification")
        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))
        profile_dict  = context.get("dataset_profile", {})
        memory_ctx    = context.get("memory_context", [])

        self.log.info("fe.start", target=target_col, task=task_type)

        # ── 1. Reconstruct DatasetProfile from state dict ─────────────────────
        profile = _profile_from_dict(profile_dict)

        # ── 2. Load dataset ───────────────────────────────────────────────────
        raw = await self.call_tool("file", "read_dataset", path=dataset_path)
        df  = pd.DataFrame(raw["records"])
        df  = _restore_dtypes(df)
        df  = df.dropna(subset=[target_col]).reset_index(drop=True)

        # ── 3. Query semantic memory for FE best practices ────────────────────
        memory_hints = await self._get_memory_hints(task_type, profile, memory_ctx)

        # ── 4. Determine which features to drop before pipeline ───────────────
        drop_reasons: dict[str, str] = {}

        # Drop constant columns
        for col in profile.constant_cols:
            if col != target_col:
                drop_reasons[col] = "constant column (zero variance)"

        # Drop columns with > threshold missing
        for col, miss in profile.missing_by_col.items():
            if col != target_col and miss > _HIGH_MISSING_THRESHOLD:
                drop_reasons[col] = f"excessive missing values ({miss:.1%})"

        # All feature columns start as safe
        all_feature_cols = [c for c in df.columns if c != target_col]
        safe_features    = [c for c in all_feature_cols if c not in drop_reasons]

        # ── 5. Build FE decision report ───────────────────────────────────────
        fe_decisions = _build_fe_decisions(profile, safe_features, memory_hints)

        # ── 6. Fit and persist the sklearn pipeline ───────────────────────────
        try:
            X_transformed, y, artifact = await _fit_pipeline_async(
                df=df,
                target_col=target_col,
                task_type=task_type,
                profile=profile,
                safe_features=safe_features,
                analysis_id=analysis_id,
                output_dir=self.settings.paths.preprocessing_dir,
            )
            pipeline_success = True
            n_features_out   = len(artifact.feature_names)
        except Exception as exc:
            self.log.error("fe.pipeline_failed", error=str(exc))
            # Don't abort the workflow — surface error and continue with empty artifact
            pipeline_success = False
            artifact = PreprocessingArtifact(
                analysis_id=analysis_id,
                pipeline_path="",
                feature_names=[],
                target_encoder=None,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            n_features_out = 0

        artifact_dict = asdict(artifact)

        # ── 7. Persist artifact metadata to SQLite ────────────────────────────
        await self.call_tool("sqlite", "upsert",
            table="recommendations",
            record={
                "id":           str(uuid.uuid4()),
                "analysis_id":  analysis_id,
                "agent_source": self.name,
                "category":     "feature_engineering",
                "content":      _decisions_to_text(fe_decisions, drop_reasons),
                "priority":     "medium",
            },
        )

        # ── 8. Save transformed dataset for downstream agents ─────────────────
        if pipeline_success and artifact.pipeline_path:
            transformed_path = artifact.pipeline_path.replace(
                "_pipeline.joblib", "_X_transformed.parquet"
            )
            try:
                X_transformed.to_parquet(transformed_path, index=False)
                artifact_dict["transformed_path"] = transformed_path
                self.log.info("fe.transformed_persisted", path=transformed_path)
            except Exception as exc:
                self.log.warning("fe.parquet_save_failed", error=str(exc))
                artifact_dict["transformed_path"] = ""

        # ── 9. Emit A2A result ────────────────────────────────────────────────
        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "feature_engineering",
                "success":   pipeline_success,
                "artifacts": {
                    "n_features_in":  len(safe_features),
                    "n_features_out": n_features_out,
                    "n_dropped":      len(drop_reasons),
                    "pipeline_path":  artifact.pipeline_path,
                    "memory_hints_applied": len([h for h in memory_hints if h["applied"]]),
                },
                "reasoning": _build_reasoning(fe_decisions, drop_reasons, memory_hints),
                "warnings":  (
                    [f"Pipeline failed: check preprocessing logs"]
                    if not pipeline_success else []
                ),
            },
        )

        self.log.info(
            "fe.done",
            safe_features=len(safe_features),
            features_out=n_features_out,
            dropped=len(drop_reasons),
            pipeline_ok=pipeline_success,
        )

        return {
            "preprocessing_artifact": artifact_dict,
            "safe_features":          safe_features,
            "agent_outputs": {
                **context.get("agent_outputs", {}),
                "feature_engineering": {
                    "safe_features":    safe_features,
                    "dropped_features": drop_reasons,
                    "fe_decisions":     fe_decisions,
                    "memory_hints":     memory_hints,
                    "n_features_in":    len(safe_features),
                    "n_features_out":   n_features_out,
                    "pipeline_success": pipeline_success,
                    "artifact":         artifact_dict,
                },
            },
        }

    async def _get_memory_hints(
        self,
        task_type: str,
        profile: DatasetProfile,
        memory_ctx: list[dict],
    ) -> list[dict[str, Any]]:
        """
        Retrieve FE best practices from semantic memory.
        Returns list of hint dicts with {text, source, applied, reason}.
        """
        hints: list[dict[str, Any]] = []

        # Query semantic memory for FE guidance
        try:
            results = await self.call_tool(
                "memory", "retrieve_similar",
                collection=self.settings.memory.semantic_collection,
                query=(
                    f"feature engineering {task_type} "
                    f"{'high cardinality' if profile.high_cardinality else ''} "
                    f"{'missing values' if any(v > 0.05 for v in profile.missing_by_col.values()) else ''}"
                ),
                k=3,
            )
            for r in (results or []):
                hint_text = r.get("document", "")
                applied   = False
                reason    = "noted for reference"

                # Check if hint is actionable for this dataset
                meta = r.get("metadata", {})
                cat  = meta.get("category", "")

                if cat == "high_cardinality_encoding" and profile.high_cardinality:
                    applied = True
                    reason  = (
                        f"Applied: {len(profile.high_cardinality)} high-cardinality "
                        "columns will use OrdinalEncoder (as recommended)."
                    )
                elif cat == "missing_values" and any(
                    v > 0.05 for v in profile.missing_by_col.values()
                ):
                    applied = True
                    reason  = "Applied: median imputation for numeric, most_frequent for categorical."

                hints.append({
                    "text":    hint_text[:300],
                    "source":  "semantic_memory",
                    "category": cat,
                    "applied": applied,
                    "reason":  reason,
                })
        except Exception as exc:
            self.log.warning("fe.memory_hints_failed", error=str(exc))

        # Also check episodic memory for past successful FE choices
        for episode in memory_ctx:
            meta = episode.get("metadata", {})
            if meta.get("task_type") == task_type:
                best_model = meta.get("best_model", "")
                if best_model:
                    hints.append({
                        "text": (
                            f"Past similar dataset used {best_model} "
                            f"with metric {meta.get('primary_metric_value', 'N/A')}."
                        ),
                        "source":  "episodic_memory",
                        "category": "model_hint",
                        "applied": False,
                        "reason":  "Model hint passed to Experimentation Agent.",
                    })

        return hints


# ---------------------------------------------------------------------------
# Pure helper functions
# ---------------------------------------------------------------------------

def _profile_from_dict(d: dict[str, Any]) -> DatasetProfile:
    """Reconstruct a DatasetProfile from the state dict representation."""
    fp_dict = d.get("fingerprint", {})
    fp = DatasetFingerprint(
        sha256=fp_dict.get("sha256", ""),
        n_rows=fp_dict.get("n_rows", 0),
        n_cols=fp_dict.get("n_cols", 0),
        task_type=fp_dict.get("task_type", "unknown"),
        target_dtype=fp_dict.get("target_dtype", ""),
        class_imbalance=fp_dict.get("class_imbalance", 0.0),
        numeric_ratio=fp_dict.get("numeric_ratio", 0.0),
        categorical_ratio=fp_dict.get("categorical_ratio", 0.0),
        missing_ratio=fp_dict.get("missing_ratio", 0.0),
        feature_summary=d.get("feature_summary", ""),
    )
    return DatasetProfile(
        fingerprint=fp,
        column_dtypes=d.get("column_dtypes", {}),
        numeric_cols=d.get("numeric_cols", []),
        categorical_cols=d.get("categorical_cols", []),
        datetime_cols=d.get("datetime_cols", []),
        high_cardinality=d.get("high_cardinality", []),
        constant_cols=d.get("constant_cols", []),
        duplicate_rows=d.get("duplicate_rows", 0),
        missing_by_col=d.get("missing_by_col", {}),
        summary_stats=d.get("summary_stats", {}),
        target_stats=d.get("target_stats", {}),
    )


async def _fit_pipeline_async(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
    profile: DatasetProfile,
    safe_features: list[str],
    analysis_id: str,
    output_dir: str,
) -> tuple[pd.DataFrame, pd.Series, PreprocessingArtifact]:
    """Thin async wrapper around the sync fit_and_persist function."""
    import asyncio
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None,
        lambda: fit_and_persist(
            df=df,
            target_col=target_col,
            task_type=task_type,
            profile=profile,
            safe_features=safe_features,
            analysis_id=analysis_id,
            output_dir=output_dir,
        ),
    )


def _build_fe_decisions(
    profile: DatasetProfile,
    safe_features: list[str],
    memory_hints: list[dict],
) -> list[dict[str, Any]]:
    """Build a structured list of FE decisions for the report."""
    decisions = []

    # Numeric decisions
    num_safe = [c for c in profile.numeric_cols if c in safe_features]
    if num_safe:
        decisions.append({
            "step":    "numeric_scaling",
            "columns": num_safe,
            "method":  "StandardScaler (zero mean, unit variance)",
            "reason":  "Ensures all numeric features are on the same scale.",
        })
        decisions.append({
            "step":    "numeric_imputation",
            "columns": num_safe,
            "method":  "SimpleImputer(strategy='median')",
            "reason":  "Median is robust to outliers; applied before scaling.",
        })

    # Low-cardinality categorical -> OHE
    low_card = [c for c in profile.categorical_cols
                if c in safe_features and c not in profile.high_cardinality]
    if low_card:
        decisions.append({
            "step":    "low_cardinality_encoding",
            "columns": low_card,
            "method":  "OneHotEncoder(drop='if_binary', handle_unknown='ignore')",
            "reason":  (
                f"{len(low_card)} categorical columns have <= "
                f"{_HIGH_CARDINALITY_LIMIT} unique values — OHE is appropriate."
            ),
        })

    # High-cardinality categorical -> Ordinal
    high_card = [c for c in profile.high_cardinality if c in safe_features]
    if high_card:
        decisions.append({
            "step":    "high_cardinality_encoding",
            "columns": high_card,
            "method":  "OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)",
            "reason":  (
                f"{len(high_card)} categorical columns have > "
                f"{_HIGH_CARDINALITY_LIMIT} unique values — OHE would cause "
                "dimensionality explosion; OrdinalEncoder is preferred."
            ),
        })

    # Datetime -> epoch extraction
    dt_safe = [c for c in profile.datetime_cols if c in safe_features]
    if dt_safe:
        decisions.append({
            "step":    "datetime_extraction",
            "columns": dt_safe,
            "method":  "Extract Unix epoch seconds as numeric feature",
            "reason":  "Datetime columns converted to seconds since epoch.",
        })

    return decisions


def _decisions_to_text(
    decisions: list[dict],
    drop_reasons: dict[str, str],
) -> str:
    lines = []
    for d in decisions:
        cols = ", ".join(d["columns"][:5])
        if len(d["columns"]) > 5:
            cols += f" (+{len(d['columns'])-5} more)"
        lines.append(f"{d['step']}: {d['method']} | {cols} | {d['reason']}")
    if drop_reasons:
        for col, reason in list(drop_reasons.items())[:5]:
            lines.append(f"dropped: {col} | {reason}")
    return "\n".join(lines)


def _build_reasoning(
    decisions: list[dict],
    drop_reasons: dict[str, str],
    memory_hints: list[dict],
) -> str:
    parts = [
        f"Applied {len(decisions)} feature engineering steps. "
        f"Dropped {len(drop_reasons)} columns before pipeline."
    ]
    if drop_reasons:
        sample = list(drop_reasons.items())[:3]
        parts.append("Dropped: " + "; ".join(f"{c} ({r})" for c, r in sample))

    applied_hints = [h for h in memory_hints if h["applied"]]
    if applied_hints:
        parts.append(
            f"Memory-augmented: {len(applied_hints)} hints from past analyses applied."
        )

    return " ".join(parts)


def _restore_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() / max(len(df), 1) > 0.95:
            df[col] = converted
    return df
