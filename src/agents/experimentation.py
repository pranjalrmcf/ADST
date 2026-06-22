"""
src/agents/experimentation.py
------------------------------
ExperimentationAgent -- Execution Phase, Step 2.

Replaces the original Model Selection + Training agents with a single
unified agent that owns the full ML experimentation loop.

Responsibilities (determinism-first — LLM used ONLY for narrative summary):
  1. Reconstruct PreprocessingArtifact + load transformed data
  2. Build model candidates from config (get_candidates)
  3. Split data: train/test (stratified for classification)
  4. For each candidate: run Optuna HPO + k-fold CV + test evaluation
  5. Track every run in MLflow via MLflow MCP
  6. Persist fitted models to disk (artifacts/models/)
  7. Persist Experiment + Model records to SQLite
  8. Surface experiment_results list into WorkflowState

LLM involvement: NONE in this agent.
Model selection is fully config-driven.
HPO is fully Optuna-driven (deterministic given random_state).

State keys consumed:
  dataset_path, target_column, task_type,
  preprocessing_artifact, safe_features, analysis_id

State keys produced:
  experiment_results (list[dict])
  agent_outputs["experimentation"]
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger
from src.core.types import ExperimentResult, PreprocessingArtifact
from src.ml.model_factory import get_candidates, get_primary_metric
from src.ml.trainer import train_with_hpo

log = get_logger("experimentation")


class ExperimentationAgent(BaseAgent):
    name = "experimentation"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        dataset_path  = context["dataset_path"]
        target_col    = context["target_column"]
        task_type     = context.get("task_type", "classification")
        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))
        artifact_dict = context.get("preprocessing_artifact", {})
        safe_features = context.get("safe_features", [])
        memory_ctx    = context.get("memory_context", [])

        cfg = self.settings.experimentation

        self.log.info(
            "exp.start",
            task=task_type,
            n_features=len(safe_features),
            n_trials=cfg.n_trials,
        )

        # ── 1. Load preprocessed data ─────────────────────────────────────────
        X, y = await self._load_data(
            artifact_dict, dataset_path, target_col,
            task_type, safe_features
        )

        if X is None or len(X) == 0:
            self.log.error("exp.no_data")
            return self._empty_result(context, analysis_id)

        # ── 2. Train/test split ───────────────────────────────────────────────
        stratify = y if task_type == "classification" else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=stratify,
        )

        self.log.info("exp.split_done",
                      train=len(X_train), test=len(X_test))

        # ── 3. Get model candidates ───────────────────────────────────────────
        candidates = get_candidates(task_type, cfg)
        self.log.info("exp.candidates", n=len(candidates),
                      models=[c.display_name for c in candidates])

        # ── 4. Start MLflow experiment ────────────────────────────────────────
        experiment_name = f"adst_{analysis_id[:8]}"
        try:
            mlflow_exp = await self.call_tool(
                "mlflow", "start_run",
                experiment_name=experiment_name,
                params={"task_type": task_type, "n_features": str(X_train.shape[1])},
                tags={"analysis_id": analysis_id},
            )
            parent_run_id = mlflow_exp.get("run_id", "")
        except Exception as exc:
            self.log.warning("exp.mlflow_start_failed", error=str(exc))
            parent_run_id = ""

        # ── 5. Train each candidate ───────────────────────────────────────────
        experiment_results: list[ExperimentResult] = []

        for candidate in candidates:
            result = await self._train_candidate(
                candidate=candidate,
                X_train=X_train, y_train=y_train,
                X_test=X_test,   y_test=y_test,
                task_type=task_type,
                analysis_id=analysis_id,
                experiment_name=experiment_name,
                cfg=cfg,
            )
            if result:
                experiment_results.append(result)

        # ── 6. End MLflow parent run ──────────────────────────────────────────
        if parent_run_id:
            try:
                await self.call_tool("mlflow", "end_run", run_id=parent_run_id)
            except Exception:
                pass

        # ── 7. Persist experiment records to SQLite ───────────────────────────
        for result in experiment_results:
            exp_id = str(uuid.uuid4())
            await self.call_tool("sqlite", "upsert",
                table="experiments",
                record={
                    "id":              exp_id,
                    "analysis_id":     analysis_id,
                    "mlflow_run_id":   result.mlflow_run_id,
                    "model_type":      result.model_type,
                    "hyperparameters": result.hyperparameters,
                    "status":          "completed",
                },
            )
            model_id = str(uuid.uuid4())
            await self.call_tool("sqlite", "upsert",
                table="models",
                record={
                    "id":            model_id,
                    "experiment_id": exp_id,
                    "name":          result.model_type,
                    "artifact_path": result.artifact_path,
                    "cv_score":      result.cv_mean,
                    "rank":          0,   # set by EvaluationAgent
                },
            )

        # ── 8. Emit A2A result ────────────────────────────────────────────────
        primary = get_primary_metric(task_type)
        best_cv = max((r.cv_mean for r in experiment_results), default=0.0)

        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "experimentation",
                "success":   len(experiment_results) > 0,
                "artifacts": {
                    "n_models_trained":  len(experiment_results),
                    "best_cv_score":     round(best_cv, 4),
                    "primary_metric":    primary,
                    "experiment_name":   experiment_name,
                },
                "reasoning": (
                    f"Trained {len(experiment_results)} model(s) on "
                    f"{len(X_train)} training samples. "
                    f"Best CV {primary}: {best_cv:.4f}. "
                    f"Used {cfg.n_trials} Optuna trials per model."
                ),
                "warnings": [],
            },
        )

        self.log.info("exp.done",
                      n_models=len(experiment_results), best_cv=round(best_cv, 4))

        results_dicts = [asdict(r) for r in experiment_results]
        return {
            "experiment_results": results_dicts,
            "agent_outputs": {
                **context.get("agent_outputs", {}),
                "experimentation": {
                    "n_models_trained": len(experiment_results),
                    "primary_metric":   primary,
                    "best_cv_score":    best_cv,
                    "experiment_name":  experiment_name,
                    "models": [
                        {
                            "model_type":    r.model_type,
                            "cv_mean":       round(r.cv_mean, 4),
                            "cv_std":        round(r.cv_std, 4),
                            "artifact_path": r.artifact_path,
                            "training_time": round(r.training_time_s, 1),
                        }
                        for r in experiment_results
                    ],
                },
            },
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _load_data(
        self,
        artifact_dict: dict,
        dataset_path: str,
        target_col: str,
        task_type: str,
        safe_features: list[str],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Load transformed data. Priority:
          1. Persisted parquet from FE agent (fastest, exact features)
          2. Re-transform from raw CSV using saved pipeline
          3. Raw numeric columns from CSV (fallback)
        """
        # Option 1: load pre-transformed parquet
        transformed_path = artifact_dict.get("transformed_path", "")
        target_enc_path  = artifact_dict.get("target_encoder", "")

        if transformed_path and Path(transformed_path).exists():
            try:
                X_df = pd.read_parquet(transformed_path)
                X    = X_df.to_numpy(dtype=float)
                y    = await self._load_target(
                    dataset_path, target_col, task_type, target_enc_path
                )
                self.log.info("exp.loaded_parquet",
                              shape=X.shape, path=transformed_path)
                return X, y
            except Exception as exc:
                self.log.warning("exp.parquet_load_failed", error=str(exc))

        # Option 2: re-transform using saved pipeline
        pipeline_path = artifact_dict.get("pipeline_path", "")
        if pipeline_path and Path(pipeline_path).exists():
            try:
                raw  = await self.call_tool("file", "read_dataset", path=dataset_path)
                df   = pd.DataFrame(raw["records"])
                df   = _restore_dtypes(df)
                df   = df.dropna(subset=[target_col]).reset_index(drop=True)

                pipeline = joblib.load(pipeline_path)
                X_cols   = [c for c in safe_features if c in df.columns]
                X        = pipeline.transform(df[X_cols]).astype(float)
                y        = await self._load_target(
                    dataset_path, target_col, task_type, target_enc_path
                )
                self.log.info("exp.loaded_pipeline", shape=X.shape)
                return X, y
            except Exception as exc:
                self.log.warning("exp.pipeline_load_failed", error=str(exc))

        # Option 3: raw numeric fallback
        self.log.warning("exp.raw_fallback")
        raw    = await self.call_tool("file", "read_dataset", path=dataset_path)
        df     = pd.DataFrame(raw["records"])
        df     = _restore_dtypes(df)
        df     = df.dropna(subset=[target_col]).reset_index(drop=True)
        num_df = df.select_dtypes(include="number")
        feat_cols = [c for c in num_df.columns if c != target_col]
        if not feat_cols:
            return None, None
        X = num_df[feat_cols].fillna(num_df[feat_cols].median()).to_numpy(dtype=float)
        y = await self._load_target(dataset_path, target_col, task_type, target_enc_path)
        return X, y

    async def _load_target(
        self,
        dataset_path: str,
        target_col: str,
        task_type: str,
        target_enc_path: str,
    ) -> np.ndarray:
        raw = await self.call_tool("file", "read_dataset", path=dataset_path)
        df  = pd.DataFrame(raw["records"])
        df  = _restore_dtypes(df)
        df  = df.dropna(subset=[target_col]).reset_index(drop=True)
        y_raw = df[target_col]

        if task_type == "classification":
            if target_enc_path and Path(target_enc_path).exists():
                try:
                    le = joblib.load(target_enc_path)
                    return le.transform(y_raw.astype(str))
                except Exception:
                    pass
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            return le.fit_transform(y_raw.astype(str))
        else:
            return y_raw.fillna(y_raw.median()).to_numpy(dtype=float)

    async def _train_candidate(
        self,
        candidate: Any,
        X_train: np.ndarray, y_train: np.ndarray,
        X_test: np.ndarray,  y_test: np.ndarray,
        task_type: str,
        analysis_id: str,
        experiment_name: str,
        cfg: Any,
    ) -> ExperimentResult | None:
        """
        Train one model candidate via HPO in a thread executor
        (sklearn is sync; we don't block the event loop).
        """
        self.log.info("exp.candidate_start", model=candidate.display_name)

        # Start MLflow child run
        mlflow_run_id = ""
        try:
            run_info = await self.call_tool(
                "mlflow", "start_run",
                experiment_name=experiment_name,
                params={
                    "model_type":   candidate.model_type.value,
                    "n_trials":     str(cfg.n_trials),
                    "random_state": str(cfg.random_state),
                },
                tags={"analysis_id": analysis_id},
            )
            mlflow_run_id = run_info.get("run_id", "")
        except Exception as exc:
            self.log.warning("exp.mlflow_child_failed", error=str(exc))

        # Run HPO in thread pool (blocking sklearn/optuna code)
        try:
            loop   = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: train_with_hpo(
                    candidate=candidate,
                    X_train=X_train, y_train=y_train,
                    X_test=X_test,   y_test=y_test,
                    task_type=task_type,
                    n_trials=cfg.n_trials,
                    n_splits=cfg.cv_folds,
                    random_state=cfg.random_state,
                ),
            )
        except Exception as exc:
            self.log.error("exp.candidate_failed",
                           model=candidate.display_name, error=str(exc))
            if mlflow_run_id:
                try:
                    await self.call_tool("mlflow", "end_run",
                                        run_id=mlflow_run_id, status="FAILED")
                except Exception:
                    pass
            return None

        # Persist fitted model to disk
        artifact_path = _save_model(
            result.fitted_model, candidate.model_type.value, analysis_id,
            self.settings.paths.models_dir
        )

        # Log metrics to MLflow
        if mlflow_run_id:
            try:
                await self.call_tool(
                    "mlflow", "log_metrics",
                    run_id=mlflow_run_id,
                    metrics={
                        "cv_mean":        result.best_cv_score,
                        "cv_std":         result.cv_result.std,
                        **{f"test_{k}": v for k, v in result.test_metrics.items()
                           if isinstance(v, (int, float)) and v is not None},
                    },
                )
                await self.call_tool(
                    "mlflow", "log_params",
                    run_id=mlflow_run_id,
                    params=result.best_params,
                )
                if artifact_path:
                    await self.call_tool(
                        "mlflow", "log_artifact",
                        run_id=mlflow_run_id,
                        local_path=artifact_path,
                    )
                await self.call_tool("mlflow", "end_run", run_id=mlflow_run_id)
            except Exception as exc:
                self.log.warning("exp.mlflow_log_failed", error=str(exc))

        return ExperimentResult(
            model_type=result.model_type,
            mlflow_run_id=mlflow_run_id,
            hyperparameters=result.best_params,
            cv_scores=result.cv_result.scores,
            cv_mean=result.cv_result.mean,
            cv_std=result.cv_result.std,
            test_metrics=result.test_metrics,
            feature_importance=result.feature_importance,
            artifact_path=artifact_path,
            training_time_s=result.training_time_s,
        )

    def _empty_result(self, context: dict, analysis_id: str) -> dict:
        return {
            "experiment_results": [],
            "agent_outputs": {
                **context.get("agent_outputs", {}),
                "experimentation": {
                    "n_models_trained": 0,
                    "error": "No usable feature data available",
                },
            },
        }


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _save_model(model: Any, model_type: str, analysis_id: str, models_dir: str) -> str:
    """Persist fitted model to disk. Returns file path."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname   = f"{analysis_id[:8]}_{model_type}.joblib"
    fpath   = out_dir / fname
    try:
        joblib.dump(model, fpath)
        return str(fpath)
    except Exception as exc:
        log.warning("exp.model_save_failed", error=str(exc))
        return ""


def _restore_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() / max(len(df), 1) > 0.95:
            df[col] = converted
    return df
