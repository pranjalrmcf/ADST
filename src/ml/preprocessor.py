"""
src/ml/preprocessor.py
----------------------
Deterministic sklearn pipeline builder.

Decisions are made from DatasetProfile — zero LLM involvement.
The fitted pipeline + metadata are persisted as a PreprocessingArtifact
(joblib file) so every downstream agent uses the identical transform.

Pipeline structure:
  Numeric features   : SimpleImputer(median) -> StandardScaler
  Categorical feat.  : SimpleImputer(most_frequent) -> OrdinalEncoder
                       (or OneHotEncoder for low-cardinality cols)
  DateTime features  : dropped (extracted to numeric epoch before pipeline)
  Constant columns   : dropped before pipeline

The ColumnTransformer output preserves feature names for interpretability.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from src.core.logging import get_logger
from src.core.types import DatasetProfile, PreprocessingArtifact

log = get_logger(__name__)

_OHE_CARDINALITY_LIMIT = 15   # use OHE below this, OrdinalEncoder above


def build_pipeline(
    profile: DatasetProfile,
    safe_features: list[str],      # columns cleared by leakage detector
    target_col: str,
    task_type: str,
) -> tuple[ColumnTransformer, list[str]]:
    """
    Build a ColumnTransformer from profile metadata.
    Returns (transformer, ordered_feature_names_in).

    Parameters
    ----------
    profile         DatasetProfile (column type metadata).
    safe_features   Subset of feature columns that are leakage-safe.
    target_col      Excluded from features.
    task_type       'classification' | 'regression'.

    Returns
    -------
    transformer     Unfitted ColumnTransformer.
    feature_names   Ordered list of input column names (for get_feature_names_out).
    """
    # Filter to safe features only
    numeric_safe     = [c for c in profile.numeric_cols
                        if c in safe_features and c not in profile.constant_cols]
    categorical_safe = [c for c in profile.categorical_cols
                        if c in safe_features]

    # Split categoricals into low/high cardinality
    low_card  = [c for c in categorical_safe
                 if c not in profile.high_cardinality]
    high_card = [c for c in categorical_safe
                 if c in profile.high_cardinality]

    transformers = []

    if numeric_safe:
        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ])
        transformers.append(("numeric", num_pipeline, numeric_safe))

    if low_card:
        ohe_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                drop="if_binary",
            )),
        ])
        transformers.append(("categorical_ohe", ohe_pipeline, low_card))

    if high_card:
        ord_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )),
        ])
        transformers.append(("categorical_ord", ord_pipeline, high_card))

    if not transformers:
        raise ValueError(
            "No usable feature columns after leakage filtering. "
            "Check the leakage report — all features may have been flagged."
        )

    transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",           # drop datetime, constant, leakage-flagged cols
        verbose_feature_names_out=True,
    )

    feature_names_in = numeric_safe + low_card + high_card
    log.info(
        "preprocessor.pipeline_built",
        numeric=len(numeric_safe),
        ohe_categorical=len(low_card),
        ordinal_categorical=len(high_card),
        total_features_in=len(feature_names_in),
    )
    return transformer, feature_names_in


def fit_and_persist(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
    profile: DatasetProfile,
    safe_features: list[str],
    analysis_id: str,
    output_dir: str,
) -> tuple[pd.DataFrame, pd.Series, PreprocessingArtifact]:
    """
    Fit the pipeline on df, transform it, and persist artifacts.

    Returns
    -------
    X_transformed   Transformed feature DataFrame (dense).
    y               Target series (label-encoded for classification).
    artifact        PreprocessingArtifact metadata.
    """
    from datetime import datetime, timezone

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Handle datetime columns: extract epoch seconds ──────────────────────
    df_work = df.copy()
    for col in profile.datetime_cols:
        if col in df_work.columns and col != target_col:
            df_work[col + "_epoch"] = pd.to_datetime(
                df_work[col], errors="coerce"
            ).astype("int64") // 10**9
            df_work = df_work.drop(columns=[col])
            # Update safe_features list to use epoch version
            if col in safe_features:
                safe_features = [c if c != col else col + "_epoch" for c in safe_features]

    # ── Drop constant columns ───────────────────────────────────────────────
    df_work = df_work.drop(
        columns=[c for c in profile.constant_cols if c in df_work.columns and c != target_col],
        errors="ignore",
    )

    # ── Separate features and target ────────────────────────────────────────
    X = df_work.drop(columns=[target_col])
    y_raw = df_work[target_col]

    # ── Encode target ────────────────────────────────────────────────────────
    target_encoder_path: str | None = None
    if task_type == "classification":
        le = LabelEncoder()
        y  = pd.Series(le.fit_transform(y_raw.astype(str)), name=target_col)
        le_path = str(out_dir / f"{analysis_id}_label_encoder.joblib")
        joblib.dump(le, le_path)
        target_encoder_path = le_path
    else:
        y = y_raw.fillna(y_raw.median()).astype(float)

    # ── Build and fit transformer ────────────────────────────────────────────
    # Recompute safe_features based on what's actually in X
    actual_safe = [c for c in safe_features if c in X.columns]
    transformer, _feature_names_in = build_pipeline(
        profile=profile,
        safe_features=actual_safe,
        target_col=target_col,
        task_type=task_type,
    )

    X_transformed_arr = transformer.fit_transform(X)
    feature_names_out = transformer.get_feature_names_out().tolist()

    X_transformed = pd.DataFrame(
        X_transformed_arr,
        columns=feature_names_out,
        index=df_work.index,
    )

    # ── Persist pipeline ─────────────────────────────────────────────────────
    pipeline_path = str(out_dir / f"{analysis_id}_pipeline.joblib")
    joblib.dump(transformer, pipeline_path)

    artifact = PreprocessingArtifact(
        analysis_id=analysis_id,
        pipeline_path=pipeline_path,
        feature_names=feature_names_out,
        target_encoder=target_encoder_path,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    log.info(
        "preprocessor.fitted",
        analysis_id=analysis_id,
        n_features_out=len(feature_names_out),
        pipeline_path=pipeline_path,
    )
    return X_transformed, y, artifact


def load_pipeline(artifact: PreprocessingArtifact) -> ColumnTransformer:
    """Reload a persisted pipeline from disk."""
    return joblib.load(artifact.pipeline_path)
