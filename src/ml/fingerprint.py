"""
src/ml/fingerprint.py
---------------------
Deterministic dataset fingerprinting.

The fingerprint is a SHA-256 digest over a canonical byte string built from:
  sorted column names + sorted dtypes + (n_rows, n_cols) + target histogram

This is fully deterministic: same dataset always produces the same fingerprint,
regardless of row order or column order.  It is used as the primary key for
memory retrieval before falling back to semantic similarity.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from src.core.logging import get_logger
from src.core.types import DatasetFingerprint

log = get_logger(__name__)

_HIGH_CARDINALITY_THRESHOLD = 50   # unique values above this = high-cardinality


def compute_fingerprint(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
) -> DatasetFingerprint:
    """
    Compute a DatasetFingerprint for the given DataFrame.

    All operations are deterministic and pure — no randomness.
    """
    n_rows, n_cols = df.shape

    # ── 1. Canonical schema string ─────────────────────────────────────────
    schema_items = sorted(
        [(col, str(df[col].dtype)) for col in df.columns]
    )
    schema_str = json.dumps(schema_items, sort_keys=True)

    # ── 2. Target histogram (binned for continuous targets) ────────────────
    target_series = df[target_col].dropna()
    if task_type == "classification":
        # Value counts, sorted by label for determinism
        counts = target_series.value_counts().sort_index()
        target_hist = json.dumps({str(k): int(v) for k, v in counts.items()})
    else:
        # For regression: bin into 10 equal-width buckets
        counts, edges = np.histogram(target_series.astype(float), bins=10)
        target_hist = json.dumps({
            f"{edges[i]:.4f}-{edges[i+1]:.4f}": int(counts[i])
            for i in range(len(counts))
        })

    # ── 3. SHA-256 digest ──────────────────────────────────────────────────
    canonical = f"{schema_str}|{n_rows}|{n_cols}|{target_hist}"
    sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # ── 4. Column type ratios ──────────────────────────────────────────────
    feature_cols = [c for c in df.columns if c != target_col]
    n_features   = len(feature_cols) or 1  # avoid zero-division

    numeric_cols      = df[feature_cols].select_dtypes(include="number").columns.tolist()
    categorical_cols  = df[feature_cols].select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_ratio     = len(numeric_cols)     / n_features
    categorical_ratio = len(categorical_cols) / n_features
    missing_ratio     = float(df.isnull().sum().sum()) / max(df.size, 1)

    # ── 5. Class imbalance ────────────────────────────────────────────────
    if task_type == "classification":
        freq = target_series.value_counts(normalize=True)
        class_imbalance = float(freq.max())
    else:
        class_imbalance = 0.0

    # ── 6. Feature summary string (for embedding) ─────────────────────────
    feature_summary = (
        f"Dataset with {n_rows} rows, {n_features} features. "
        f"Task: {task_type}. "
        f"Numeric: {len(numeric_cols)}, Categorical: {len(categorical_cols)}. "
        f"Missing: {missing_ratio:.1%}. "
        f"Target dtype: {str(df[target_col].dtype)}."
    )

    fp = DatasetFingerprint(
        sha256=sha256,
        n_rows=n_rows,
        n_cols=n_cols,
        task_type=task_type,
        target_dtype=str(df[target_col].dtype),
        class_imbalance=class_imbalance,
        numeric_ratio=numeric_ratio,
        categorical_ratio=categorical_ratio,
        missing_ratio=missing_ratio,
        feature_summary=feature_summary,
    )

    log.info(
        "fingerprint.computed",
        sha256=sha256[:12] + "...",
        n_rows=n_rows,
        n_cols=n_cols,
        task_type=task_type,
    )
    return fp


def fingerprint_to_metadata(fp: DatasetFingerprint) -> dict[str, Any]:
    """
    Flatten DatasetFingerprint into a flat dict suitable for ChromaDB metadata.
    ChromaDB metadata values must be str | int | float | bool.
    """
    return {
        "sha256":            fp.sha256,
        "n_rows":            fp.n_rows,
        "n_cols":            fp.n_cols,
        "task_type":         fp.task_type,
        "target_dtype":      fp.target_dtype,
        "class_imbalance":   fp.class_imbalance,
        "numeric_ratio":     fp.numeric_ratio,
        "categorical_ratio": fp.categorical_ratio,
        "missing_ratio":     fp.missing_ratio,
    }
