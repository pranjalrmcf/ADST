"""Unit tests: dataset fingerprinting."""
import pandas as pd
import numpy as np
import pytest
from src.ml.fingerprint import compute_fingerprint, fingerprint_to_metadata


def _make_df(n=100, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age":    rng.integers(18, 80, n),
        "income": rng.uniform(20000, 150000, n),
        "gender": rng.choice(["M", "F"], n),
        "target": rng.integers(0, 2, n),
    })


def test_fingerprint_deterministic():
    df = _make_df()
    fp1 = compute_fingerprint(df, "target", "classification")
    fp2 = compute_fingerprint(df, "target", "classification")
    assert fp1.sha256 == fp2.sha256


def test_fingerprint_changes_on_schema_change():
    df1 = _make_df()
    df2 = df1.rename(columns={"age": "age_years"})
    fp1 = compute_fingerprint(df1, "target", "classification")
    fp2 = compute_fingerprint(df2, "target", "classification")
    assert fp1.sha256 != fp2.sha256


def test_fingerprint_changes_on_target_distribution_change():
    df1 = _make_df()
    df2 = df1.copy()
    df2["target"] = 1  # all same class
    fp1 = compute_fingerprint(df1, "target", "classification")
    fp2 = compute_fingerprint(df2, "target", "classification")
    assert fp1.sha256 != fp2.sha256


def test_fingerprint_insensitive_to_row_order():
    df = _make_df()
    df_shuffled = df.sample(frac=1, random_state=99).reset_index(drop=True)
    fp1 = compute_fingerprint(df, "target", "classification")
    fp2 = compute_fingerprint(df_shuffled, "target", "classification")
    # Row order should NOT affect SHA-256 (schema + histogram are order-independent)
    assert fp1.sha256 == fp2.sha256


def test_fingerprint_basic_fields():
    df = _make_df(n=200)
    fp = compute_fingerprint(df, "target", "classification")
    assert fp.n_rows == 200
    assert fp.n_cols == 4
    assert fp.task_type == "classification"
    assert 0.0 <= fp.class_imbalance <= 1.0
    assert 0.0 <= fp.missing_ratio <= 1.0


def test_fingerprint_to_metadata_all_scalar():
    df = _make_df()
    fp = compute_fingerprint(df, "target", "classification")
    meta = fingerprint_to_metadata(fp)
    for k, v in meta.items():
        assert isinstance(v, (str, int, float, bool)), (
            f"metadata['{k}'] is {type(v).__name__}, expected scalar"
        )


def test_fingerprint_regression():
    df = _make_df()
    df["target"] = df["income"]  # continuous target
    fp = compute_fingerprint(df, "target", "regression")
    assert fp.task_type == "regression"
    assert fp.class_imbalance == 0.0
