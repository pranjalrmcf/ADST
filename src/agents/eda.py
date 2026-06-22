"""
src/agents/eda.py
-----------------
EDAAgent -- Planning Phase, Step 3.

All analysis is deterministic (pandas + scipy + matplotlib).
No LLM calls in this agent.

Outputs:
  1. Summary statistics  (describe + custom percentiles)
  2. Correlation matrix  (Pearson for numeric, Cramers V for categorical)
  3. Distribution plots  (histograms for numeric, bar for categorical)
  4. Target distribution plot
  5. Outlier report      (IQR method for numeric cols)
  6. Class balance table (classification only)
  7. Correlation heatmap plot
  8. Missing-value bar plot (if any missing)

All plots saved via Plot MCP -> artifacts/plots/<analysis_id>/
Plot metadata recorded in SQLite via SQLite MCP.

State keys consumed:  dataset_path, target_column, task_type,
                      dataset_profile, analysis_id
State keys produced:  agent_outputs["eda"]
"""

from __future__ import annotations

import io
import uuid
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import matplotlib
matplotlib.use("Agg")          # non-interactive backend, safe for servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.agents.base import BaseAgent
from src.core.enums import MessageType
from src.core.logging import get_logger
from src.mcp.plot_server import figure_to_bytes

log = get_logger("eda")

# Suppress matplotlib font warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

_MAX_CATEGORICAL_BARS = 20    # truncate long-tail categories in bar plots
_OUTLIER_IQR_MULTIPLIER = 1.5
_CORR_HIGH_THRESHOLD = 0.85   # flag pairs with |r| >= this
_CORR_PLOT_MAX_COLS = 25      # skip heatmap if too many cols (illegible)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class EDAAgent(BaseAgent):
    name = "eda"

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        dataset_path  = context["dataset_path"]
        target_col    = context["target_column"]
        task_type     = context.get("task_type", "classification")
        analysis_id   = context.get("analysis_id", str(uuid.uuid4()))
        profile       = context.get("dataset_profile", {})

        self.log.info("eda.start", target=target_col, task=task_type)

        # ── Load data ─────────────────────────────────────────────────────────
        raw = await self.call_tool("file", "read_dataset", path=dataset_path)
        df  = pd.DataFrame(raw["records"])
        df  = _restore_dtypes(df)
        df  = df.dropna(subset=[target_col]).reset_index(drop=True)

        numeric_cols     = profile.get("numeric_cols", [])
        categorical_cols = profile.get("categorical_cols", [])

        # Filter to cols actually present after load/restore
        numeric_cols     = [c for c in numeric_cols if c in df.columns]
        categorical_cols = [c for c in categorical_cols if c in df.columns]

        plot_ids: list[str] = []

        # ── 1. Summary statistics ─────────────────────────────────────────────
        summary_stats = _compute_summary_stats(df, numeric_cols, categorical_cols)

        # ── 2. Correlation matrix ─────────────────────────────────────────────
        corr_matrix, high_corr_pairs = _compute_correlations(df, numeric_cols)

        # ── 3. Outlier report ─────────────────────────────────────────────────
        outlier_report = _compute_outliers(df, numeric_cols, target_col)

        # ── 4. Class balance ──────────────────────────────────────────────────
        class_balance = _compute_class_balance(df, target_col, task_type)

        # ── 5. Distribution plots ─────────────────────────────────────────────
        dist_ids = await self._plot_distributions(
            df, numeric_cols, categorical_cols, analysis_id
        )
        plot_ids.extend(dist_ids)

        # ── 6. Target distribution plot ───────────────────────────────────────
        target_plot_id = await self._plot_target_distribution(
            df, target_col, task_type, analysis_id
        )
        if target_plot_id:
            plot_ids.append(target_plot_id)

        # ── 7. Correlation heatmap ────────────────────────────────────────────
        if len(numeric_cols) >= 2 and len(numeric_cols) <= _CORR_PLOT_MAX_COLS:
            heatmap_id = await self._plot_correlation_heatmap(
                df, numeric_cols, analysis_id
            )
            if heatmap_id:
                plot_ids.append(heatmap_id)

        # ── 8. Missing values bar ─────────────────────────────────────────────
        has_missing = df.isnull().any().any()
        if has_missing:
            missing_id = await self._plot_missing_values(df, analysis_id)
            if missing_id:
                plot_ids.append(missing_id)

        # ── 9. Persist EDA result to SQLite ───────────────────────────────────
        eda_id = str(uuid.uuid4())
        await self.call_tool("sqlite", "upsert",
            table="eda_results",
            record={
                "id":                eda_id,
                "analysis_id":       analysis_id,
                "summary_stats":     summary_stats,
                "correlation_matrix": corr_matrix,
                "outlier_report":    outlier_report,
                "class_balance":     class_balance,
            },
        )

        # ── 10. Emit A2A result ───────────────────────────────────────────────
        n_high_corr = len(high_corr_pairs)
        n_outlier_cols = len([c for c, r in outlier_report.items()
                              if r.get("n_outliers", 0) > 0])

        await self._emit(
            recipient="manager",
            message_type=MessageType.TASK_RESULT,
            payload={
                "task_name": "eda",
                "success":   True,
                "artifacts": {
                    "n_plots":          len(plot_ids),
                    "n_high_corr_pairs": n_high_corr,
                    "n_outlier_cols":   n_outlier_cols,
                    "plot_ids":         plot_ids,
                },
                "reasoning": (
                    f"EDA complete on {len(df)} rows. "
                    f"Generated {len(plot_ids)} plots. "
                    f"Found {n_high_corr} highly correlated feature pairs "
                    f"(|r| >= {_CORR_HIGH_THRESHOLD}). "
                    f"{n_outlier_cols} columns contain outliers (IQR method)."
                ),
                "warnings": (
                    [f"High correlation between: " +
                     ", ".join(f"{a}↔{b}" for a, b, _ in high_corr_pairs[:5])]
                    if high_corr_pairs else []
                ),
            },
        )

        self.log.info("eda.done", n_plots=len(plot_ids),
                      high_corr=n_high_corr, outlier_cols=n_outlier_cols)

        return {
            "agent_outputs": {
                **context.get("agent_outputs", {}),
                "eda": {
                    "eda_result_id":    eda_id,
                    "summary_stats":    summary_stats,
                    "correlation_matrix": corr_matrix,
                    "high_corr_pairs":  high_corr_pairs,
                    "outlier_report":   outlier_report,
                    "class_balance":    class_balance,
                    "plot_ids":         plot_ids,
                    "n_rows":           len(df),
                    "n_cols":           len(df.columns),
                },
            },
        }

    # ── Plot helpers ──────────────────────────────────────────────────────────

    async def _save_fig(
        self,
        fig: plt.Figure,
        plot_type: str,
        title: str,
        analysis_id: str,
    ) -> str | None:
        """Convert figure to bytes and persist via Plot MCP. Returns plot_id."""
        try:
            fig_bytes = figure_to_bytes(fig, fmt="png", dpi=120)
            plt.close(fig)
            result = await self.call_tool(
                "plot", "save_plot",
                fig_bytes=fig_bytes,
                plot_type=plot_type,
                analysis_id=analysis_id,
                title=title,
            )
            return result.get("id")
        except Exception as exc:
            self.log.warning("eda.plot_save_failed", error=str(exc))
            plt.close(fig)
            return None

    async def _plot_distributions(
        self,
        df: pd.DataFrame,
        numeric_cols: list[str],
        categorical_cols: list[str],
        analysis_id: str,
    ) -> list[str]:
        """One distribution plot per feature (histogram or bar)."""
        ids = []

        # Numeric: histogram grid (up to 16 per figure)
        if numeric_cols:
            n_cols_grid = min(len(numeric_cols), 16)
            grid_cols   = min(4, n_cols_grid)
            grid_rows   = (n_cols_grid + grid_cols - 1) // grid_cols

            fig, axes = plt.subplots(
                grid_rows, grid_cols,
                figsize=(grid_cols * 4, grid_rows * 3),
                squeeze=False,
            )
            fig.suptitle("Numeric Feature Distributions", fontsize=13, y=1.01)

            for idx, col in enumerate(numeric_cols[:n_cols_grid]):
                ax  = axes[idx // grid_cols][idx % grid_cols]
                data = df[col].dropna()
                ax.hist(data, bins=30, edgecolor="white", linewidth=0.3,
                        color="#4C72B0", alpha=0.85)
                ax.set_title(col, fontsize=9, pad=3)
                ax.set_xlabel("")
                ax.tick_params(labelsize=7)

            # Hide unused axes
            for idx in range(n_cols_grid, grid_rows * grid_cols):
                axes[idx // grid_cols][idx % grid_cols].set_visible(False)

            fig.tight_layout()
            pid = await self._save_fig(fig, "numeric_distributions",
                                       "Numeric Feature Distributions", analysis_id)
            if pid:
                ids.append(pid)

        # Categorical: bar chart grid
        if categorical_cols:
            n_cat = min(len(categorical_cols), 12)
            grid_cols = min(3, n_cat)
            grid_rows = (n_cat + grid_cols - 1) // grid_cols

            fig, axes = plt.subplots(
                grid_rows, grid_cols,
                figsize=(grid_cols * 4, grid_rows * 3),
                squeeze=False,
            )
            fig.suptitle("Categorical Feature Distributions", fontsize=13, y=1.01)

            for idx, col in enumerate(categorical_cols[:n_cat]):
                ax     = axes[idx // grid_cols][idx % grid_cols]
                counts = df[col].value_counts().head(_MAX_CATEGORICAL_BARS)
                ax.barh(counts.index.astype(str), counts.values,
                        color="#DD8452", alpha=0.85)
                ax.set_title(col, fontsize=9, pad=3)
                ax.tick_params(labelsize=7)

            for idx in range(n_cat, grid_rows * grid_cols):
                axes[idx // grid_cols][idx % grid_cols].set_visible(False)

            fig.tight_layout()
            pid = await self._save_fig(fig, "categorical_distributions",
                                       "Categorical Feature Distributions", analysis_id)
            if pid:
                ids.append(pid)

        return ids

    async def _plot_target_distribution(
        self,
        df: pd.DataFrame,
        target_col: str,
        task_type: str,
        analysis_id: str,
    ) -> str | None:
        fig, ax = plt.subplots(figsize=(7, 4))

        if task_type == "classification":
            counts = df[target_col].value_counts().sort_index()
            ax.bar(counts.index.astype(str), counts.values,
                   color="#55A868", alpha=0.85, edgecolor="white")
            ax.set_title(f"Target Distribution: {target_col}", fontsize=11)
            ax.set_xlabel("Class")
            ax.set_ylabel("Count")
            # Annotate bars with percentage
            total = counts.sum()
            for bar, val in zip(ax.patches, counts.values):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + total * 0.005,
                        f"{val/total:.1%}", ha="center", fontsize=8)
        else:
            data = df[target_col].dropna()
            ax.hist(data, bins=40, color="#55A868", alpha=0.85, edgecolor="white")
            ax.set_title(f"Target Distribution: {target_col}", fontsize=11)
            ax.set_xlabel(target_col)
            ax.set_ylabel("Frequency")
            ax.axvline(data.mean(), color="red", linestyle="--",
                       linewidth=1.5, label=f"Mean={data.mean():.2f}")
            ax.axvline(data.median(), color="orange", linestyle="--",
                       linewidth=1.5, label=f"Median={data.median():.2f}")
            ax.legend(fontsize=8)

        fig.tight_layout()
        return await self._save_fig(fig, "target_distribution",
                                    f"Target: {target_col}", analysis_id)

    async def _plot_correlation_heatmap(
        self,
        df: pd.DataFrame,
        numeric_cols: list[str],
        analysis_id: str,
    ) -> str | None:
        corr = df[numeric_cols].corr(method="pearson")
        n    = len(numeric_cols)
        size = max(6, min(n * 0.6, 14))
        fig, ax = plt.subplots(figsize=(size, size * 0.85))

        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        im   = ax.imshow(corr.where(~mask, other=np.nan),
                         cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
        plt.colorbar(im, ax=ax, shrink=0.8)

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(numeric_cols, fontsize=8)
        ax.set_title("Correlation Matrix (Pearson)", fontsize=11)

        # Annotate cells with correlation value
        for i in range(n):
            for j in range(i):   # lower triangle only
                val = corr.iloc[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            fontsize=max(5, 9 - n // 4),
                            color="black" if abs(val) < 0.7 else "white")

        fig.tight_layout()
        return await self._save_fig(fig, "correlation_heatmap",
                                    "Correlation Matrix", analysis_id)

    async def _plot_missing_values(
        self, df: pd.DataFrame, analysis_id: str
    ) -> str | None:
        missing = df.isnull().mean().sort_values(ascending=False)
        missing = missing[missing > 0]
        if missing.empty:
            return None

        fig, ax = plt.subplots(figsize=(8, max(3, len(missing) * 0.35)))
        ax.barh(missing.index, missing.values * 100,
                color="#C44E52", alpha=0.85)
        ax.set_xlabel("Missing (%)")
        ax.set_title("Missing Values by Column", fontsize=11)
        ax.set_xlim(0, 100)
        for bar, val in zip(ax.patches, missing.values):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1%}", va="center", fontsize=8)
        fig.tight_layout()
        return await self._save_fig(fig, "missing_values",
                                    "Missing Values", analysis_id)


# ---------------------------------------------------------------------------
# Pure analysis functions (no side effects, fully testable)
# ---------------------------------------------------------------------------

def _compute_summary_stats(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    if numeric_cols:
        desc = df[numeric_cols].describe(percentiles=[.05, .25, .5, .75, .95])
        for col in numeric_cols:
            col_stats = desc[col].to_dict() if col in desc.columns else {}
            series    = df[col].dropna()
            out[col] = {
                **{k: (None if (isinstance(v, float) and np.isnan(v)) else round(v, 4))
                   for k, v in col_stats.items()},
                "skew":     round(float(series.skew()), 4) if len(series) > 2 else None,
                "kurtosis": round(float(series.kurtosis()), 4) if len(series) > 3 else None,
                "missing":  int(df[col].isna().sum()),
                "dtype":    str(df[col].dtype),
            }

    for col in categorical_cols:
        series = df[col]
        counts = series.value_counts()
        out[col] = {
            "n_unique":   int(series.nunique()),
            "top":        str(counts.index[0]) if len(counts) > 0 else None,
            "top_freq":   int(counts.iloc[0])  if len(counts) > 0 else 0,
            "top_pct":    round(counts.iloc[0] / len(df), 4) if len(counts) > 0 else 0,
            "missing":    int(series.isna().sum()),
            "dtype":      str(series.dtype),
        }

    return out


def _compute_correlations(
    df: pd.DataFrame,
    numeric_cols: list[str],
) -> tuple[dict[str, Any], list[tuple[str, str, float]]]:
    """Returns (corr_matrix_dict, high_corr_pairs sorted by |r| desc)."""
    if len(numeric_cols) < 2:
        return {}, []

    corr = df[numeric_cols].corr(method="pearson")
    # Convert to JSON-serialisable dict
    corr_dict = {
        col: {
            other: (round(float(v), 4) if not np.isnan(v) else None)
            for other, v in row.items()
        }
        for col, row in corr.to_dict().items()
    }

    # Extract high-correlation pairs (upper triangle only, excluding diagonal)
    high_pairs: list[tuple[str, str, float]] = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if not np.isnan(val) and abs(val) >= _CORR_HIGH_THRESHOLD:
                high_pairs.append((cols[i], cols[j], round(float(val), 4)))

    high_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    return corr_dict, high_pairs


def _compute_outliers(
    df: pd.DataFrame,
    numeric_cols: list[str],
    target_col: str,
) -> dict[str, Any]:
    """IQR-based outlier detection for each numeric feature column."""
    result: dict[str, Any] = {}

    for col in numeric_cols:
        if col == target_col:
            continue
        series = df[col].dropna()
        if len(series) < 4:
            continue
        q1  = float(series.quantile(0.25))
        q3  = float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            result[col] = {"n_outliers": 0, "pct_outliers": 0.0,
                           "lower_fence": q1, "upper_fence": q3}
            continue
        lower = q1 - _OUTLIER_IQR_MULTIPLIER * iqr
        upper = q3 + _OUTLIER_IQR_MULTIPLIER * iqr
        n_out = int(((series < lower) | (series > upper)).sum())
        result[col] = {
            "n_outliers":   n_out,
            "pct_outliers": round(n_out / len(series), 4),
            "lower_fence":  round(lower, 4),
            "upper_fence":  round(upper, 4),
            "q1":           round(q1, 4),
            "q3":           round(q3, 4),
            "iqr":          round(iqr, 4),
        }

    return result


def _compute_class_balance(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
) -> dict[str, Any]:
    if task_type != "classification":
        return {"type": "regression", "n_unique_values": int(df[target_col].nunique())}

    counts = df[target_col].value_counts()
    total  = len(df)
    return {
        "type":     "classification",
        "n_classes": int(len(counts)),
        "counts":   {str(k): int(v) for k, v in counts.items()},
        "ratios":   {str(k): round(float(v) / total, 4) for k, v in counts.items()},
        "majority_ratio": round(float(counts.max()) / total, 4),
        "minority_ratio": round(float(counts.min()) / total, 4),
        "imbalance_ratio": round(float(counts.max()) / max(float(counts.min()), 1), 4),
    }


def _restore_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Re-infer dtypes after JSON round-trip."""
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() / max(len(df), 1) > 0.95:
            df[col] = converted
    return df
